# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""In-memory stand-in for the parts of Firestore the checkpointer uses.

It keeps documents in a dict keyed by path, enforces the document and request
size limits and the rules for field values, and counts what the code under
test asks for, so tests can assert on the number of round trips and documents
touched. It is not a substitute for running against Firestore: it has no
indexes, no contention and no latency.
"""

from __future__ import annotations

import collections
import copy
import math
import re
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from google.api_core.exceptions import (
    AlreadyExists,
    FailedPrecondition,
    InvalidArgument,
    NotFound,
    ResourceExhausted,
)
from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1.vector import Vector  # type: ignore

MAX_DOCUMENT_BYTES = 1_048_576
MAX_REQUEST_BYTES = 10 * 1_048_576
# Listing documents through the Python client against the Firestore emulator
# returns their contents, and fails once one response passes 4 MiB.
MAX_LIST_RESPONSE_BYTES = 4 * 1_048_576
# A nearest-neighbour query returns at most this many documents.
MAX_NEAREST_NEIGHBORS = 1000

Path = Tuple[str, ...]
# (create time, update time) of a document; both None when it does not exist.
_Times = Tuple[Optional[datetime], Optional[datetime]]
# (path, fields, times) of a document as a read found it.
_Row = Tuple[Path, Dict[str, Any], _Times]
# (kind, path, data); kind is "set", "create", "update" or "delete".
_BatchOp = Tuple[str, Path, Optional[Dict[str, Any]]]
# Firestore accepts at most this many values in one `in` filter.
MAX_IN_VALUES = 30


def _value_size(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, (int, float, datetime)) or value is firestore.SERVER_TIMESTAMP:
        return 8
    if isinstance(value, Vector):
        return 8 * len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8")) + 1
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, dict):
        return sum(
            len(key.encode("utf-8")) + 1 + _value_size(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return sum(_value_size(item) for item in value)
    raise TypeError(f"Unsupported Firestore value type: {type(value).__name__}")


def document_size(path: Path, data: Dict[str, Any]) -> int:
    """Approximate stored size of a document: name, fields and 32 extra bytes."""
    name = sum(len(segment.encode("utf-8")) + 1 for segment in path) + 16
    return name + _value_size(data) + 32


_RESERVED_FIELD_NAME = re.compile(r"__.+__", re.DOTALL)
# The path of a field is the names from the top of the document down to it,
# with one byte between them. In the path of a field inside an array, the
# name "array" stands where the name of the array would. The Firestore
# emulator rejects a document with a longer path.
MAX_FIELD_PATH_BYTES = 1500


def _check_storable(value: Any, path_bytes: int = -1, in_array: bool = False) -> None:
    """Reject the values that Firestore and its Python client reject.

    `path_bytes` is the size of the field path down to `value`; the fields of
    the document itself have no name above them.
    """
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int) and not -(2**63) <= value < 2**63:
        raise ValueError(f"Value out of range: {value}")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError("One or more components is not a string or is empty.")
            if _RESERVED_FIELD_NAME.fullmatch(key):
                raise InvalidArgument(f"field name '{key}' is reserved.")
            key_path_bytes = path_bytes + 1 + len(key.encode("utf-8"))
            if key_path_bytes > MAX_FIELD_PATH_BYTES:
                raise InvalidArgument(
                    "Property value contains an invalid nested entity."
                )
            if isinstance(item, (list, tuple)):
                key_path_bytes = path_bytes + 1 + len("array")
            _check_storable(item, key_path_bytes)
    elif isinstance(value, (list, tuple)):
        if in_array:
            raise InvalidArgument("Property value contains an invalid nested entity.")
        for item in value:
            _check_storable(item, path_bytes, in_array=True)


def _resolved(data: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """A copy of written fields with server timestamps filled in.

    A server timestamp has millisecond precision, so it is a little earlier
    than the microsecond-precise time recorded for the commit itself.
    """
    request_time = now.replace(microsecond=now.microsecond // 1000 * 1000)
    return {
        key: (
            request_time
            if value is firestore.SERVER_TIMESTAMP
            else copy.deepcopy(value)
        )
        for key, value in data.items()
    }


class FakeFirestore:
    """The shared document store behind the fake sync and async clients."""

    def __init__(self) -> None:
        self.docs: Dict[Path, Dict[str, Any]] = {}
        self.times: Dict[Path, _Times] = {}
        self._clock = datetime.now(timezone.utc)
        self.commit_log: List[List[Path]] = []
        self.fail_commit_at: Optional[int] = None
        # What the commit numbered `fail_commit_at` raises.
        self.commit_failure: Exception = RuntimeError("injected commit failure")
        # How a failed precondition reaches the caller: None for Firestore's
        # own error, or "status_mismatch" for the other way it has been seen to
        # surface; see `_precondition_error`.
        self.precondition_error_shape: Optional[str] = None
        self.after_query_hook: Optional[Callable[[], None]] = None
        self.after_get_all_hook: Optional[Callable[[], None]] = None
        # Called before every round trip; a test can block in it to decide
        # the order in which concurrent callers reach Firestore.
        self.before_rpc_hook: Optional[Callable[[], None]] = None
        # (collection ID, filtered fields) of every collection group query.
        self.group_queries: List[Tuple[str, Tuple[str, ...]]] = []
        # How many neighbours each nearest-neighbour query asked for.
        self.nearest_limits: List[int] = []
        # Whether a query that asks for no order gets its documents by ID
        # all the same. Standard edition does that; Enterprise edition
        # promises no order that the query does not ask for.
        self.orders_by_default = True
        self.reset_counters()

    def reset_counters(self) -> None:
        self.rpcs = 0
        self.commits = 0
        self.reads: collections.Counter = collections.Counter()
        self.projected_reads: collections.Counter = collections.Counter()
        self.writes: collections.Counter = collections.Counter()
        self.deletes: collections.Counter = collections.Counter()

    def now(self) -> datetime:
        """The server clock: commits are more than a millisecond apart."""
        self._clock = max(
            datetime.now(timezone.utc), self._clock + timedelta(microseconds=1001)
        )
        return self._clock

    def begin_rpc(self) -> None:
        """Count one round trip, once `before_rpc_hook` lets it start."""
        if self.before_rpc_hook is not None:
            self.before_rpc_hook()
        self.rpcs += 1

    # -- reads -------------------------------------------------------------

    def get(self, path: Path) -> Optional[Dict[str, Any]]:
        self.reads[path[-2]] += 1
        data = self.docs.get(path)
        return copy.deepcopy(data) if data is not None else None

    def times_of(self, path: Path) -> _Times:
        return self.times.get(path, (None, None))

    def get_all(
        self, paths: Sequence[Path]
    ) -> List[Tuple[Optional[Dict[str, Any]], _Times]]:
        """Read several documents, and their times, in one round trip."""
        self.begin_rpc()
        found = [(self.get(path), self.times_of(path)) for path in paths]
        hook, self.after_get_all_hook = self.after_get_all_hook, None
        if hook is not None:
            hook()
        return found

    def list_ids(self, col_path: Path) -> List[str]:
        """IDs under a collection, including documents that only have children."""
        self.begin_rpc()
        depth = len(col_path)
        response_bytes = sum(
            document_size(path, data)
            for path, data in self.docs.items()
            if len(path) == depth + 1 and path[:depth] == col_path
        )
        if response_bytes > MAX_LIST_RESPONSE_BYTES:
            raise ResourceExhausted(
                f"Received message larger than max ({response_bytes} vs. "
                f"{MAX_LIST_RESPONSE_BYTES})"
            )
        ids = {
            path[depth]
            for path in self.docs
            if len(path) > depth and path[:depth] == col_path
        }
        return sorted(ids)

    def query(
        self,
        col_path: Path,
        filters: Sequence[Any],
        orders: Sequence[Tuple[str, str]],
        limit: Optional[int],
        projection: Optional[List[str]],
        group: bool = False,
        offset: int = 0,
        start_after: Optional[Tuple[Any, ...]] = None,
    ) -> List[_Row]:
        """Run a query on one collection, or on every collection with its ID.

        `start_after` is the position, in the fields of `orders`, that the
        results come after.
        """
        self.begin_rpc()
        depth = len(col_path)
        for flt in filters:
            if flt.op_string == "in" and not 0 < len(flt.value) <= MAX_IN_VALUES:
                raise InvalidArgument(
                    f"'in' filters take 1 to {MAX_IN_VALUES} values, "
                    f"got {len(flt.value)}."
                )
        if group:
            self.group_queries.append(
                (col_path[-1], tuple(flt.field_path for flt in filters))
            )
        rows = [
            (path, data)
            for path, data in self.docs.items()
            if (
                path[-2] == col_path[-1]
                if group
                else len(path) == depth + 1 and path[:depth] == col_path
            )
            and _matches(path, data, filters)
        ]
        rows.sort(key=lambda row: row[0], reverse=not self.orders_by_default)
        for field, direction in reversed(orders):
            rows.sort(
                key=lambda row: _order_value(row, field, as_text=True),
                reverse=direction == firestore.Query.DESCENDING,
            )
        if start_after is not None:
            rows = [
                row
                for row in rows
                if tuple(_order_value(row, field) for field, _ in orders) > start_after
            ]
        rows = rows[offset:]
        if limit is not None:
            rows = rows[:limit]

        results: List[_Row] = []
        for path, data in rows:
            if projection is None:
                self.reads[col_path[-1]] += 1
                results.append((path, copy.deepcopy(data), self.times_of(path)))
            else:
                self.projected_reads[col_path[-1]] += 1
                picked = {key: data[key] for key in projection if key in data}
                results.append((path, copy.deepcopy(picked), self.times_of(path)))
        hook, self.after_query_hook = self.after_query_hook, None
        if hook is not None:
            hook()
        return results

    # -- writes ------------------------------------------------------------

    def _precondition_error(self, error: Exception) -> Exception:
        """The exception a client gets for a failed precondition.

        Against a real database, the gRPC call for a rejected write has been
        seen to end as RESOURCE_EXHAUSTED while its status details carried
        Firestore's code. google-api-core raises ValueError for that mismatch.
        """
        if self.precondition_error_shape == "status_mismatch":
            code = error.grpc_status_code.name  # type: ignore[attr-defined]
            return ValueError(
                f"Code in Status proto (StatusCode.{code}) doesn't match status "
                "code (StatusCode.RESOURCE_EXHAUSTED)"
            )
        return error

    def commit(
        self,
        ops: Sequence[_BatchOp],
        unchanged_since: Optional[Dict[Path, Optional[datetime]]] = None,
    ) -> None:
        """Apply writes, all or none.

        `unchanged_since` holds, for the writes that have one, the update time
        their document must still have.
        """
        self.begin_rpc()
        self.commits += 1
        if self.fail_commit_at is not None and self.commits == self.fail_commit_at:
            raise self.commit_failure

        request_bytes = 0
        created: set = set()
        for kind, path, data in ops:
            if path in (unchanged_since or {}):
                if self.times_of(path)[1] != (unchanged_since or {})[path]:
                    raise self._precondition_error(
                        FailedPrecondition(
                            "the stored version does not match the required "
                            f"base version: {'/'.join(path)}"
                        )
                    )
            if data is None:
                continue
            _check_storable(data)
            if kind == "update":
                if path not in self.docs:
                    raise self._precondition_error(
                        NotFound(f"No document to update: {'/'.join(path)}")
                    )
                data = {**self.docs[path], **data}
            size = document_size(path, data)
            if size > MAX_DOCUMENT_BYTES:
                raise InvalidArgument(
                    f"Document '{'/'.join(path)}' is {size} bytes, over the "
                    f"{MAX_DOCUMENT_BYTES} byte limit."
                )
            request_bytes += size
            if kind == "create":
                if path in self.docs or path in created:
                    raise self._precondition_error(
                        AlreadyExists(f"Document already exists: {'/'.join(path)}")
                    )
                created.add(path)
        if request_bytes > MAX_REQUEST_BYTES:
            raise InvalidArgument(
                f"Request is {request_bytes} bytes, over the "
                f"{MAX_REQUEST_BYTES} byte limit."
            )

        now = self.now()
        for kind, path, data in ops:
            if data is None:
                self.deletes[path[-2]] += 1
                self.docs.pop(path, None)
                self.times.pop(path, None)
                continue
            self.writes[path[-2]] += 1
            if kind == "update":
                self.docs[path].update(_resolved(data, now))
            else:
                self.docs[path] = _resolved(data, now)
            self.times[path] = (self.times.get(path, (now, now))[0], now)
        self.commit_log.append([path for _, path, _ in ops])


def _order_value(
    row: Tuple[Path, Dict[str, Any]], field: str, as_text: bool = False
) -> Any:
    """What a query orders a document by: its path, or the value of a field."""
    path, data = row
    if field == "__name__":
        return path
    return str(data.get(field, "")) if as_text else data.get(field)


def _matches(path: Path, data: Dict[str, Any], filters: Sequence[Any]) -> bool:
    for flt in filters:
        value: Any
        if flt.field_path == "__name__":
            # Document names compare by path; the filter value is a reference.
            value, wanted = path, flt.value._path
        else:
            value, wanted = data.get(flt.field_path), flt.value
        if flt.op_string == "<":
            if value is None or not value < wanted:
                return False
        elif flt.op_string == "<=":
            if value is None or not value <= wanted:
                return False
        elif flt.op_string == ">":
            if value is None or not value > wanted:
                return False
        elif flt.op_string == ">=":
            if value is None or not value >= wanted:
                return False
        elif flt.op_string == "==":
            if value != wanted:
                return False
        elif flt.op_string == "in":
            if value is None or value not in wanted:
                return False
        else:
            raise NotImplementedError(f"Unsupported filter operator: {flt.op_string}")
    return True


def _cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    norms = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(y * y for y in right))
    if not norms:
        return 1.0
    return 1.0 - sum(x * y for x, y in zip(left, right)) / norms


class FakeSnapshot:
    def __init__(
        self,
        reference: Any,
        data: Optional[Dict[str, Any]],
        times: _Times = (None, None),
    ) -> None:
        self.reference = reference
        self.id: str = reference.id
        self.exists = data is not None
        self.create_time, self.update_time = times if self.exists else (None, None)
        self._data = data

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


def _masked(
    data: Optional[Dict[str, Any]], field_paths: Optional[Iterable[str]]
) -> Optional[Dict[str, Any]]:
    """The fields of a document that a batch get was asked for."""
    if data is None or field_paths is None:
        return data
    return {name: data[name] for name in field_paths if name in data}


class _QueryState:
    """Query definition shared by the sync and async query classes."""

    def __init__(
        self,
        store: FakeFirestore,
        col_path: Path,
        filters: Sequence[Any] = (),
        orders: Sequence[Tuple[str, str]] = (),
        limit_count: Optional[int] = None,
        projection: Optional[List[str]] = None,
        group: bool = False,
        offset_count: int = 0,
        cursor: Optional[Tuple[Any, ...]] = None,
    ) -> None:
        self._store = store
        self._col_path = col_path
        self._filters = list(filters)
        self._orders = list(orders)
        self._limit = limit_count
        self._projection = projection
        self._group = group
        self._offset = offset_count
        self._cursor = cursor

    def _derive(self, **changes: Any) -> Any:
        state: Dict[str, Any] = {
            "filters": self._filters,
            "orders": self._orders,
            "limit_count": self._limit,
            "projection": self._projection,
            "group": self._group,
            "offset_count": self._offset,
            "cursor": self._cursor,
        }
        state.update(changes)
        return self._query_class()(self._store, self._col_path, **state)

    def _query_class(self) -> Any:
        raise NotImplementedError

    def where(self, *, filter: Any) -> Any:
        return self._derive(filters=[*self._filters, filter])

    def order_by(self, field: str, direction: str = firestore.Query.ASCENDING) -> Any:
        return self._derive(orders=[*self._orders, (field, direction)])

    def start_after(self, snapshot: FakeSnapshot) -> Any:
        """Continue after a document that an earlier page of the query returned.

        Like the Firestore client, this takes the position from the fields
        the query is ordered by, which the snapshot must hold.
        """
        assert self._orders, "the fake needs the order of a query with a cursor"
        data = snapshot.to_dict() or {}
        missing = [
            field
            for field, _ in self._orders
            if field != "__name__" and field not in data
        ]
        if missing:
            raise ValueError(f"The cursor has no value for the fields {missing}.")
        row = (snapshot.reference._path, data)
        position = tuple(_order_value(row, field) for field, _ in self._orders)
        return self._derive(cursor=position)

    def limit(self, count: int) -> Any:
        return self._derive(limit_count=count)

    def offset(self, count: int) -> Any:
        return self._derive(offset_count=count)

    def select(self, field_paths: Iterable[str]) -> Any:
        return self._derive(projection=list(field_paths))

    def _rows(self) -> List[_Row]:
        return self._store.query(
            self._col_path,
            self._filters,
            self._orders,
            self._limit,
            self._projection,
            self._group,
            self._offset,
            self._cursor,
        )

    def _nearest_rows(
        self,
        vector_field: str,
        query_vector: Sequence[float],
        limit: int,
        distance_result_field: Optional[str],
    ) -> List[_Row]:
        """The documents this query matches, nearest to a vector first."""
        if not 0 < limit <= MAX_NEAREST_NEIGHBORS:
            raise InvalidArgument(
                f"A nearest-neighbour query returns 1 to {MAX_NEAREST_NEIGHBORS} "
                f"documents, got limit={limit}."
            )
        self._store.nearest_limits.append(limit)
        scored = []
        for path, data, times in self._rows():
            vector = data.get(vector_field)
            if isinstance(vector, Vector) and len(vector) == len(query_vector):
                distance = _cosine_distance(vector, query_vector)
                scored.append((distance, path, data, times))
        scored.sort(key=lambda row: (row[0], row[1]))
        rows: List[_Row] = []
        for distance, path, data, times in scored[:limit]:
            if distance_result_field is not None:
                data = {**data, distance_result_field: distance}
            rows.append((path, data, times))
        return rows


# -- synchronous facade ----------------------------------------------------


class FakeQuery(_QueryState):
    def _query_class(self) -> Any:
        return FakeQuery

    def stream(self) -> Iterator[FakeSnapshot]:
        for path, data, times in self._rows():
            yield FakeSnapshot(FakeDocumentRef(self._store, path), data, times)

    def find_nearest(
        self,
        vector_field: str,
        query_vector: Sequence[float],
        limit: int,
        distance_measure: Any,
        *,
        distance_result_field: Optional[str] = None,
    ) -> FakeVectorQuery:
        assert distance_measure.name == "COSINE", "the fake only knows cosine"
        rows = lambda: self._nearest_rows(  # noqa: E731
            vector_field, list(query_vector), limit, distance_result_field
        )
        return FakeVectorQuery(self._store, rows)


class FakeVectorQuery:
    def __init__(self, store: FakeFirestore, rows: Callable[[], List[Any]]) -> None:
        self._store = store
        self._rows = rows

    def stream(self) -> Iterator[FakeSnapshot]:
        for path, data, times in self._rows():
            yield FakeSnapshot(FakeDocumentRef(self._store, path), data, times)


class FakeCollectionRef(FakeQuery):
    def document(self, doc_id: str) -> FakeDocumentRef:
        return FakeDocumentRef(self._store, (*self._col_path, doc_id))

    def list_documents(self) -> Iterator[FakeDocumentRef]:
        for doc_id in self._store.list_ids(self._col_path):
            yield FakeDocumentRef(self._store, (*self._col_path, doc_id))


class FakeDocumentRef:
    def __init__(self, store: FakeFirestore, path: Path) -> None:
        self._store = store
        self._path = path
        self.id = path[-1]
        self.path = "/".join(path)

    @property
    def parent(self) -> FakeCollectionRef:
        return FakeCollectionRef(self._store, self._path[:-1])

    def collection(self, name: str) -> FakeCollectionRef:
        return FakeCollectionRef(self._store, (*self._path, name))

    def get(self) -> FakeSnapshot:
        self._store.begin_rpc()
        data = self._store.get(self._path)
        return FakeSnapshot(self, data, self._store.times_of(self._path))


class FakeBatch:
    def __init__(self, store: FakeFirestore) -> None:
        self._store = store
        self._ops: List[_BatchOp] = []
        self._unchanged_since: Dict[Path, Optional[datetime]] = {}

    def set(self, ref: Any, data: Dict[str, Any], merge: bool = False) -> None:
        assert not merge, "the checkpointer never merges"
        self._ops.append(("set", ref._path, data))

    def create(self, ref: Any, data: Dict[str, Any]) -> None:
        self._ops.append(("create", ref._path, data))

    def update(self, ref: Any, data: Dict[str, Any], option: Any = None) -> None:
        self._ops.append(("update", ref._path, data))
        self._require(ref, option)

    def delete(self, ref: Any, option: Any = None) -> None:
        self._ops.append(("delete", ref._path, None))
        self._require(ref, option)

    def _require(self, ref: Any, option: Any) -> None:
        if option is not None:
            self._unchanged_since[ref._path] = option.last_update_time

    def commit(self) -> None:
        self._store.commit(self._ops, self._unchanged_since)


class FakeTransport:
    """Stands for the gRPC transport that a client opens on its first call."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeAsyncTransport(FakeTransport):
    async def close(self) -> None:  # type: ignore[override]
        self.closed = True


class FakeClient:
    def __init__(
        self, store: Optional[FakeFirestore] = None, user_agent: str = ""
    ) -> None:
        self.store = store if store is not None else FakeFirestore()
        self._client_info = SimpleNamespace(user_agent=user_agent)
        self._transport = FakeTransport()

    def collection(self, name: str) -> FakeCollectionRef:
        return FakeCollectionRef(self.store, tuple(name.split("/")))

    def collection_group(self, collection_id: str) -> FakeQuery:
        return FakeQuery(self.store, (collection_id,), group=True)

    def batch(self) -> FakeBatch:
        return FakeBatch(self.store)

    def write_option(self, *, last_update_time: Any) -> SimpleNamespace:
        return SimpleNamespace(last_update_time=last_update_time)

    def get_all(
        self,
        refs: Iterable[FakeDocumentRef],
        field_paths: Optional[Iterable[str]] = None,
    ) -> Iterator[FakeSnapshot]:
        # Firestore returns the documents of a batch get in no particular order.
        refs = list(refs)[::-1]
        found = self.store.get_all([ref._path for ref in refs])
        for ref, (data, times) in zip(refs, found):
            yield FakeSnapshot(ref, _masked(data, field_paths), times)


# -- asynchronous facade ---------------------------------------------------


class FakeAsyncQuery(_QueryState):
    def _query_class(self) -> Any:
        return FakeAsyncQuery

    async def stream(self) -> AsyncIterator[FakeSnapshot]:
        for path, data, times in self._rows():
            yield FakeSnapshot(FakeAsyncDocumentRef(self._store, path), data, times)

    def find_nearest(
        self,
        vector_field: str,
        query_vector: Sequence[float],
        limit: int,
        distance_measure: Any,
        *,
        distance_result_field: Optional[str] = None,
    ) -> FakeAsyncVectorQuery:
        assert distance_measure.name == "COSINE", "the fake only knows cosine"
        rows = lambda: self._nearest_rows(  # noqa: E731
            vector_field, list(query_vector), limit, distance_result_field
        )
        return FakeAsyncVectorQuery(self._store, rows)


class FakeAsyncVectorQuery:
    def __init__(self, store: FakeFirestore, rows: Callable[[], List[Any]]) -> None:
        self._store = store
        self._rows = rows

    async def stream(self) -> AsyncIterator[FakeSnapshot]:
        for path, data, times in self._rows():
            yield FakeSnapshot(FakeAsyncDocumentRef(self._store, path), data, times)


class FakeAsyncCollectionRef(FakeAsyncQuery):
    def document(self, doc_id: str) -> FakeAsyncDocumentRef:
        return FakeAsyncDocumentRef(self._store, (*self._col_path, doc_id))

    async def list_documents(self) -> AsyncIterator[FakeAsyncDocumentRef]:
        for doc_id in self._store.list_ids(self._col_path):
            yield FakeAsyncDocumentRef(self._store, (*self._col_path, doc_id))


class FakeAsyncDocumentRef:
    def __init__(self, store: FakeFirestore, path: Path) -> None:
        self._store = store
        self._path = path
        self.id = path[-1]
        self.path = "/".join(path)

    @property
    def parent(self) -> FakeAsyncCollectionRef:
        return FakeAsyncCollectionRef(self._store, self._path[:-1])

    def collection(self, name: str) -> FakeAsyncCollectionRef:
        return FakeAsyncCollectionRef(self._store, (*self._path, name))

    async def get(self) -> FakeSnapshot:
        self._store.begin_rpc()
        data = self._store.get(self._path)
        return FakeSnapshot(self, data, self._store.times_of(self._path))


class FakeAsyncBatch(FakeBatch):
    async def commit(self) -> None:  # type: ignore[override]
        self._store.commit(self._ops, self._unchanged_since)


class FakeAsyncClient:
    def __init__(
        self, store: Optional[FakeFirestore] = None, user_agent: str = ""
    ) -> None:
        self.store = store if store is not None else FakeFirestore()
        self._client_info = SimpleNamespace(user_agent=user_agent)
        self._transport = FakeAsyncTransport()

    def collection(self, name: str) -> FakeAsyncCollectionRef:
        return FakeAsyncCollectionRef(self.store, tuple(name.split("/")))

    def collection_group(self, collection_id: str) -> FakeAsyncQuery:
        return FakeAsyncQuery(self.store, (collection_id,), group=True)

    def batch(self) -> FakeAsyncBatch:
        return FakeAsyncBatch(self.store)

    def write_option(self, *, last_update_time: Any) -> SimpleNamespace:
        return SimpleNamespace(last_update_time=last_update_time)

    async def get_all(
        self,
        refs: Iterable[FakeAsyncDocumentRef],
        field_paths: Optional[Iterable[str]] = None,
    ) -> AsyncIterator[FakeSnapshot]:
        refs = list(refs)[::-1]
        found = self.store.get_all([ref._path for ref in refs])
        for ref, (data, times) in zip(refs, found):
            yield FakeSnapshot(ref, _masked(data, field_paths), times)
