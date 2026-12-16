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
size limits, and counts what the code under test asks for, so tests can assert
on the number of round trips and documents touched. It is not a substitute for
running against Firestore: it has no indexes, no contention and no latency.
"""

from __future__ import annotations

import collections
import copy
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from google.api_core.exceptions import (
    AlreadyExists,
    InvalidArgument,
    NotFound,
    ResourceExhausted,
)
from google.cloud import firestore  # type: ignore

MAX_DOCUMENT_BYTES = 1_048_576
MAX_REQUEST_BYTES = 10 * 1_048_576
# Listing documents through the Python client against the Firestore emulator
# returns their contents, and fails once one response passes 4 MiB.
MAX_LIST_RESPONSE_BYTES = 4 * 1_048_576

Path = Tuple[str, ...]
# (kind, path, data); kind is "set", "create", "update" or "delete".
_BatchOp = Tuple[str, Path, Optional[Dict[str, Any]]]
# Firestore accepts at most this many values in one `in` filter.
MAX_IN_VALUES = 30


def _value_size(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, (int, float)):
        return 8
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


class FakeFirestore:
    """The shared document store behind the fake sync and async clients."""

    def __init__(self) -> None:
        self.docs: Dict[Path, Dict[str, Any]] = {}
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
        self.reset_counters()

    def reset_counters(self) -> None:
        self.rpcs = 0
        self.commits = 0
        self.reads: collections.Counter = collections.Counter()
        self.projected_reads: collections.Counter = collections.Counter()
        self.writes: collections.Counter = collections.Counter()
        self.deletes: collections.Counter = collections.Counter()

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

    def get_all(self, paths: Sequence[Path]) -> List[Optional[Dict[str, Any]]]:
        """Read several documents in one round trip."""
        self.begin_rpc()
        found = [self.get(path) for path in paths]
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
        order_by: Optional[Tuple[str, str]],
        limit: Optional[int],
        projection: Optional[List[str]],
        group: bool = False,
    ) -> List[Tuple[Path, Dict[str, Any]]]:
        """Run a query on one collection, or on every collection with its ID."""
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
            and _matches(data, filters)
        ]
        if order_by is None:
            rows.sort(key=lambda row: row[0])
        else:
            field, direction = order_by
            rows.sort(
                key=lambda row: str(row[1].get(field, "")),
                reverse=direction == firestore.Query.DESCENDING,
            )
        if limit is not None:
            rows = rows[:limit]

        results: List[Tuple[Path, Dict[str, Any]]] = []
        for path, data in rows:
            if projection is None:
                self.reads[col_path[-1]] += 1
                results.append((path, copy.deepcopy(data)))
            else:
                self.projected_reads[col_path[-1]] += 1
                picked = {key: data[key] for key in projection if key in data}
                results.append((path, copy.deepcopy(picked)))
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
            code = "ALREADY_EXISTS" if isinstance(error, AlreadyExists) else "NOT_FOUND"
            return ValueError(
                f"Code in Status proto (StatusCode.{code}) doesn't match status "
                "code (StatusCode.RESOURCE_EXHAUSTED)"
            )
        return error

    def commit(self, ops: Sequence[_BatchOp]) -> None:
        self.begin_rpc()
        self.commits += 1
        if self.fail_commit_at is not None and self.commits == self.fail_commit_at:
            raise self.commit_failure

        request_bytes = 0
        created: set = set()
        for kind, path, data in ops:
            if data is None:
                continue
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

        for kind, path, data in ops:
            if data is None:
                self.deletes[path[-2]] += 1
                self.docs.pop(path, None)
            elif kind == "update":
                self.writes[path[-2]] += 1
                self.docs[path].update(copy.deepcopy(data))
            else:
                self.writes[path[-2]] += 1
                self.docs[path] = copy.deepcopy(data)
        self.commit_log.append([path for _, path, _ in ops])


def _matches(data: Dict[str, Any], filters: Sequence[Any]) -> bool:
    for flt in filters:
        value = data.get(flt.field_path)
        if flt.op_string == "<":
            if value is None or not value < flt.value:
                return False
        elif flt.op_string == ">":
            if value is None or not value > flt.value:
                return False
        elif flt.op_string == "==":
            if value != flt.value:
                return False
        elif flt.op_string == "in":
            if value is None or value not in flt.value:
                return False
        else:
            raise NotImplementedError(f"Unsupported filter operator: {flt.op_string}")
    return True


class FakeSnapshot:
    def __init__(self, reference: Any, data: Optional[Dict[str, Any]]) -> None:
        self.reference = reference
        self.id: str = reference.id
        self.exists = data is not None
        self._data = data

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


class _QueryState:
    """Query definition shared by the sync and async query classes."""

    def __init__(
        self,
        store: FakeFirestore,
        col_path: Path,
        filters: Sequence[Any] = (),
        order: Optional[Tuple[str, str]] = None,
        limit_count: Optional[int] = None,
        projection: Optional[List[str]] = None,
        group: bool = False,
    ) -> None:
        self._store = store
        self._col_path = col_path
        self._filters = list(filters)
        self._order = order
        self._limit = limit_count
        self._projection = projection
        self._group = group

    def _derive(self, **changes: Any) -> Any:
        state: Dict[str, Any] = {
            "filters": self._filters,
            "order": self._order,
            "limit_count": self._limit,
            "projection": self._projection,
            "group": self._group,
        }
        state.update(changes)
        return self._query_class()(self._store, self._col_path, **state)

    def _query_class(self) -> Any:
        raise NotImplementedError

    def where(self, *, filter: Any) -> Any:
        return self._derive(filters=[*self._filters, filter])

    def order_by(self, field: str, direction: str = firestore.Query.ASCENDING) -> Any:
        return self._derive(order=(field, direction))

    def limit(self, count: int) -> Any:
        return self._derive(limit_count=count)

    def select(self, field_paths: Iterable[str]) -> Any:
        return self._derive(projection=list(field_paths))

    def _rows(self) -> List[Tuple[Path, Dict[str, Any]]]:
        return self._store.query(
            self._col_path,
            self._filters,
            self._order,
            self._limit,
            self._projection,
            self._group,
        )


# -- synchronous facade ----------------------------------------------------


class FakeQuery(_QueryState):
    def _query_class(self) -> Any:
        return FakeQuery

    def stream(self) -> Iterator[FakeSnapshot]:
        for path, data in self._rows():
            yield FakeSnapshot(FakeDocumentRef(self._store, path), data)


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
        return FakeSnapshot(self, self._store.get(self._path))


class FakeBatch:
    def __init__(self, store: FakeFirestore) -> None:
        self._store = store
        self._ops: List[_BatchOp] = []

    def set(self, ref: Any, data: Dict[str, Any], merge: bool = False) -> None:
        assert not merge, "the checkpointer never merges"
        self._ops.append(("set", ref._path, data))

    def create(self, ref: Any, data: Dict[str, Any]) -> None:
        self._ops.append(("create", ref._path, data))

    def update(self, ref: Any, data: Dict[str, Any]) -> None:
        self._ops.append(("update", ref._path, data))

    def delete(self, ref: Any) -> None:
        self._ops.append(("delete", ref._path, None))

    def commit(self) -> None:
        self._store.commit(self._ops)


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

    def get_all(self, refs: Iterable[FakeDocumentRef]) -> Iterator[FakeSnapshot]:
        # Firestore returns the documents of a batch get in no particular order.
        refs = list(refs)[::-1]
        found = self.store.get_all([ref._path for ref in refs])
        for ref, data in zip(refs, found):
            yield FakeSnapshot(ref, data)


# -- asynchronous facade ---------------------------------------------------


class FakeAsyncQuery(_QueryState):
    def _query_class(self) -> Any:
        return FakeAsyncQuery

    async def stream(self) -> AsyncIterator[FakeSnapshot]:
        for path, data in self._rows():
            yield FakeSnapshot(FakeAsyncDocumentRef(self._store, path), data)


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
        return FakeSnapshot(self, self._store.get(self._path))


class FakeAsyncBatch(FakeBatch):
    async def commit(self) -> None:  # type: ignore[override]
        self._store.commit(self._ops)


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

    async def get_all(
        self, refs: Iterable[FakeAsyncDocumentRef]
    ) -> AsyncIterator[FakeSnapshot]:
        refs = list(refs)[::-1]
        found = self.store.get_all([ref._path for ref in refs])
        for ref, data in zip(refs, found):
            yield FakeSnapshot(ref, data)
