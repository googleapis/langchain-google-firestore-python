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


"""Helpers of `FirestoreStore`: document IDs, values, filters and writes."""

from __future__ import annotations

import hashlib
import json
import operator
import re
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple, cast
from urllib.parse import quote

from google.api_core.exceptions import FailedPrecondition, NotFound
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from google.cloud.firestore_v1.base_vector_query import (  # type: ignore
    DistanceMeasure,
)
from google.cloud.firestore_v1.vector import Vector  # type: ignore
from langgraph.store.base import (
    InvalidNamespaceError,
    Item,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    SearchItem,
    SearchOp,
    get_text_at_path,
    tokenize_path,
)

VECTOR_COLLECTION_SUFFIX = "Vectors"

SCAN_PAGE_SIZE = 100
NAMESPACE_PAGE_SIZE = 50
# Firestore's limits on vector search.
MAX_VECTOR_DIMENSIONS = 2048
MAX_NEAREST_NEIGHBORS = 1000

# A semantic search asks for more neighbours than it returns, because several
# vectors can belong to one item and some hits are dropped by the filter.
_NEIGHBOR_FACTOR = 4
_MIN_NEIGHBORS = 20

# An item's document ID is its namespace and key:
#
#     $users$u1!profile        namespace ("users", "u1"), key "profile"
#
# Labels and keys are percent-encoded, which leaves no character below "%",
# so "!", "#" and "$" can only be the separators written here. They sort
# before "%" and therefore before every label character. Sorted by ID, the
# items of a namespace come first, then the namespaces below it, and nothing
# else falls in between: a namespace and everything under it is one ID range.
_LABEL_MARK = "$"
_KEY_MARK = "!"
_HASHED_KEY_MARK = "#"
_AFTER_KEYS = '"'
_AFTER_SUBTREE = "%"
_MAX_NAMESPACE_ID_BYTES = 1200
_MAX_ITEM_ID_BYTES = 1400
# The ID of a vector document ends in the number of the vector within its
# item, always written with this many digits: sorted by ID, the vectors of an
# item are then in the order of their numbers, and those from some number on
# are one ID range.
_VECTOR_NUMBER_DIGITS = 7
_MAX_ITEM_VECTORS = 10**_VECTOR_NUMBER_DIGITS

_NAME = "__name__"
_DISTANCE_FIELD = "distance"
_RESERVED_FIELD_NAME = re.compile(r"__.*__", re.DOTALL)
_MAX_NATIVE_DEPTH = 18
# Firestore limits the path of a field: the names from the top of the document
# down to the field, with one byte between them. In the path of a field inside
# a list, this name stands where the name of the list would.
_MAX_FIELD_PATH_BYTES = 1500
_LIST_NAME_IN_PATHS = "array"
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1

_RANGE_OPERATORS: Dict[str, Callable[[Any, Any], bool]] = {
    "$gt": operator.gt,
    "$gte": operator.ge,
    "$lt": operator.lt,
    "$lte": operator.le,
}
_OPERATORS = {"$eq", "$ne", *_RANGE_OPERATORS}

# How a commit fails when one of its writes finds its document changed:
# NOT_FOUND for an `update` of a document that is gone, FAILED_PRECONDITION
# for a write to a document that was written again. Against a real database
# such a call has also been seen to end as RESOURCE_EXHAUSTED with Firestore's
# code only in its status details; google-api-core raises ValueError for that
# mismatch. A ValueError can have other causes, so none of these is taken at
# its word: the caller reads which of its documents changed, and raises the
# error again if none did.
_WRITE_REJECTED = (NotFound, FailedPrecondition, ValueError)

# (kind, document reference, document data); kind is "set", "update" or "delete".
_WriteOp = Tuple[str, Any, Optional[Dict[str, Any]]]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Namespaces and document IDs
# ---------------------------------------------------------------------------


def _check_labels(labels: Sequence[str]) -> None:
    """Apply the label rules of `BaseStore` to ops passed straight to `batch`."""
    for label in labels:
        if not isinstance(label, str):
            raise InvalidNamespaceError(
                f"Invalid namespace label '{label}' found in {tuple(labels)}. "
                f"Namespace labels must be strings, but got {type(label).__name__}."
            )
        if not label:
            raise InvalidNamespaceError(
                f"Namespace labels cannot be empty strings. Got {tuple(labels)}"
            )
        if "." in label or "\x00" in label:
            raise InvalidNamespaceError(
                f"Invalid namespace label '{label}' found in {tuple(labels)}. "
                "Namespace labels cannot contain periods ('.') or NUL bytes."
            )


def _check_ttl(ttl: Optional[float]) -> None:
    """Reject a TTL that gives no time to expire at."""
    if ttl is None:
        return
    try:
        _utcnow() + timedelta(minutes=ttl)
    except (OverflowError, ValueError, TypeError) as error:
        raise ValueError(
            f"ttl must be a number of minutes that leads to a valid time, got {ttl!r}."
        ) from error


def _check_not_negative(name: str, count: Optional[int]) -> None:
    if count is not None and count < 0:
        raise ValueError(f"{name} must not be negative, got {count}.")


def _check_listing(op: ListNamespacesOp) -> None:
    """Reject a namespace listing that cannot be run."""
    conditions = op.match_conditions or ()
    for condition in conditions:
        _check_labels(condition.path)
        if condition.match_type not in ("prefix", "suffix"):
            raise ValueError(f"Unsupported match type: {condition.match_type}")
    # Fails for a prefix that is too long to be part of a document ID.
    _listing_range(conditions)
    _check_not_negative("offset", op.offset)
    _check_not_negative("max_depth", op.max_depth)


def _namespace_id(namespace: Sequence[str]) -> str:
    """Encode a namespace as the start of a document ID."""
    encoded = "".join(_LABEL_MARK + quote(label, safe="") for label in namespace)
    if len(encoded) > _MAX_NAMESPACE_ID_BYTES:
        raise InvalidNamespaceError(
            f"Namespace {tuple(namespace)} is too long to be part of a Firestore "
            f"document ID: {len(encoded)} bytes encoded, limit "
            f"{_MAX_NAMESPACE_ID_BYTES}."
        )
    return encoded


def _item_id(namespace: Sequence[str], key: str) -> str:
    """Document ID of the item with this namespace and key."""
    prefix = _namespace_id(namespace) + _KEY_MARK
    encoded = prefix + quote(key, safe="")
    if len(encoded) > _MAX_ITEM_ID_BYTES:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        encoded = prefix + _HASHED_KEY_MARK + digest
    return encoded


def _vector_id(item_id: str, index: int) -> str:
    return f"{item_id}{_KEY_MARK}{index:0{_VECTOR_NUMBER_DIGITS}d}"


def _subtree_range(namespace: Sequence[str]) -> Tuple[str, str]:
    """The ID range [start, end) of a namespace and of every namespace below it."""
    base = _namespace_id(namespace)
    if not base:
        return _LABEL_MARK, _AFTER_SUBTREE
    return base + _KEY_MARK, base + _AFTER_SUBTREE


def _id_range_query(
    collection: Any, start: str, end: str, after_start: bool = False
) -> Any:
    """Query the documents whose ID is in [start, end), in ID order.

    With `after_start`, the range begins just after `start` instead. The
    order is asked for: Enterprise edition returns documents in ID order only
    when the query says so.
    """
    lower = FieldFilter(_NAME, ">" if after_start else ">=", collection.document(start))
    upper = FieldFilter(_NAME, "<", collection.document(end))
    return collection.where(filter=lower).where(filter=upper).order_by(_NAME)


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _is_native(value: Any, depth: int = 0, path_bytes: int = len("value")) -> bool:
    """Whether Firestore can hold a JSON value as a field of its own types.

    Firestore has no array directly inside an array, no empty or `__x__` map
    key, no integer beyond 64 bits, at most 20 levels of nesting, and no field
    path over 1,500 bytes. `path_bytes` is the size of the path down to
    `value`, or for a list down to its elements; an item's value is the field
    `value` of its document.
    """
    if value is None or isinstance(value, (bool, float, str)):
        return True
    if isinstance(value, int):
        return _INT64_MIN <= value <= _INT64_MAX
    if depth >= _MAX_NATIVE_DEPTH:
        return False
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                return False
            if _RESERVED_FIELD_NAME.fullmatch(key):
                return False
            key_path_bytes = path_bytes + 1 + len(key.encode("utf-8"))
            if key_path_bytes > _MAX_FIELD_PATH_BYTES:
                return False
            if isinstance(item, (list, tuple)):
                key_path_bytes = path_bytes + 1 + len(_LIST_NAME_IN_PATHS)
            if not _is_native(item, depth + 1, key_path_bytes):
                return False
        return True
    if isinstance(value, (list, tuple)):
        return all(
            not isinstance(item, (list, tuple))
            and _is_native(item, depth + 1, path_bytes)
            for item in value
        )
    return False


def _value_fields(value: Dict[str, Any]) -> Dict[str, Any]:
    """The fields that store an item's value."""
    if _is_native(value):
        return {"value": value}
    return {"value_json": json.dumps(value, ensure_ascii=False)}


def _stored_value(data: Dict[str, Any]) -> Dict[str, Any]:
    if "value_json" in data:
        return cast(Dict[str, Any], json.loads(data["value_json"]))
    return cast(Dict[str, Any], data.get("value") or {})


def _item(snapshot: Any) -> Item:
    data = snapshot.to_dict() or {}
    # Firestore records when a document was created, and an overwrite keeps
    # that time. `updated_at` is a server timestamp of the last put; it is
    # rounded down to the millisecond, so on a new item it can fall just
    # before the creation time.
    created_at = snapshot.create_time
    return Item(
        value=_stored_value(data),
        key=data["key"],
        namespace=tuple(data["namespace"]),
        created_at=created_at,
        updated_at=max(data.get("updated_at") or snapshot.update_time, created_at),
    )


def _search_item(snapshot: Any, score: Optional[float]) -> SearchItem:
    item = _item(snapshot)
    return SearchItem(
        namespace=item.namespace,
        key=item.key,
        value=item.value,
        created_at=item.created_at,
        updated_at=item.updated_at,
        score=score,
    )


def _is_expired(data: Dict[str, Any], now: datetime) -> bool:
    expires_at = data.get("expires_at")
    return expires_at is not None and expires_at <= now


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def _check_filter(filter_: Optional[Dict[str, Any]]) -> None:
    """Reject a filter with an operator that is not supported."""
    for expected in (filter_ or {}).values():
        _check_condition(expected)


def _check_condition(expected: Any) -> None:
    if isinstance(expected, (list, tuple)):
        for item in expected:
            _check_condition(item)
        return
    if not isinstance(expected, dict):
        return
    if any(str(key).startswith("$") for key in expected):
        for name in expected:
            if name not in _OPERATORS:
                raise ValueError(f"Unsupported operator: {name}")
        return
    for nested in expected.values():
        _check_condition(nested)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same(left: Any, right: Any) -> bool:
    """Whether two JSON values are equal.

    As in JSON, and unlike Python's `==`, `True` is not `1`.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return bool(left == right)


def _apply_operator(actual: Any, name: str, operand: Any) -> bool:
    if name == "$eq":
        return _same(actual, operand)
    if name == "$ne":
        return not _same(actual, operand)
    # Order is only defined between two numbers or between two strings. A
    # missing field, or a value of another type, matches no range.
    comparable = (_is_number(actual) and _is_number(operand)) or (
        isinstance(actual, str) and isinstance(operand, str)
    )
    return comparable and _RANGE_OPERATORS[name](actual, operand)


def _matches_condition(actual: Any, expected: Any) -> bool:
    """Compare one field of a value with a filter condition.

    A plain condition is an equality test: a dict matches a dict that contains
    it, a list matches a list of the same length item by item, and a missing
    field equals `None`.
    """
    if isinstance(expected, dict):
        if any(str(key).startswith("$") for key in expected):
            return all(
                _apply_operator(actual, name, operand)
                for name, operand in expected.items()
            )
        return isinstance(actual, dict) and all(
            _matches_condition(actual.get(key), nested)
            for key, nested in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_matches_condition(a, e) for a, e in zip(actual, expected))
        )
    return _same(actual, expected)


def _matches_filter(value: Dict[str, Any], filter_: Optional[Dict[str, Any]]) -> bool:
    return all(
        _matches_condition(value.get(key), expected)
        for key, expected in (filter_ or {}).items()
    )


def _visible(snapshot: Any, op: SearchOp, now: datetime, omit_expired: bool) -> bool:
    """Whether a stored item belongs in the results of a search."""
    data = snapshot.to_dict() or {}
    if omit_expired and _is_expired(data, now):
        return False
    return _matches_filter(_stored_value(data), op.filter)


# ---------------------------------------------------------------------------
# Namespace listing
# ---------------------------------------------------------------------------


def _matches_namespace(condition: MatchCondition, namespace: Tuple[str, ...]) -> bool:
    """Whether a namespace starts (or ends) with a path; `*` is any one label."""
    path = condition.path
    if len(namespace) < len(path):
        return False
    if condition.match_type == "prefix":
        pairs = zip(namespace, path)
    else:
        pairs = zip(reversed(namespace), reversed(path))
    return all(wanted in ("*", label) for label, wanted in pairs)


def _listing_range(conditions: Sequence[MatchCondition]) -> Tuple[str, str]:
    """The smallest ID range that holds every namespace the conditions accept."""
    longest: Tuple[str, ...] = ()
    for condition in conditions:
        if condition.match_type != "prefix":
            continue
        labels: List[str] = []
        for label in condition.path:
            if label == "*":
                break
            labels.append(label)
        if len(labels) > len(longest):
            longest = tuple(labels)
    return _subtree_range(longest)


class _NamespaceScan:
    """Collects the distinct namespaces of items read in ID order.

    Items of one namespace are next to each other in ID order, and so are the
    namespaces that shorten to the same `max_depth` labels, so a namespace is
    new exactly when it differs from the last one collected.
    """

    def __init__(self, op: ListNamespacesOp, now: datetime, omit_expired: bool) -> None:
        self._conditions = op.match_conditions or ()
        self._max_depth = op.max_depth
        self._limit = op.limit
        self._wanted = op.offset + op.limit
        self._offset = op.offset
        self._now = now
        self._omit_expired = omit_expired
        self._found: List[Tuple[str, ...]] = []
        # Where the next page starts, and whether it starts after that ID.
        self.start, self.end = _listing_range(self._conditions)
        self.after_start = False

    @property
    def done(self) -> bool:
        if self._limit <= 0:
            return True
        return len(self._found) >= self._wanted or self.start >= self.end

    @property
    def result(self) -> List[Tuple[str, ...]]:
        return self._found[self._offset : self._wanted]

    def _shortened(self, namespace: Tuple[str, ...]) -> Tuple[str, ...]:
        return namespace if self._max_depth is None else namespace[: self._max_depth]

    def add_page(self, page: Sequence[Any]) -> None:
        """Take a page of items and move the start of the next page."""
        counted = False
        namespace: Tuple[str, ...] = ()
        for snapshot in page:
            data = snapshot.to_dict() or {}
            namespace = tuple(data["namespace"])
            counted = not (self._omit_expired and _is_expired(data, self._now))
            if not counted:
                continue
            if not all(_matches_namespace(c, namespace) for c in self._conditions):
                continue
            shortened = self._shortened(namespace)
            if not self._found or self._found[-1] != shortened:
                self._found.append(shortened)

        if len(page) < NAMESPACE_PAGE_SIZE:
            # A page that is not full is the last one.
            self.start = self.end
            return
        shortened = self._shortened(namespace)
        if not counted:
            # The last item has expired, but a later item of its namespace may
            # not have: read on from the item after it.
            self.start, self.after_start = page[-1].id, True
        elif shortened != namespace and self._found and self._found[-1] == shortened:
            # Everything else below the shortened namespace would repeat it.
            self.start = _namespace_id(shortened) + _AFTER_SUBTREE
            self.after_start = False
        else:
            # The other items of the last namespace would repeat it.
            self.start = _namespace_id(namespace) + _AFTER_KEYS
            self.after_start = False


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


class _Hit(NamedTuple):
    """A stored vector returned by a nearest-neighbour query."""

    item_id: str
    version: str
    distance: float


def _hit(snapshot: Any) -> _Hit:
    data = snapshot.to_dict() or {}
    return _Hit(data["item"], data["version"], data[_DISTANCE_FIELD])


def _is_current(snapshot: Any, hit: _Hit) -> bool:
    """Whether an item, as it was read, has the vector that was found for it.

    An item that was not read, or that is gone, has none.
    """
    if snapshot is None:
        return False
    return bool((snapshot.to_dict() or {}).get("vector_version") == hit.version)


def _items_to_read(hits: Sequence[_Hit], snapshots: Dict[str, Any]) -> List[str]:
    """IDs of the items of `hits` to read: those not read at the version found.

    A search can take several rounds. An item that is written between two of
    them has new vectors, which the snapshot of an earlier round does not match.
    """
    stale = {
        hit.item_id for hit in hits if not _is_current(snapshots.get(hit.item_id), hit)
    }
    return sorted(stale)


def _rank(
    hits: Sequence[_Hit],
    snapshots: Dict[str, Any],
    op: SearchOp,
    now: datetime,
    omit_expired: bool,
) -> List[Tuple[Any, float]]:
    """Turn nearest vectors into (item, score) pairs, best first.

    An item is scored by its nearest vector. A vector is ignored when its item
    is gone or has been written again since, which is how vectors left behind
    by an overwrite or a delete stay out of the results.
    """
    ranked: List[Tuple[Any, float]] = []
    seen = set()
    for hit in hits:
        snapshot = snapshots.get(hit.item_id)
        if hit.item_id in seen or not _is_current(snapshot, hit):
            continue
        seen.add(hit.item_id)
        if _visible(snapshot, op, now, omit_expired):
            ranked.append((snapshot, 1.0 - hit.distance))
    return ranked


def _neighbor_count(wanted: int) -> int:
    return min(MAX_NEAREST_NEIGHBORS, max(wanted * _NEIGHBOR_FACTOR, _MIN_NEIGHBORS))


def _nearest_query(
    vectors: Any, namespace_prefix: Sequence[str], embedding: Sequence[float], k: int
) -> Any:
    start, end = _subtree_range(namespace_prefix)
    in_subtree = vectors.where(filter=FieldFilter("namespace_path", ">=", start)).where(
        filter=FieldFilter("namespace_path", "<", end)
    )
    return in_subtree.find_nearest(
        vector_field="embedding",
        query_vector=Vector(embedding),
        limit=k,
        distance_measure=DistanceMeasure.COSINE,
        distance_result_field=_DISTANCE_FIELD,
    )


def _texts_to_embed(
    op: PutOp, default_fields: Sequence[Tuple[str, Any]]
) -> List[Tuple[str, str]]:
    """The (field, text) pairs of a value that get a vector each."""
    if op.value is None or op.index is False:
        return []
    fields = (
        default_fields
        if op.index is None
        else [(path, _tokenized(path)) for path in op.index]
    )
    texts: List[Tuple[str, str]] = []
    for path, tokens in fields:
        found = get_text_at_path(op.value, tokens)
        if len(found) == 1:
            texts.append((path, found[0]))
        else:
            texts.extend((f"{path}.{i}", text) for i, text in enumerate(found))
    return texts


def _tokenized(path: str) -> Any:
    return path if path == "$" else tokenize_path(path)


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


class _PendingPut(NamedTuple):
    """A put or delete, with the texts whose vectors it stores."""

    op: PutOp
    item_id: str
    texts: List[Tuple[str, str]]


class _Refresh(NamedTuple):
    """An item that was read, and what pushes back its expiry."""

    snapshot: Any
    vector_refs: List[Any]
    expires_at: datetime


def _refreshes(
    snapshots: Sequence[Any], vectors: Optional[Any], now: datetime
) -> List[_Refresh]:
    """What pushes back the expiry of the items, of those read, that have a TTL.

    `vectors` is the vector collection, or None for a store without an index,
    which leaves that collection alone.
    """
    refreshes: List[_Refresh] = []
    for snapshot in snapshots:
        data = snapshot.to_dict() or {}
        if data.get("ttl_minutes") is None:
            continue
        refs: List[Any] = []
        if vectors is not None:
            numbers = range(data.get("vector_count", 0))
            refs = [vectors.document(_vector_id(snapshot.id, i)) for i in numbers]
        expires_at = now + timedelta(minutes=data["ttl_minutes"])
        refreshes.append(_Refresh(snapshot, refs, expires_at))
    return refreshes


def _refresh_refs(refreshes: Sequence[_Refresh]) -> List[Any]:
    """References of the documents that the refreshes update."""
    return [
        ref
        for refresh in refreshes
        for ref in (refresh.snapshot.reference, *refresh.vector_refs)
    ]


def _refresh_batches(
    firestore_client: Any, refreshes: Sequence[_Refresh], batch_size: int
) -> List[Any]:
    """Batches, of up to `batch_size` writes, that push back expiries.

    The update of an item is rejected when the item was written since it was
    read: the expiry to push back is no longer its own. An item and its
    vectors share a batch when they fit in one, so that they are refreshed
    together or not at all.
    """
    batches: List[Any] = []
    room = 0
    for snapshot, vector_refs, expires_at in refreshes:
        unchanged = firestore_client.write_option(last_update_time=snapshot.update_time)
        updates = [(snapshot.reference, unchanged)]
        updates.extend((ref, None) for ref in vector_refs)
        if len(updates) > room:
            room = 0
        for ref, option in updates:
            if not room:
                batches.append(firestore_client.batch())
                room = batch_size
            batches[-1].update(ref, {"expires_at": expires_at}, option=option)
            room -= 1
    return batches


def _unchanged_refreshes(
    refreshes: Sequence[_Refresh], update_times: Dict[str, Any]
) -> List[_Refresh]:
    """Drop the refreshes of items written since they were read.

    `update_times` maps the path of each document that exists to the time it
    was last written. The vectors that are gone are dropped from the rest.
    """
    return [
        refresh._replace(
            vector_refs=[ref for ref in refresh.vector_refs if ref.path in update_times]
        )
        for refresh in refreshes
        if update_times.get(refresh.snapshot.reference.path)
        == refresh.snapshot.update_time
    ]


def _expired_query(collection: Any, now: datetime, page_size: int) -> Any:
    """Query a page of the documents that have expired, oldest expiry first.

    The order is spelled out so that the next page can start after the last
    document of this one, whatever has become of the documents by then.
    """
    return (
        collection.where(filter=FieldFilter("expires_at", "<=", now))
        .order_by("expires_at")
        .order_by(_NAME)
        .select(["expires_at"])
        .limit(page_size)
    )


def _delete_if_unchanged(firestore_client: Any, snapshots: Sequence[Any]) -> Any:
    """A batch that deletes documents unless they were written since read."""
    batch = firestore_client.batch()
    for snapshot in snapshots:
        unchanged = firestore_client.write_option(last_update_time=snapshot.update_time)
        batch.delete(snapshot.reference, option=unchanged)
    return batch


def _unchanged(snapshots: Sequence[Any], update_times: Dict[str, Any]) -> List[Any]:
    """The snapshots of the documents that are still as they were read.

    `update_times` maps the path of each document that exists to the time it
    was last written.
    """
    return [
        snapshot
        for snapshot in snapshots
        if update_times.get(snapshot.reference.path) == snapshot.update_time
    ]
