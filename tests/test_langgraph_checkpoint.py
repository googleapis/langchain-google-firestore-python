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

from __future__ import annotations

import copy
import sys
from collections.abc import AsyncIterator, Iterable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import patch
from uuid import uuid4

import pytest
from google.cloud import firestore  # type: ignore
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata
from langgraph.checkpoint.conformance import (  # type: ignore[import-untyped]
    checkpointer_test,
    validate,
)
from langgraph.checkpoint.serde.types import ERROR

import langchain_google_firestore
from langchain_google_firestore import FirestoreCheckpointSaver
from langchain_google_firestore.common import (
    async_client_with_user_agent,
    client_with_user_agent,
)
from langchain_google_firestore.langgraph_checkpoint import (
    DEFAULT_COLLECTION,
    IN_FILTER_CHUNK_SIZE,
    USER_AGENT,
    WRITE_BATCH_SIZE,
    _encode_blob_id,
    _encode_doc_id,
)

# ---------------------------------------------------------------------------
# In-memory fake Firestore Client & AsyncClient for deterministic unit tests
# ---------------------------------------------------------------------------


class _InMemoryFirestoreStore:
    """Minimal hierarchical key-value backing store mirroring Firestore semantics."""

    def __init__(self) -> None:
        self.docs: dict[tuple[str, ...], dict[str, Any]] = {}

    def set_doc(
        self, path: tuple[str, ...], data: dict[str, Any], merge: bool = False
    ) -> None:
        if merge and path in self.docs:
            updated = copy.deepcopy(self.docs[path])
            updated.update(copy.deepcopy(data))
            self.docs[path] = updated
        else:
            self.docs[path] = copy.deepcopy(data)

    def delete_doc(self, path: tuple[str, ...]) -> None:
        self.docs.pop(path, None)

    def get_doc(self, path: tuple[str, ...]) -> Optional[dict[str, Any]]:
        data = self.docs.get(path)
        return copy.deepcopy(data) if data is not None else None

    def list_doc_ids(self, col_path: tuple[str, ...]) -> list[str]:
        """Return both existing and phantom parent document IDs in col_path."""
        depth = len(col_path)
        ids: set[str] = set()
        for doc_path in self.docs:
            if len(doc_path) > depth and doc_path[:depth] == col_path:
                ids.add(doc_path[depth])
        return sorted(ids)

    def query_docs(
        self,
        col_path: tuple[str, ...],
        filters: Sequence[Any],
        order_by: Optional[tuple[str, str]],
        limit: Optional[int],
    ) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        depth = len(col_path)
        results: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        for doc_path, data in self.docs.items():
            if len(doc_path) != depth + 1 or doc_path[:depth] != col_path:
                continue
            if not _matches_field_filters(data, filters):
                continue
            results.append((doc_path, copy.deepcopy(data)))

        if order_by is not None:
            field, direction = order_by
            reverse = direction == firestore.Query.DESCENDING
            results.sort(key=lambda item: str(item[1].get(field, "")), reverse=reverse)
        else:
            results.sort(key=lambda item: item[0][-1])

        if limit is not None:
            results = results[:limit]
        return results


def _matches_field_filters(data: dict[str, Any], filters: Sequence[Any]) -> bool:
    for flt in filters:
        val = data.get(flt.field_path)
        op = flt.op_string
        target = flt.value
        if op == "<":
            if val is None or not (val < target):
                return False
        elif op == "in":
            if val not in target:
                return False
        elif op == "==":
            if val != target:
                return False
        else:
            raise NotImplementedError(f"Unsupported filter operator: {op}")
    return True


class _FakeSnapshot:
    def __init__(
        self, reference: Any, data: Optional[dict[str, Any]], exists: bool
    ) -> None:
        self.reference = reference
        self.id = reference.id
        self._data = data
        self.exists = exists

    def to_dict(self) -> Optional[dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


class _FakeSyncBatch:
    def __init__(self, store: _InMemoryFirestoreStore) -> None:
        self._store = store
        self._ops: list[tuple[str, tuple[str, ...], Optional[dict[str, Any]], bool]] = (
            []
        )

    def set(self, ref: _FakeSyncDocRef, data: dict[str, Any], merge: bool = False):
        self._ops.append(("set", ref._path, data, merge))

    def delete(self, ref: _FakeSyncDocRef) -> None:
        self._ops.append(("delete", ref._path, None, False))

    def commit(self) -> None:
        assert len(self._ops) <= WRITE_BATCH_SIZE
        for kind, path, data, merge in self._ops:
            if kind == "set" and data is not None:
                self._store.set_doc(path, data, merge=merge)
            elif kind == "delete":
                self._store.delete_doc(path)
        self._ops.clear()


class _FakeSyncQuery:
    def __init__(
        self,
        store: _InMemoryFirestoreStore,
        col_path: tuple[str, ...],
        filters: Sequence[Any] = (),
        order_by: Optional[tuple[str, str]] = None,
        limit_val: Optional[int] = None,
    ) -> None:
        self._store = store
        self._col_path = col_path
        self._filters = list(filters)
        self._order_by = order_by
        self._limit = limit_val

    def where(self, *, filter: Any) -> _FakeSyncQuery:
        return _FakeSyncQuery(
            self._store,
            self._col_path,
            filters=[*self._filters, filter],
            order_by=self._order_by,
            limit_val=self._limit,
        )

    def order_by(
        self, field: str, direction: str = firestore.Query.ASCENDING
    ) -> _FakeSyncQuery:
        return _FakeSyncQuery(
            self._store,
            self._col_path,
            filters=self._filters,
            order_by=(field, direction),
            limit_val=self._limit,
        )

    def limit(self, count: int) -> _FakeSyncQuery:
        return _FakeSyncQuery(
            self._store,
            self._col_path,
            filters=self._filters,
            order_by=self._order_by,
            limit_val=count,
        )

    def stream(self) -> Iterator[_FakeSnapshot]:
        for path, data in self._store.query_docs(
            self._col_path, self._filters, self._order_by, self._limit
        ):
            yield _FakeSnapshot(_FakeSyncDocRef(self._store, path), data, True)


class _FakeSyncCollectionRef(_FakeSyncQuery):
    def document(self, doc_id: str) -> _FakeSyncDocRef:
        return _FakeSyncDocRef(self._store, (*self._col_path, doc_id))

    def list_documents(self) -> Iterator[_FakeSyncDocRef]:
        for doc_id in self._store.list_doc_ids(self._col_path):
            yield _FakeSyncDocRef(self._store, (*self._col_path, doc_id))


class _FakeSyncDocRef:
    def __init__(self, store: _InMemoryFirestoreStore, path: tuple[str, ...]) -> None:
        self._store = store
        self._path = path
        self.id = path[-1]

    def collection(self, name: str) -> _FakeSyncCollectionRef:
        return _FakeSyncCollectionRef(self._store, (*self._path, name))

    def get(self) -> _FakeSnapshot:
        data = self._store.get_doc(self._path)
        return _FakeSnapshot(self, data, data is not None)


class _FakeSyncClient:
    def __init__(
        self,
        store: Optional[_InMemoryFirestoreStore] = None,
        user_agent: str = "",
    ) -> None:
        self._store = store if store is not None else _InMemoryFirestoreStore()
        self._client_info = SimpleNamespace(user_agent=user_agent)

    def collection(self, name: str) -> _FakeSyncCollectionRef:
        return _FakeSyncCollectionRef(self._store, tuple(name.split("/")))

    def batch(self) -> _FakeSyncBatch:
        return _FakeSyncBatch(self._store)

    def get_all(self, refs: Iterable[_FakeSyncDocRef]) -> Iterator[_FakeSnapshot]:
        for ref in refs:
            yield ref.get()


class _FakeAsyncBatch:
    def __init__(self, store: _InMemoryFirestoreStore) -> None:
        self._sync = _FakeSyncBatch(store)

    def set(self, ref: _FakeAsyncDocRef, data: dict[str, Any], merge: bool = False):
        self._sync._ops.append(("set", ref._path, data, merge))

    def delete(self, ref: _FakeAsyncDocRef) -> None:
        self._sync._ops.append(("delete", ref._path, None, False))

    async def commit(self) -> None:
        self._sync.commit()


class _FakeAsyncQuery:
    def __init__(
        self,
        store: _InMemoryFirestoreStore,
        col_path: tuple[str, ...],
        filters: Sequence[Any] = (),
        order_by: Optional[tuple[str, str]] = None,
        limit_val: Optional[int] = None,
    ) -> None:
        self._store = store
        self._col_path = col_path
        self._filters = list(filters)
        self._order_by = order_by
        self._limit = limit_val

    def where(self, *, filter: Any) -> _FakeAsyncQuery:
        return _FakeAsyncQuery(
            self._store,
            self._col_path,
            filters=[*self._filters, filter],
            order_by=self._order_by,
            limit_val=self._limit,
        )

    def order_by(
        self, field: str, direction: str = firestore.Query.ASCENDING
    ) -> _FakeAsyncQuery:
        return _FakeAsyncQuery(
            self._store,
            self._col_path,
            filters=self._filters,
            order_by=(field, direction),
            limit_val=self._limit,
        )

    def limit(self, count: int) -> _FakeAsyncQuery:
        return _FakeAsyncQuery(
            self._store,
            self._col_path,
            filters=self._filters,
            order_by=self._order_by,
            limit_val=count,
        )

    async def stream(self) -> AsyncIterator[_FakeSnapshot]:
        for path, data in self._store.query_docs(
            self._col_path, self._filters, self._order_by, self._limit
        ):
            yield _FakeSnapshot(_FakeAsyncDocRef(self._store, path), data, True)


class _FakeAsyncCollectionRef(_FakeAsyncQuery):
    def document(self, doc_id: str) -> _FakeAsyncDocRef:
        return _FakeAsyncDocRef(self._store, (*self._col_path, doc_id))

    async def list_documents(self) -> AsyncIterator[_FakeAsyncDocRef]:
        for doc_id in self._store.list_doc_ids(self._col_path):
            yield _FakeAsyncDocRef(self._store, (*self._col_path, doc_id))


class _FakeAsyncDocRef:
    def __init__(self, store: _InMemoryFirestoreStore, path: tuple[str, ...]) -> None:
        self._store = store
        self._path = path
        self.id = path[-1]

    def collection(self, name: str) -> _FakeAsyncCollectionRef:
        return _FakeAsyncCollectionRef(self._store, (*self._path, name))

    async def get(self) -> _FakeSnapshot:
        data = self._store.get_doc(self._path)
        return _FakeSnapshot(self, data, data is not None)


class _FakeAsyncClient:
    def __init__(
        self,
        store: Optional[_InMemoryFirestoreStore] = None,
        user_agent: str = "",
    ) -> None:
        self._store = store if store is not None else _InMemoryFirestoreStore()
        self._client_info = SimpleNamespace(user_agent=user_agent)

    def collection(self, name: str) -> _FakeAsyncCollectionRef:
        return _FakeAsyncCollectionRef(self._store, tuple(name.split("/")))

    def batch(self) -> _FakeAsyncBatch:
        return _FakeAsyncBatch(self._store)

    async def get_all(
        self, refs: Iterable[_FakeAsyncDocRef]
    ) -> AsyncIterator[_FakeSnapshot]:
        for ref in refs:
            yield await ref.get()


def _make_checkpoint(
    cp_id: str,
    channel_values: Optional[dict[str, Any]] = None,
    channel_versions: Optional[ChannelVersions] = None,
) -> Checkpoint:
    return {
        "v": 1,
        "id": cp_id,
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": channel_values or {},
        "channel_versions": channel_versions or {},
        "versions_seen": {},
        "updated_channels": None,
    }


def _make_metadata(**kwargs: Any) -> CheckpointMetadata:
    base: dict[str, Any] = {"source": "loop", "step": 0, "parents": {}}
    base.update(kwargs)
    return base  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Official LangGraph checkpoint conformance suite (all 8 capabilities)
# ---------------------------------------------------------------------------


@checkpointer_test(name="FirestoreCheckpointSaver (native async)")
async def _async_conformance_lifespan() -> AsyncIterator[FirestoreCheckpointSaver]:
    client = _FakeAsyncClient()
    yield FirestoreCheckpointSaver(async_client=client)  # type: ignore[arg-type]


@checkpointer_test(name="FirestoreCheckpointSaver (sync via thread)")
async def _sync_conformance_lifespan() -> AsyncIterator[FirestoreCheckpointSaver]:
    client = _FakeSyncClient()
    yield FirestoreCheckpointSaver(client=client)  # type: ignore[arg-type]


_EXPECTED_CAPABILITIES = {
    "put",
    "put_writes",
    "get_tuple",
    "list",
    "delete_thread",
    "delete_for_runs",
    "copy_thread",
    "prune",
}


@pytest.mark.asyncio
async def test_conformance_native_async() -> None:
    report = await validate(_async_conformance_lifespan)
    assert report.passed_all_base(), f"Base conformance failed: {report}"
    assert report.passed_all(), f"Conformance failures: {report}"
    passed_caps = {
        cap for cap, res in report.results.items() if res.detected and res.passed
    }
    assert passed_caps >= _EXPECTED_CAPABILITIES


@pytest.mark.asyncio
async def test_conformance_sync_fallback() -> None:
    report = await validate(_sync_conformance_lifespan)
    assert report.passed_all_base(), f"Base conformance failed: {report}"
    assert report.passed_all(), f"Conformance failures: {report}"
    passed_caps = {
        cap for cap, res in report.results.items() if res.detected and res.passed
    }
    assert passed_caps >= _EXPECTED_CAPABILITIES


# ---------------------------------------------------------------------------
# Focused unit tests for edge cases, sync/async parity, and packaging
# ---------------------------------------------------------------------------


def test_encode_doc_id_edge_cases() -> None:
    for raw in [
        "",
        ".",
        "..",
        "__reserved__",
        "a/b/c",
        "child:1",
        "thread with spaces",
    ]:
        encoded = _encode_doc_id(raw)
        assert encoded
        assert "/" not in encoded
        assert encoded not in (".", "..")
        assert not (encoded.startswith("__") and encoded.endswith("__"))
        assert len(encoded.encode("utf-8")) <= 1500

    long_raw = "x" * 1200
    long_encoded = _encode_doc_id(long_raw)
    assert long_encoded.startswith("sha256_")
    assert len(long_encoded) == len("sha256_") + 64
    assert _encode_doc_id(long_raw) == long_encoded
    assert _encode_doc_id(long_raw + "y") != long_encoded


def test_sync_edge_cases_and_blob_lifecycle() -> None:
    store = _InMemoryFirestoreStore()
    saver = FirestoreCheckpointSaver(client=_FakeSyncClient(store))  # type: ignore[arg-type]

    # Special characters in thread_id and checkpoint_ns, plus empty channel blob
    tid = "org/user/../__special__"
    ns = "sub/graph:__ns__"
    cfg1 = saver.put(
        {"configurable": {"thread_id": tid, "checkpoint_ns": ns}},
        _make_checkpoint("cp-001", {"a": "v1"}, {"a": 1, "empty_ch": 1}),
        _make_metadata(step=0, run_id="run-1"),
        {"a": 1, "empty_ch": 1},
    )
    tup1 = saver.get_tuple(cfg1)
    assert tup1 is not None
    assert tup1.checkpoint["channel_values"] == {"a": "v1"}

    # Missing blob snapshot gracefully omitted
    blob_path = (
        DEFAULT_COLLECTION,
        _encode_doc_id(tid),
        "namespaces",
        _encode_doc_id(ns),
        "blobs",
        _encode_blob_id("a", 1),
    )
    store.delete_doc(blob_path)
    tup_missing_blob = saver.get_tuple(cfg1)
    assert tup_missing_blob is not None
    assert tup_missing_blob.checkpoint["channel_values"] == {}

    # Second checkpoint updates 'a' to v2 and keeps a separate run_id
    cfg2 = saver.put(
        {
            "configurable": {
                "thread_id": tid,
                "checkpoint_ns": ns,
                "checkpoint_id": "cp-001",
            }
        },
        _make_checkpoint("cp-002", {"a": "v2"}, {"a": 2}),
        _make_metadata(step=1, run_id="run-2"),
        {"a": 2},
    )

    # list() edge cases: limit=0, config=None, omitted checkpoint_ns, specific checkpoint_id + before
    assert list(saver.list(None, limit=0)) == []
    all_items = list(saver.list(None))
    assert [t.checkpoint["id"] for t in all_items] == ["cp-002", "cp-001"]

    by_thread_only = list(saver.list({"configurable": {"thread_id": tid}}))
    assert len(by_thread_only) == 2

    specific = list(saver.list(cfg1))
    assert [t.checkpoint["id"] for t in specific] == ["cp-001"]

    excluded_by_before = list(saver.list(cfg2, before=cfg2))
    assert excluded_by_before == []

    # put_writes: empty writes noop, regular write is write-once, special write overwrites
    saver.put_writes(cfg2, [], "task-1")
    saver.put_writes(cfg2, [("ch", "first")], "task-1")
    saver.put_writes(cfg2, [("ch", "second_ignored")], "task-1")
    saver.put_writes(cfg2, [(ERROR, "err1")], "task-1")
    saver.put_writes(cfg2, [(ERROR, "err2")], "task-1")
    tup2 = saver.get_tuple(cfg2)
    assert tup2 is not None and tup2.pending_writes is not None
    by_ch = {ch: val for _, ch, val in tup2.pending_writes}
    assert by_ch["ch"] == "first"
    assert by_ch[ERROR] == "err2"

    # copy_thread: same thread is noop; copy when namespace metadata doc is absent
    saver.copy_thread(tid, tid)
    ns_doc_path = (
        DEFAULT_COLLECTION,
        _encode_doc_id(tid),
        "namespaces",
        _encode_doc_id(ns),
    )
    store.delete_doc(ns_doc_path)
    saver.copy_thread(tid, "copied-thread")
    copied = list(
        saver.list(
            {"configurable": {"thread_id": "copied-thread", "checkpoint_ns": ns}}
        )
    )
    assert [t.checkpoint["id"] for t in copied] == ["cp-002", "cp-001"]

    # prune: invalid strategy, single-checkpoint noop, keep_latest cleans stale blobs
    with pytest.raises(ValueError, match="Unsupported prune strategy"):
        saver.prune([tid], strategy="invalid")

    saver.put(
        {"configurable": {"thread_id": "single-cp-thread", "checkpoint_ns": ""}},
        _make_checkpoint("cp-only"),
        _make_metadata(),
        {},
    )
    saver.prune(["single-cp-thread"], strategy="keep_latest")
    assert (
        saver.get_tuple({"configurable": {"thread_id": "single-cp-thread"}}) is not None
    )

    saver.prune(["copied-thread"], strategy="keep_latest")
    copied_blobs_col = (
        DEFAULT_COLLECTION,
        _encode_doc_id("copied-thread"),
        "namespaces",
        _encode_doc_id(ns),
        "blobs",
    )
    assert store.list_doc_ids(copied_blobs_col) == [_encode_blob_id("a", 2)]

    # delete_for_runs with > IN_FILTER_CHUNK_SIZE (30) run IDs
    many_run_ids = [f"fake-run-{i}" for i in range(IN_FILTER_CHUNK_SIZE + 5)] + [
        "run-1"
    ]
    saver.delete_for_runs(many_run_ids)
    remaining = list(
        saver.list({"configurable": {"thread_id": tid, "checkpoint_ns": ns}})
    )
    assert [t.checkpoint["id"] for t in remaining] == ["cp-002"]


@pytest.mark.asyncio
async def test_async_edge_cases_and_chunking() -> None:
    store = _InMemoryFirestoreStore()
    saver = FirestoreCheckpointSaver(async_client=_FakeAsyncClient(store))  # type: ignore[arg-type]

    # Empty channel blob + >500 batching on put & delete_thread
    large_versions: ChannelVersions = {
        f"ch_{i}": 1 for i in range(WRITE_BATCH_SIZE + 10)
    }
    large_values = {f"ch_{i}": i for i in range(WRITE_BATCH_SIZE + 9)}
    # ch_{WRITE_BATCH_SIZE + 9} intentionally absent from channel_values -> "empty" blob
    cfg = await saver.aput(
        {"configurable": {"thread_id": "t-large", "checkpoint_ns": ""}},
        _make_checkpoint("cp-1", large_values, large_versions),
        _make_metadata(run_id="run-large"),
        large_versions,
    )
    tup = await saver.aget_tuple(cfg)
    assert tup is not None
    assert len(tup.checkpoint["channel_values"]) == WRITE_BATCH_SIZE + 9

    # alist edge cases: limit=0, config=None, thread without ns, specific id + before, filter + limit
    assert [t async for t in saver.alist(None, limit=0)] == []
    all_items = [t async for t in saver.alist(None)]
    assert len(all_items) == 1
    assert (
        len([t async for t in saver.alist({"configurable": {"thread_id": "t-large"}})])
        == 1
    )
    assert [t async for t in saver.alist(cfg)] != []
    assert [t async for t in saver.alist(cfg, before=cfg)] == []

    # aput_writes: empty writes, write-once vs special channel overwrite
    await saver.aput_writes(cfg, [], "t1")
    await saver.aput_writes(cfg, [("c", "v1")], "t1")
    await saver.aput_writes(cfg, [("c", "v2_ignored")], "t1")
    await saver.aput_writes(cfg, [(ERROR, "e1")], "t1")
    await saver.aput_writes(cfg, [(ERROR, "e2")], "t1")
    tup_w = await saver.aget_tuple(cfg)
    assert tup_w is not None and tup_w.pending_writes is not None
    assert {c: v for _, c, v in tup_w.pending_writes} == {"c": "v1", ERROR: "e2"}

    # acopy_thread: same-thread noop + missing namespace doc snapshot
    await saver.acopy_thread("t-large", "t-large")
    store.delete_doc(
        (
            DEFAULT_COLLECTION,
            _encode_doc_id("t-large"),
            "namespaces",
            _encode_doc_id(""),
        )
    )
    await saver.acopy_thread("t-large", "t-copy")
    assert await saver.aget_tuple({"configurable": {"thread_id": "t-copy"}}) is not None

    # aprune: invalid strategy + single-checkpoint noop + stale writes cleanup
    with pytest.raises(ValueError, match="Unsupported prune strategy"):
        await saver.aprune(["t-large"], strategy="bad")
    await saver.aprune(["t-large"], strategy="keep_latest")

    cfg_p1 = await saver.aput(
        {"configurable": {"thread_id": "t-prune-w", "checkpoint_ns": ""}},
        _make_checkpoint("cp-1", {"k": "old"}, {"k": 1}),
        _make_metadata(step=0),
        {"k": 1},
    )
    await saver.aput_writes(cfg_p1, [("ch", "stale_write")], "task-stale")
    await saver.aput(
        {
            "configurable": {
                "thread_id": "t-prune-w",
                "checkpoint_ns": "",
                "checkpoint_id": "cp-1",
            }
        },
        _make_checkpoint("cp-2", {"k": "new"}, {"k": 2}),
        _make_metadata(step=1),
        {"k": 2},
    )
    await saver.aprune(["t-prune-w"], strategy="keep_latest")
    assert await saver.aget_tuple(cfg_p1) is None
    assert (
        await saver.aget_tuple({"configurable": {"thread_id": "t-prune-w"}}) is not None
    )
    await saver.adelete_thread("t-prune-w")

    # adelete_for_runs with >30 run IDs
    await saver.adelete_for_runs(
        [f"missing-{i}" for i in range(IN_FILTER_CHUNK_SIZE + 2)] + ["run-large"]
    )
    assert await saver.aget_tuple({"configurable": {"thread_id": "t-large"}}) is None
    assert await saver.aget_tuple({"configurable": {"thread_id": "t-copy"}}) is None

    # Cleanup / large delete_thread batching (>500 docs)
    await saver.aput(
        {"configurable": {"thread_id": "t-del", "checkpoint_ns": ""}},
        _make_checkpoint("cp-1", large_values, large_versions),
        _make_metadata(),
        large_versions,
    )
    await saver.adelete_thread("t-del")
    assert await saver.aget_tuple({"configurable": {"thread_id": "t-del"}}) is None


@pytest.mark.asyncio
async def test_sync_and_async_shared_backend_interop() -> None:
    store = _InMemoryFirestoreStore()
    saver = FirestoreCheckpointSaver(
        collection="CustomCheckpoints",
        client=_FakeSyncClient(store),  # type: ignore[arg-type]
        async_client=_FakeAsyncClient(store),  # type: ignore[arg-type]
    )
    tid = str(uuid4())
    cfg = saver.put(
        {"configurable": {"thread_id": tid, "checkpoint_ns": ""}},
        _make_checkpoint("cp-1", {"msg": "hello"}, {"msg": 1}),
        _make_metadata(step=1),
        {"msg": 1},
    )
    tup = await saver.aget_tuple(cfg)
    assert tup is not None
    assert tup.checkpoint["channel_values"] == {"msg": "hello"}
    assert saver.client._client_info.user_agent == USER_AGENT
    assert saver.async_client._client_info.user_agent == USER_AGENT


def test_get_next_version() -> None:
    saver = FirestoreCheckpointSaver(client=_FakeSyncClient())  # type: ignore[arg-type]
    v1 = saver.get_next_version(None, None)
    assert v1.startswith(f"{1:032}.")
    v2 = saver.get_next_version(v1, None)
    assert v2.startswith(f"{2:032}.")
    v_int = saver.get_next_version(5, None)  # type: ignore[arg-type]
    assert v_int.startswith(f"{6:032}.")


def test_user_agent_helpers_and_lazy_client_properties() -> None:
    c1 = _FakeSyncClient(user_agent="")
    client_with_user_agent("ua-a", c1)  # type: ignore[arg-type]
    assert c1._client_info.user_agent == "ua-a"
    client_with_user_agent("ua-b", c1)  # type: ignore[arg-type]
    assert c1._client_info.user_agent == "ua-b ua-a"
    client_with_user_agent("ua-b", c1)  # type: ignore[arg-type]
    assert c1._client_info.user_agent == "ua-b ua-a"

    ac1 = _FakeAsyncClient(user_agent="")
    async_client_with_user_agent("ua-a", ac1)  # type: ignore[arg-type]
    assert ac1._client_info.user_agent == "ua-a"
    async_client_with_user_agent("ua-b", ac1)  # type: ignore[arg-type]
    assert ac1._client_info.user_agent == "ua-b ua-a"
    async_client_with_user_agent("ua-b", ac1)  # type: ignore[arg-type]
    assert ac1._client_info.user_agent == "ua-b ua-a"

    with (
        patch(
            "langchain_google_firestore.common.firestore.Client",
            return_value=_FakeSyncClient(),
        ) as mock_sync,
        patch(
            "langchain_google_firestore.common.firestore.AsyncClient",
            return_value=_FakeAsyncClient(),
        ) as mock_async,
    ):
        saver = FirestoreCheckpointSaver()
        assert saver._client is None
        assert saver._async_client is None
        _ = saver.client
        _ = saver.async_client
        mock_sync.assert_called_once()
        mock_async.assert_called_once()
        assert saver.client._client_info.user_agent == USER_AGENT
        assert saver.async_client._client_info.user_agent == USER_AGENT


def test_package_lazy_import_and_missing_extra() -> None:
    assert (
        getattr(langchain_google_firestore, "FirestoreCheckpointSaver")
        is FirestoreCheckpointSaver
    )
    with pytest.raises(AttributeError):
        getattr(langchain_google_firestore, "NonExistentSymbol")

    saved_mod = sys.modules.pop("langchain_google_firestore.langgraph_checkpoint", None)
    try:
        with patch.dict(
            sys.modules, {"langchain_google_firestore.langgraph_checkpoint": None}
        ):
            with pytest.raises(
                ImportError, match="langchain-google-firestore\\[langgraph\\]"
            ):
                langchain_google_firestore.__getattr__("FirestoreCheckpointSaver")
    finally:
        if saved_mod is not None:
            sys.modules["langchain_google_firestore.langgraph_checkpoint"] = saved_mod
