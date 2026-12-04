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

"""Unit tests for FirestoreCheckpointSaver against the in-memory fake.

Each behaviour test runs twice, once through the synchronous methods and once
through the asynchronous ones.
"""

from __future__ import annotations

import asyncio
import copy
import sys
import uuid
from collections.abc import AsyncIterator
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import pytest
from fake_firestore import (
    MAX_DOCUMENT_BYTES,
    MAX_IN_VALUES,
    MAX_REQUEST_BYTES,
    FakeAsyncClient,
    FakeClient,
    FakeFirestore,
    document_size,
)
from google.api_core.exceptions import InvalidArgument, NotFound, ResourceExhausted
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, CheckpointTuple
from langgraph.checkpoint.conformance import (  # type: ignore[import-untyped]
    checkpointer_test,
    validate,
)
from langgraph.checkpoint.serde.types import ERROR, _DeltaSnapshot

import langchain_google_firestore
from langchain_google_firestore import FirestoreCheckpointSaver
from langchain_google_firestore.common import (
    async_client_with_user_agent,
    client_with_user_agent,
)
from langchain_google_firestore.langgraph_checkpoint import (
    CHECKPOINTS_COLLECTION,
    CHUNKS_COLLECTION,
    DEFAULT_COLLECTION,
    LIST_PAGE_SIZE,
    NAMESPACES_COLLECTION,
    USER_AGENT,
    WRITE_BATCH_SIZE,
    WRITES_COLLECTION,
    _encode_doc_id,
    _encode_write_id,
)

Path = Tuple[str, ...]


def _checkpoint(cp_id: str, values: Optional[Dict[str, Any]] = None) -> Checkpoint:
    values = values or {}
    return {
        "v": 1,
        "id": cp_id,
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": values,
        "channel_versions": {name: 1 for name in values},
        "versions_seen": {},
        "updated_channels": None,
    }


def _metadata(**extra: Any) -> CheckpointMetadata:
    metadata: Dict[str, Any] = {"source": "loop", "step": 0, "parents": {}}
    metadata.update(extra)
    return metadata  # type: ignore[return-value]


def _config(
    thread_id: str = "t1", ns: str = "", checkpoint_id: Optional[str] = None
) -> RunnableConfig:
    configurable: Dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ns}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _cp_path(thread_id: str, ns: str, checkpoint_id: str) -> Path:
    return (
        DEFAULT_COLLECTION,
        _encode_doc_id(thread_id),
        NAMESPACES_COLLECTION,
        _encode_doc_id(ns),
        CHECKPOINTS_COLLECTION,
        _encode_doc_id(checkpoint_id),
    )


def _ids(tuples: Sequence[CheckpointTuple]) -> List[str]:
    return [item.checkpoint["id"] for item in tuples]


class _Api:
    """Drives one saver through its sync methods or its async methods."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.store = FakeFirestore()
        if mode == "sync":
            self.saver = FirestoreCheckpointSaver(
                client=FakeClient(self.store)  # type: ignore[arg-type]
            )
        else:
            self.saver = FirestoreCheckpointSaver(
                async_client=FakeAsyncClient(self.store)  # type: ignore[arg-type]
            )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: Optional[CheckpointMetadata] = None,
    ) -> RunnableConfig:
        metadata = metadata if metadata is not None else _metadata()
        versions = checkpoint["channel_versions"]
        if self.mode == "sync":
            return self.saver.put(config, checkpoint, metadata, versions)
        return asyncio.run(self.saver.aput(config, checkpoint, metadata, versions))

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        if self.mode == "sync":
            self.saver.put_writes(config, writes, task_id, task_path)
        else:
            asyncio.run(self.saver.aput_writes(config, writes, task_id, task_path))

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        if self.mode == "sync":
            return self.saver.get_tuple(config)
        return asyncio.run(self.saver.aget_tuple(config))

    def must_get(self, config: RunnableConfig) -> CheckpointTuple:
        found = self.get_tuple(config)
        assert found is not None
        return found

    def list(
        self, config: Optional[RunnableConfig], **kwargs: Any
    ) -> List[CheckpointTuple]:
        if self.mode == "sync":
            return list(self.saver.list(config, **kwargs))

        async def collect() -> List[CheckpointTuple]:
            return [item async for item in self.saver.alist(config, **kwargs)]

        return asyncio.run(collect())

    def delete_thread(self, thread_id: Any) -> None:
        if self.mode == "sync":
            self.saver.delete_thread(thread_id)
        else:
            asyncio.run(self.saver.adelete_thread(thread_id))

    def copy_thread(self, source: Any, target: Any) -> None:
        if self.mode == "sync":
            self.saver.copy_thread(source, target)
        else:
            asyncio.run(self.saver.acopy_thread(source, target))

    def prune(self, thread_ids: Any, strategy: str = "keep_latest") -> None:
        if self.mode == "sync":
            self.saver.prune(thread_ids, strategy=strategy)
        else:
            asyncio.run(self.saver.aprune(thread_ids, strategy=strategy))

    def delete_for_runs(self, run_ids: Any) -> None:
        if self.mode == "sync":
            self.saver.delete_for_runs(run_ids)
        else:
            asyncio.run(self.saver.adelete_for_runs(run_ids))


@pytest.fixture(params=["sync", "async"])
def api(request: pytest.FixtureRequest) -> _Api:
    return _Api(request.param)


def _put_chain(api: _Api, thread_id: str, count: int) -> List[RunnableConfig]:
    """Store `count` checkpoints, each the parent of the next."""
    stored: List[RunnableConfig] = []
    parent: Optional[str] = None
    for i in range(count):
        config = api.put(
            _config(thread_id, "", parent),
            _checkpoint(f"cp-{i:04d}", {"n": i}),
            _metadata(step=i, source="input" if i % 2 == 0 else "loop"),
        )
        stored.append(config)
        parent = config["configurable"]["checkpoint_id"]
    return stored


def _put_run(
    api: _Api,
    thread_id: str,
    run_id: str,
    checkpoint_ids: Sequence[str],
    ns: str = "",
    parent: Optional[str] = None,
    **metadata: Any,
) -> List[RunnableConfig]:
    """Store the checkpoints of one run, each the parent of the next."""
    stored: List[RunnableConfig] = []
    for checkpoint_id in checkpoint_ids:
        config = api.put(
            _config(thread_id, ns, parent),
            _checkpoint(checkpoint_id, {"n": checkpoint_id}),
            _metadata(run_id=run_id, **metadata),
        )
        stored.append(config)
        parent = checkpoint_id
    return stored


def _stored_checkpoints(store: FakeFirestore) -> set:
    """Paths of the checkpoints that still have a document of any kind."""
    return {path[:6] for path in store.docs}


def _parent_id(item: CheckpointTuple) -> Optional[str]:
    if item.parent_config is None:
        return None
    return item.parent_config["configurable"]["checkpoint_id"]


# ---------------------------------------------------------------------------
# LangGraph's own checkpointer conformance suite
# ---------------------------------------------------------------------------

_IMPLEMENTED = {
    "put",
    "put_writes",
    "get_tuple",
    "list",
    "delete_thread",
    "delete_for_runs",
    "copy_thread",
    "prune",
}


@checkpointer_test(name="FirestoreCheckpointSaver (async client)")
async def _async_client_saver() -> AsyncIterator[FirestoreCheckpointSaver]:
    yield FirestoreCheckpointSaver(
        async_client=FakeAsyncClient()  # type: ignore[arg-type]
    )


@checkpointer_test(name="FirestoreCheckpointSaver (sync client in a thread)")
async def _sync_client_saver() -> AsyncIterator[FirestoreCheckpointSaver]:
    yield FirestoreCheckpointSaver(client=FakeClient())  # type: ignore[arg-type]


async def _assert_conformance(factory: Any) -> None:
    report = await validate(factory)
    assert report.passed_all_base(), report.results
    assert report.passed_all(), report.results
    passed = {
        name
        for name, result in report.results.items()
        if result.detected and result.passed
    }
    assert passed == _IMPLEMENTED


@pytest.mark.asyncio
async def test_conformance_async_client() -> None:
    await _assert_conformance(_async_client_saver)


@pytest.mark.asyncio
async def test_conformance_sync_client_in_thread() -> None:
    await _assert_conformance(_sync_client_saver)


# ---------------------------------------------------------------------------
# Storage layout and round trips
# ---------------------------------------------------------------------------


def test_one_document_per_checkpoint_and_per_write(api: _Api) -> None:
    stored = api.put(_config(), _checkpoint("cp-1", {"msg": "hello"}))
    cp_path = _cp_path("t1", "", "cp-1")

    # No thread or namespace documents: the checkpoint is the only document.
    assert set(api.store.docs) == {cp_path}
    assert api.store.rpcs == 1
    assert dict(api.store.writes) == {CHECKPOINTS_COLLECTION: 1}
    document = api.store.docs[cp_path]
    assert document["thread_id"] == "t1"
    assert document["checkpoint_ns"] == ""
    assert document["checkpoint_id"] == "cp-1"
    assert document["parent_checkpoint_id"] is None
    assert document["chunk_count"] == 0
    assert document["checkpoint_size"] == len(document["checkpoint_data"])

    api.store.reset_counters()
    api.put_writes(stored, [("msg", "pending")], "task-1")
    write_path = (*cp_path, WRITES_COLLECTION, _encode_write_id("task-1", 0))
    assert set(api.store.docs) == {cp_path, write_path}
    assert api.store.rpcs == 1  # a single commit, with no read before it

    api.store.reset_counters()
    loaded = api.must_get(_config())
    assert loaded.config == stored
    assert loaded.checkpoint["channel_values"] == {"msg": "hello"}
    assert loaded.pending_writes == [("task-1", "msg", "pending")]
    assert loaded.parent_config is None
    assert api.store.rpcs == 2
    assert dict(api.store.reads) == {CHECKPOINTS_COLLECTION: 1, WRITES_COLLECTION: 1}

    child = api.put(stored, _checkpoint("cp-2", {"msg": "again"}))
    assert api.must_get(child).parent_config == stored
    assert api.get_tuple(_config("t1", "", "cp-missing")) is None
    assert api.get_tuple(_config("other-thread")) is None


def test_large_values_are_split_across_documents(api: _Api) -> None:
    big = b"x" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1", {"blob": big, "small": 1}))
    document = api.store.docs[_cp_path("t1", "", "cp-1")]
    assert document["chunk_count"] == 3
    assert "checkpoint_data" not in document
    assert api.store.commits == 1

    api.put_writes(stored, [("blob", big), ("small", 2)], "task-1")
    assert all(
        document_size(path, data) <= MAX_DOCUMENT_BYTES
        for path, data in api.store.docs.items()
    )
    for loaded in (
        api.must_get(stored),
        api.must_get(_config()),
        api.list(_config())[0],
    ):
        assert loaded.checkpoint["channel_values"] == {"blob": big, "small": 1}
        assert loaded.pending_writes == [
            ("task-1", "blob", big),
            ("task-1", "small", 2),
        ]


def test_checkpoint_larger_than_one_request(api: _Api) -> None:
    big = b"x" * (MAX_REQUEST_BYTES + MAX_DOCUMENT_BYTES)
    stored = api.put(_config(), _checkpoint("cp-1", {"blob": big}))
    cp_path = _cp_path("t1", "", "cp-1")

    # Several commits, and the checkpoint document is the last thing written.
    assert api.store.commits >= 2
    assert api.store.commit_log[-1][-1] == cp_path
    assert all(cp_path not in commit for commit in api.store.commit_log[:-1])
    assert api.must_get(stored).checkpoint["channel_values"]["blob"] == big


def test_interrupted_put_leaves_no_visible_checkpoint(api: _Api) -> None:
    big = b"x" * (MAX_REQUEST_BYTES + MAX_DOCUMENT_BYTES)
    api.store.fail_commit_at = 2
    with pytest.raises(RuntimeError, match="injected commit failure"):
        api.put(_config(), _checkpoint("cp-1", {"blob": big}))

    assert api.store.docs, "the first batch of chunks was stored"
    assert api.get_tuple(_config()) is None
    assert api.list(_config()) == []

    # Deleting the thread also removes chunks that never got a checkpoint.
    api.delete_thread("t1")
    assert not api.store.docs


def test_missing_chunk_is_an_error(api: _Api) -> None:
    big = b"x" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1", {"blob": big}))
    api.put_writes(stored, [("blob", big)], "task-1")
    chunks: Path = (*_cp_path("t1", "", "cp-1"), CHUNKS_COLLECTION)

    del api.store.docs[(*chunks, f"{_encode_write_id('task-1', 0)}_000001")]
    with pytest.raises(RuntimeError, match="Pending write .* is incomplete"):
        api.get_tuple(stored)

    del api.store.docs[(*chunks, "cp_000001")]
    with pytest.raises(RuntimeError, match="Checkpoint 'cp-1' is incomplete"):
        api.get_tuple(stored)


def test_metadata_that_cannot_fit_is_rejected(api: _Api) -> None:
    with pytest.raises(ValueError, match="metadata"):
        api.put(_config(), _checkpoint("cp-1"), _metadata(note="x" * 1_000_000))
    assert not api.store.docs


def test_thread_id_is_stored_as_a_string(api: _Api) -> None:
    thread_id = uuid.uuid4()
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
    }
    stored = api.put(config, _checkpoint("cp-1", {"n": 1}))
    api.put_writes(stored, [("n", 2)], "task-1")
    assert stored["configurable"]["thread_id"] == str(thread_id)
    assert api.must_get(config).pending_writes == [("task-1", "n", 2)]
    assert _ids(api.list(config)) == ["cp-1"]

    api.copy_thread(thread_id, "copy")
    api.delete_thread(thread_id)
    assert api.get_tuple(config) is None
    assert api.get_tuple(_config("copy")) is not None


# ---------------------------------------------------------------------------
# Pending writes
# ---------------------------------------------------------------------------


def test_put_writes_keeps_the_first_value(api: _Api) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.store.reset_counters()
    api.put_writes(stored, [], "task-1")
    assert api.store.rpcs == 0

    api.put_writes(stored, [("a", 1), ("b", 2)], "task-1")
    api.store.reset_counters()
    api.put_writes(stored, [("a", 9), ("b", 8), ("c", 7)], "task-1")
    # Rejected create, lookup of what is stored, then a commit of the new write.
    assert api.store.rpcs == 3

    api.put_writes(stored, [(ERROR, "first")], "task-1")
    api.put_writes(stored, [(ERROR, "second")], "task-1")
    writes = {
        channel: value
        for _, channel, value in api.must_get(stored).pending_writes or []
    }
    assert writes == {"a": 1, "b": 2, "c": 7, ERROR: "second"}


@pytest.mark.parametrize("shape", ["status_mismatch", "resource_exhausted"])
def test_put_writes_keeps_the_first_value_however_the_rejection_surfaces(
    api: _Api, shape: str
) -> None:
    big = b"a" * (3 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.put_writes(stored, [("a", 1), ("blob", big)], "task-1")

    # A real database does not always report a rejected create as
    # AlreadyExists.
    api.store.precondition_error_shape = shape
    api.put_writes(stored, [("a", 9), ("blob", b"other"), ("c", 7)], "task-1")
    api.put_writes(stored, [("a", 9), ("blob", b"other"), ("c", 8)], "task-1")

    assert api.must_get(stored).pending_writes == [
        ("task-1", "a", 1),
        ("task-1", "blob", big),
        ("task-1", "c", 7),
    ]


def test_put_writes_retry_with_large_values(api: _Api) -> None:
    first = b"a" * (3 * MAX_DOCUMENT_BYTES // 2)
    second = b"b" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1"))

    api.put_writes(stored, [("blob", first)], "task-1")
    api.put_writes(stored, [("blob", second)], "task-1")
    assert api.must_get(stored).pending_writes == [("task-1", "blob", first)]

    # Chunks left behind by a write that never completed do not block a retry.
    write_path = (
        *_cp_path("t1", "", "cp-1"),
        WRITES_COLLECTION,
        _encode_write_id("task-1", 0),
    )
    del api.store.docs[write_path]
    api.put_writes(stored, [("blob", second)], "task-1")
    assert api.must_get(stored).pending_writes == [("task-1", "blob", second)]


def test_pending_writes_are_ordered_by_task_path(api: _Api) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.put_writes(stored, [("ch", "b")], "task-0", "~pull, 02")
    api.put_writes(stored, [("ch", "a1"), ("ch", "a2")], "task-9", "~pull, 01")
    api.put_writes(stored, [("ch", "input")], "task-5")
    values = [value for _, _, value in api.must_get(stored).pending_writes or []]
    assert values == ["input", "a1", "a2", "b"]


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def test_list_pages_limits_and_filters(api: _Api) -> None:
    _put_chain(api, "t1", 45)
    ids = [f"cp-{i:04d}" for i in range(45)]

    api.store.reset_counters()
    assert _ids(api.list(_config())) == ids[::-1]
    # Three pages of checkpoints, plus one read of pending writes for each.
    assert api.store.rpcs == 3 + 45

    api.store.reset_counters()
    assert _ids(api.list(_config(), limit=3)) == ["cp-0044", "cp-0043", "cp-0042"]
    assert api.store.rpcs == 1 + 3

    before = _config("t1", "", "cp-0040")
    assert _ids(api.list(_config(), before=before, limit=2)) == ["cp-0039", "cp-0038"]
    assert _ids(api.list(_config(), before=before)) == ids[:40][::-1]
    assert api.list(_config(), limit=0) == []

    api.store.reset_counters()
    loops = api.list(_config(), filter={"source": "loop"})
    assert _ids(loops) == [cp_id for cp_id in ids[::-1] if int(cp_id[3:]) % 2 == 1]
    assert all(item.metadata["source"] == "loop" for item in loops)
    # The scan reads metadata only; full checkpoints are fetched for matches.
    assert api.store.projected_reads[CHECKPOINTS_COLLECTION] == 45
    assert api.store.reads[CHECKPOINTS_COLLECTION] == len(loops) == 22

    api.store.reset_counters()
    newest = api.list(_config(), filter={"source": "input", "step": 44}, limit=1)
    assert _ids(newest) == ["cp-0044"]
    assert api.store.reads[CHECKPOINTS_COLLECTION] == 1
    assert api.list(_config(), filter={"source": "nope"}) == []


def test_list_with_an_exact_checkpoint_id(api: _Api) -> None:
    _put_chain(api, "t1", 12)
    exact = _config("t1", "", "cp-0010")
    assert _ids(api.list(exact)) == ["cp-0010"]
    assert api.list(exact, before=exact) == []
    assert api.list(exact, filter={"source": "loop"}) == []
    assert _ids(api.list(exact, filter={"source": "input"})) == ["cp-0010"]
    assert api.list(_config("t1", "", "cp-9999")) == []


def test_list_across_namespaces_and_threads(api: _Api) -> None:
    api.put(_config("t1", ""), _checkpoint("cp-a"))
    api.put(_config("t1", "child:1"), _checkpoint("cp-b"))
    api.put(_config("t2", ""), _checkpoint("cp-c"))

    assert _ids(api.list(_config("t1", ""))) == ["cp-a"]
    assert _ids(api.list(_config("t1", "child:1"))) == ["cp-b"]
    assert sorted(_ids(api.list({"configurable": {"thread_id": "t1"}}))) == [
        "cp-a",
        "cp-b",
    ]
    assert sorted(_ids(api.list(None))) == ["cp-a", "cp-b", "cp-c"]
    assert len(api.list(None, limit=2)) == 2


def test_list_skips_a_checkpoint_deleted_during_the_scan(api: _Api) -> None:
    api.put(_config(), _checkpoint("cp-1"), _metadata(source="loop"))
    cp_path = _cp_path("t1", "", "cp-1")

    def delete_checkpoint() -> None:
        del api.store.docs[cp_path]

    api.store.after_query_hook = delete_checkpoint
    assert api.list(_config(), filter={"source": "loop"}) == []


# ---------------------------------------------------------------------------
# Thread operations
# ---------------------------------------------------------------------------


def test_delete_thread_removes_everything(api: _Api) -> None:
    # More chunk data per checkpoint, and more inline checkpoint data per
    # namespace, than fits in one list response.
    big = b"x" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = _config()
    for ns in ("", "child:1"):
        stored = api.put(_config("t1", ns), _checkpoint("cp-1", {"blob": big}))
        api.put_writes(stored, [("blob", big), ("n", 1)], "task-1")
    for i in range(6):
        api.put(
            _config("t1", ""), _checkpoint(f"cp-inline-{i}", {"blob": b"y" * 800_000})
        )
    many = [(f"ch{i}", i) for i in range(WRITE_BATCH_SIZE + 100)]
    api.put_writes(stored, many, "task-2")
    kept = api.put(_config("t2"), _checkpoint("cp-1", {"n": 1}))

    api.store.reset_counters()
    api.delete_thread("t1")
    assert api.store.commits >= 2
    assert set(api.store.docs) == {_cp_path("t2", "", "cp-1")}
    assert api.get_tuple(_config("t1")) is None
    assert api.get_tuple(kept) is not None

    api.store.reset_counters()
    api.delete_thread("missing")
    assert api.store.commits == 0


def test_copy_thread_copies_every_namespace(api: _Api) -> None:
    big = b"x" * (3 * MAX_DOCUMENT_BYTES // 2)
    chain = _put_chain(api, "src", LIST_PAGE_SIZE + 5)
    api.put_writes(chain[-1], [("n", 99)], "task-2")
    child = api.put(_config("src", "child:1"), _checkpoint("cp-big", {"blob": big}))
    api.put_writes(child, [("blob", big), ("n", 1)], "task-1")
    source_docs = dict(api.store.docs)

    api.copy_thread("src", "dst")
    for ns in ("", "child:1"):
        source = api.list(_config("src", ns))
        target = api.list(_config("dst", ns))
        assert source
        assert [(i.checkpoint, i.metadata, i.pending_writes) for i in source] == [
            (i.checkpoint, i.metadata, i.pending_writes) for i in target
        ]
        for item in target:
            assert item.config["configurable"]["thread_id"] == "dst"
            if item.parent_config is not None:
                assert item.parent_config["configurable"]["thread_id"] == "dst"
    source_prefix = (DEFAULT_COLLECTION, _encode_doc_id("src"))
    assert {
        path: data for path, data in api.store.docs.items() if path[:2] == source_prefix
    } == source_docs

    api.store.reset_counters()
    api.copy_thread("src", "src")
    api.copy_thread("missing", "other")
    assert api.store.commits == 0


# ---------------------------------------------------------------------------
# prune
# ---------------------------------------------------------------------------


def test_prune_keeps_only_the_latest_checkpoint_of_each_namespace(api: _Api) -> None:
    big = b"x" * (3 * MAX_DOCUMENT_BYTES // 2)
    chain = _put_chain(api, "t1", LIST_PAGE_SIZE + 5)
    api.put_writes(chain[0], [("blob", big), ("n", 1)], "task-old")
    api.put_writes(chain[-1], [("blob", big), ("n", 2)], "task-new")
    # A subgraph with its own memory: no task ID in its namespace.
    parent: Optional[str] = None
    for i in range(3):
        api.put(
            _config("t1", "memory", parent),
            _checkpoint(f"m-{i}", {"blob": big + bytes([i])}),
        )
        parent = f"m-{i}"
    _put_chain(api, "t2", 3)
    other_thread = {
        path: data
        for path, data in api.store.docs.items()
        if path[1] == _encode_doc_id("t2")
    }

    api.prune(["t1"])

    latest = f"cp-{LIST_PAGE_SIZE + 4:04d}"
    assert _stored_checkpoints(api.store) == {
        _cp_path("t1", "", latest),
        _cp_path("t1", "memory", "m-2"),
        *(_cp_path("t2", "", f"cp-{i:04d}") for i in range(3)),
    }
    head = api.must_get(_config("t1"))
    assert head.checkpoint["id"] == latest
    assert head.checkpoint["channel_values"] == {"n": LIST_PAGE_SIZE + 4}
    assert head.parent_config is None
    assert head.pending_writes == [("task-new", "blob", big), ("task-new", "n", 2)]
    memory = api.must_get(_config("t1", "memory"))
    assert memory.checkpoint["channel_values"] == {"blob": big + b"\x02"}
    assert memory.parent_config is None
    assert _ids(api.list(_config("t1"))) == [latest]
    assert {
        path: data
        for path, data in api.store.docs.items()
        if path[1] == _encode_doc_id("t2")
    } == other_thread

    api.store.reset_counters()
    api.prune(["t1"])
    assert api.store.commits == 0


def test_prune_deletes_the_namespaces_of_finished_subgraph_calls(api: _Api) -> None:
    _put_chain(api, "t1", 3)

    def call(ns: str, root_checkpoint_id: str) -> RunnableConfig:
        """Store two checkpoints of a subgraph call started from a root one."""
        stored = _config()
        parent: Optional[str] = None
        for i in range(2):
            stored = api.put(
                _config("t1", ns, parent),
                _checkpoint(f"{ns}-{i}", {"n": i}),
                _metadata(parents={"": root_checkpoint_id}),
            )
            parent = f"{ns}-{i}"
        return stored

    finished = call("worker:task-a", "cp-0000")
    api.put_writes(finished, [("n", 1)], "task-1")
    # Writes that reached Firestore before their checkpoint did.
    api.put_writes(_config("t1", "worker:task-a", "unsaved"), [("n", 1)], "task-1")
    call("worker:task-a|inner:task-d", "cp-0001")
    running = call("worker:task-b", "cp-0002")
    api.put_writes(running, [("n", 2)], "task-2")
    call("worker:task-c", "cp-unsaved")

    api.prune(["t1"])

    # The calls made from cp-0000 and cp-0001 go with those checkpoints. The
    # call made from the latest root checkpoint may still be running, and the
    # one whose root checkpoint is not stored may not have saved it yet: both
    # keep their latest checkpoint.
    assert _stored_checkpoints(api.store) == {
        _cp_path("t1", "", "cp-0002"),
        _cp_path("t1", "worker:task-b", "worker:task-b-1"),
        _cp_path("t1", "worker:task-c", "worker:task-c-1"),
    }
    kept = api.must_get(_config("t1", "worker:task-b"))
    assert kept.pending_writes == [("task-2", "n", 2)]
    assert kept.parent_config is None


def test_prune_spares_a_checkpoint_stored_while_it_runs(api: _Api) -> None:
    _put_chain(api, "t1", 3)
    running = FirestoreCheckpointSaver(
        client=FakeClient(api.store)  # type: ignore[arg-type]
    )

    def append() -> None:
        running.put(
            _config("t1", "", "cp-0002"), _checkpoint("cp-0003", {"n": 3}), {}, {}
        )

    # Runs right after prune has read which checkpoint is the latest.
    api.store.after_query_hook = append
    api.prune(["t1"])

    listed = api.list(_config("t1"))
    assert _ids(listed) == ["cp-0003", "cp-0002"]
    assert [_parent_id(item) for item in listed] == ["cp-0002", None]


def test_prune_refuses_threads_that_use_a_delta_channel(api: _Api) -> None:
    _put_chain(api, "plain", 3)
    # A DeltaChannel value that LangGraph rebuilds from older checkpoints.
    _put_chain(api, "replays", 2)
    api.put(
        _config("replays", "", "cp-0001"),
        _checkpoint("cp-0002"),
        _metadata(counters_since_delta_snapshot={"messages": (1, 1)}),
    )
    # A DeltaChannel value stored in full.
    _put_chain(api, "snapshot", 2)
    api.put(
        _config("snapshot", "", "cp-0001"),
        _checkpoint("cp-0002", {"messages": _DeltaSnapshot(["hi"])}),
    )
    before = copy.deepcopy(api.store.docs)

    with pytest.raises(NotImplementedError, match="DeltaChannel: replays, snapshot"):
        api.prune(["plain", "replays", "snapshot"])
    assert api.store.docs == before

    api.prune(["replays", "snapshot"], strategy="delete")
    assert {path[1] for path in api.store.docs} == {_encode_doc_id("plain")}
    assert len(api.list(_config("plain"))) == 3


def test_prune_with_a_langgraph_that_has_no_delta_channel(api: _Api) -> None:
    # langgraph-checkpoint releases before DeltaChannel have no snapshot type.
    _put_chain(api, "t1", 3)
    with patch("langchain_google_firestore.langgraph_checkpoint._DeltaSnapshot", None):
        api.prune(["t1"])
    assert _ids(api.list(_config("t1"))) == ["cp-0002"]


def test_prune_delete_strategy_and_arguments(api: _Api) -> None:
    _put_chain(api, "t1", 2)
    _put_chain(api, "t2", 2)
    _put_chain(api, "t3", 2)

    api.store.reset_counters()
    with pytest.raises(TypeError, match="not a str"):
        api.prune("t1")
    with pytest.raises(ValueError, match="Unknown prune strategy"):
        api.prune(["t1"], strategy="keep_two")
    api.prune([])
    assert api.store.rpcs == 0
    api.prune(["missing"])
    api.prune(["missing"], strategy="delete")
    assert api.store.commits == 0

    api.prune(["t1", "t2"], strategy="delete")
    assert _stored_checkpoints(api.store) == {
        _cp_path("t3", "", "cp-0000"),
        _cp_path("t3", "", "cp-0001"),
    }


def test_prune_can_be_run_again_after_a_failure(api: _Api) -> None:
    chain = _put_chain(api, "t1", 40)
    for stored in chain:
        api.put_writes(stored, [(f"ch{i}", i) for i in range(20)], "task-1")

    api.store.reset_counters()
    api.store.fail_commit_at = 2
    with pytest.raises(RuntimeError, match="injected commit failure"):
        api.prune(["t1"])

    # Some old checkpoints are gone, and the thread still loads.
    assert 1 < len(api.list(_config("t1"))) < 40
    head = api.must_get(_config("t1"))
    assert head.checkpoint["id"] == "cp-0039"
    assert head.pending_writes is not None and len(head.pending_writes) == 20

    api.prune(["t1"])
    assert _stored_checkpoints(api.store) == {_cp_path("t1", "", "cp-0039")}
    assert len(api.store.docs) == 21


# ---------------------------------------------------------------------------
# delete_for_runs
# ---------------------------------------------------------------------------


def test_put_stores_the_run_id_of_a_checkpoint(api: _Api) -> None:
    api.put(_config(), _checkpoint("cp-1"), _metadata(run_id="run-1"))
    from_config = _config()
    from_config["metadata"] = {"run_id": "run-2"}
    api.put(from_config, _checkpoint("cp-2"))
    api.put(_config(), _checkpoint("cp-3"))

    docs = api.store.docs
    assert docs[_cp_path("t1", "", "cp-1")]["run_id"] == "run-1"
    assert docs[_cp_path("t1", "", "cp-2")]["run_id"] == "run-2"
    assert "run_id" not in docs[_cp_path("t1", "", "cp-3")]
    assert api.must_get(_config("t1", "", "cp-2")).metadata["run_id"] == "run-2"


def test_delete_for_runs_deletes_the_checkpoints_of_those_runs(api: _Api) -> None:
    big = b"x" * (3 * MAX_DOCUMENT_BYTES // 2)
    _put_run(api, "t1", "run-a", ["cp-1", "cp-2"])
    middle = _put_run(api, "t1", "run-b", ["cp-3", "cp-4"], parent="cp-2")
    api.put_writes(middle[0], [("blob", big), ("n", 1)], "task-1")
    _put_run(api, "t1", "run-c", ["cp-5", "cp-6"], parent="cp-4")
    _put_run(api, "t1", "run-b", ["sub-1"], ns="worker:task-1")
    _put_run(api, "t2", "run-b", ["cp-1"])
    _put_run(api, "t2", "run-d", ["cp-2"], parent="cp-1")
    api.put(_config("t3"), _checkpoint("cp-1"))

    api.delete_for_runs(["run-b"])

    assert _stored_checkpoints(api.store) == {
        _cp_path("t1", "", "cp-1"),
        _cp_path("t1", "", "cp-2"),
        _cp_path("t1", "", "cp-5"),
        _cp_path("t1", "", "cp-6"),
        _cp_path("t2", "", "cp-2"),
        _cp_path("t3", "", "cp-1"),
    }
    listed = api.list(_config("t1"))
    assert _ids(listed) == ["cp-6", "cp-5", "cp-2", "cp-1"]
    # cp-5 lost its parent cp-4; the other links are untouched.
    assert [_parent_id(item) for item in listed] == ["cp-5", None, "cp-1", None]
    assert _parent_id(api.must_get(_config("t2"))) is None
    assert api.must_get(_config("t1")).checkpoint["channel_values"] == {"n": "cp-6"}


def test_delete_for_runs_queries_only_by_run_id(api: _Api) -> None:
    run_ids = [f"run-{i:03d}" for i in range(2 * MAX_IN_VALUES + 5)]
    for i, run_id in enumerate(run_ids):
        _put_run(api, f"t{i % 7}", run_id, [f"cp-{i:03d}"])
    _put_run(api, "t0", "run-keep", ["cp-keep"])

    api.delete_for_runs(run_ids + run_ids[:3])

    assert _stored_checkpoints(api.store) == {_cp_path("t0", "", "cp-keep")}
    # One index, on the run_id field of the checkpoint collection group, is
    # enough for every query that is not confined to one namespace.
    assert api.store.group_queries == [(CHECKPOINTS_COLLECTION, ("run_id",))] * 3


def test_delete_for_runs_leaves_other_collections_alone(api: _Api) -> None:
    _put_run(api, "t1", "run-a", ["cp-1"])
    # Checkpoint collections of other savers in the same database, one of them
    # nested under this saver's collection.
    for collection in ("Other", f"{DEFAULT_COLLECTION}/tenant/Nested"):
        other = FirestoreCheckpointSaver(
            collection=collection, client=FakeClient(api.store)  # type: ignore[arg-type]
        )
        other.put(_config(), _checkpoint("cp-1"), _metadata(run_id="run-a"), {})

    api.delete_for_runs(["run-a"])

    # Only the checkpoint documents of the other two collections are left.
    assert sorted(path[:-5] for path in api.store.docs) == [
        (DEFAULT_COLLECTION, "tenant", "Nested"),
        ("Other",),
    ]


def test_delete_for_runs_refuses_to_break_a_delta_channel(api: _Api) -> None:
    counters = {"messages": (2, 2)}
    _put_run(api, "t1", "run-a", ["cp-1", "cp-2"])
    # Rebuilds a DeltaChannel value from the checkpoints before it.
    _put_run(
        api,
        "t1",
        "run-b",
        ["cp-3"],
        parent="cp-2",
        counters_since_delta_snapshot=counters,
    )
    # Holds its DeltaChannel value in full, so it needs no older checkpoint.
    _put_run(api, "t2", "run-a", ["cp-1"])
    api.put(
        _config("t2", "", "cp-1"),
        _checkpoint("cp-2", {"messages": _DeltaSnapshot(["hi"])}),
        _metadata(run_id="run-c"),
    )
    before = copy.deepcopy(api.store.docs)

    with pytest.raises(NotImplementedError, match="DeltaChannel from: t1"):
        api.delete_for_runs(["run-a"])
    assert api.store.docs == before

    # The latest run of a thread can always be deleted.
    api.delete_for_runs(["run-b"])
    assert _ids(api.list(_config("t1"))) == ["cp-2", "cp-1"]
    api.delete_for_runs(["run-a"])
    assert _stored_checkpoints(api.store) == {_cp_path("t2", "", "cp-2")}
    assert _parent_id(api.must_get(_config("t2"))) is None


def test_delete_for_runs_arguments(api: _Api) -> None:
    _put_run(api, "t1", "run-a", ["cp-1"])

    api.store.reset_counters()
    with pytest.raises(TypeError, match="not a str"):
        api.delete_for_runs("run-a")
    api.delete_for_runs([])
    assert api.store.rpcs == 0
    api.delete_for_runs(["run-unknown"])
    assert api.store.commits == 0
    assert _stored_checkpoints(api.store) == {_cp_path("t1", "", "cp-1")}


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


def test_async_only_saver_rejects_sync_calls() -> None:
    saver = FirestoreCheckpointSaver(
        async_client=FakeAsyncClient()  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="Pass `client=`"):
        saver.get_tuple(_config())
    with pytest.raises(RuntimeError, match="Pass `client=`"):
        saver.put(_config(), _checkpoint("cp-1"), _metadata(), {})


def test_sync_only_saver_runs_async_calls_on_the_sync_client() -> None:
    store = FakeFirestore()
    saver = FirestoreCheckpointSaver(client=FakeClient(store))  # type: ignore[arg-type]
    stored = asyncio.run(
        saver.aput(_config(), _checkpoint("cp-1", {"n": 1}), _metadata(), {})
    )
    loaded = asyncio.run(saver.aget_tuple(stored))
    assert loaded is not None
    assert loaded.checkpoint["channel_values"] == {"n": 1}
    with pytest.raises(RuntimeError, match="Pass `async_client=`"):
        saver.async_client


def test_both_clients_read_the_same_data() -> None:
    store = FakeFirestore()
    saver = FirestoreCheckpointSaver(
        collection="CustomCheckpoints",
        client=FakeClient(store),  # type: ignore[arg-type]
        async_client=FakeAsyncClient(store),  # type: ignore[arg-type]
    )
    stored = saver.put(
        _config(), _checkpoint("cp-1", {"msg": "hello"}), _metadata(), {}
    )
    loaded = asyncio.run(saver.aget_tuple(stored))
    assert loaded is not None
    assert loaded.checkpoint["channel_values"] == {"msg": "hello"}
    assert all(path[0] == "CustomCheckpoints" for path in store.docs)
    assert saver.client._client_info.user_agent == USER_AGENT
    assert saver.async_client._client_info.user_agent == USER_AGENT


def test_default_clients_are_created_on_first_use() -> None:
    with (
        patch(
            "langchain_google_firestore.common.firestore.Client",
            return_value=FakeClient(),
        ) as sync_factory,
        patch(
            "langchain_google_firestore.common.firestore.AsyncClient",
            return_value=FakeAsyncClient(),
        ) as async_factory,
    ):
        saver = FirestoreCheckpointSaver()
        sync_factory.assert_not_called()
        async_factory.assert_not_called()
        assert saver.client is saver.client
        assert saver.async_client is saver.async_client
        sync_factory.assert_called_once()
        async_factory.assert_called_once()
        assert saver.client._client_info.user_agent == USER_AGENT
        assert saver.async_client._client_info.user_agent == USER_AGENT


def test_user_agent_helpers() -> None:
    sync_client = FakeClient(user_agent="")
    client_with_user_agent("ua-a", sync_client)  # type: ignore[arg-type]
    assert sync_client._client_info.user_agent == "ua-a"
    client_with_user_agent("ua-b", sync_client)  # type: ignore[arg-type]
    client_with_user_agent("ua-b", sync_client)  # type: ignore[arg-type]
    assert sync_client._client_info.user_agent == "ua-b ua-a"

    async_client = FakeAsyncClient(user_agent="")
    async_client_with_user_agent("ua-a", async_client)  # type: ignore[arg-type]
    assert async_client._client_info.user_agent == "ua-a"
    async_client_with_user_agent("ua-b", async_client)  # type: ignore[arg-type]
    async_client_with_user_agent("ua-b", async_client)  # type: ignore[arg-type]
    assert async_client._client_info.user_agent == "ua-b ua-a"


# ---------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------


def test_get_next_version() -> None:
    saver = FirestoreCheckpointSaver(client=FakeClient())  # type: ignore[arg-type]
    first = saver.get_next_version(None, None)
    assert first.startswith(f"{1:032}.")
    assert saver.get_next_version(first, None).startswith(f"{2:032}.")
    assert saver.get_next_version(5, None).startswith(  # type: ignore[arg-type]
        f"{6:032}."
    )


def test_encode_doc_id_edge_cases() -> None:
    raw_ids = ["", ".", "..", "__reserved__", "a/b/c", "child:1", "with spaces"]
    encoded_ids = [_encode_doc_id(raw) for raw in raw_ids]
    assert len(set(encoded_ids)) == len(raw_ids)
    for encoded in encoded_ids:
        assert encoded
        assert "/" not in encoded
        assert encoded not in (".", "..")
        assert not (encoded.startswith("__") and encoded.endswith("__"))

    long_id = "x" * 1200
    hashed = _encode_doc_id(long_id)
    assert hashed.startswith("sha256_") and len(hashed) == len("sha256_") + 64
    assert _encode_doc_id(long_id) == hashed
    assert _encode_doc_id(long_id + "y") != hashed


def test_fake_enforces_firestore_size_limits() -> None:
    client = FakeClient()
    target = client.collection("c").document("d")

    batch = client.batch()
    batch.set(target, {"data": b"x" * MAX_DOCUMENT_BYTES})
    with pytest.raises(InvalidArgument, match="byte limit"):
        batch.commit()

    batch = client.batch()
    for i in range(11):
        batch.set(client.collection("c").document(f"d{i}"), {"data": b"x" * 1_000_000})
    with pytest.raises(InvalidArgument, match="Request is"):
        batch.commit()
    assert not client.store.docs

    # Listing a collection returns document contents, up to 4 MiB per response.
    for i in range(5):
        batch = client.batch()
        batch.set(client.collection("c").document(f"d{i}"), {"data": b"x" * 900_000})
        batch.commit()
    with pytest.raises(ResourceExhausted, match="larger than max"):
        list(client.collection("c").list_documents())
    assert len(list(client.collection("c").select(["__name__"]).stream())) == 5


def test_fake_enforces_firestore_write_and_query_rules() -> None:
    client = FakeClient()

    batch = client.batch()
    batch.update(client.collection("c").document("missing"), {"n": 1})
    with pytest.raises(NotFound, match="No document to update"):
        batch.commit()
    assert not client.store.docs

    too_many = FieldFilter("n", "in", list(range(MAX_IN_VALUES + 1)))
    with pytest.raises(InvalidArgument, match="'in' filters"):
        list(client.collection_group("c").where(filter=too_many).stream())


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------


def test_checkpointer_is_importable_from_the_package() -> None:
    assert (
        langchain_google_firestore.FirestoreCheckpointSaver is FirestoreCheckpointSaver
    )
    assert "FirestoreCheckpointSaver" not in langchain_google_firestore.__all__
    with pytest.raises(AttributeError):
        langchain_google_firestore.NoSuchName  # type: ignore[attr-defined]


def test_package_still_works_without_the_langgraph_extra() -> None:
    module = "langchain_google_firestore.langgraph_checkpoint"
    with patch.dict(sys.modules, {module: None}):
        namespace: Dict[str, Any] = {}
        exec("from langchain_google_firestore import *", namespace)
        assert "FirestoreVectorStore" in namespace
        assert "FirestoreCheckpointSaver" not in namespace
        with pytest.raises(
            ImportError, match=r"langchain-google-firestore\[langgraph\]"
        ):
            langchain_google_firestore.__getattr__("FirestoreCheckpointSaver")
