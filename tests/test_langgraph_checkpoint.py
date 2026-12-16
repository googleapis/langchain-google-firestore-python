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
import hashlib
import itertools
import sys
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from types import SimpleNamespace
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
from google.auth.credentials import AnonymousCredentials
from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1 import _helpers  # type: ignore
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from google.cloud.firestore_v1.types import document as document_pb  # type: ignore
from google.cloud.firestore_v1.types import write as write_pb  # type: ignore
from google.cloud.firestore_v1.vector import Vector  # type: ignore
from grpc.aio import UsageError  # type: ignore[import-untyped]
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, CheckpointTuple
from langgraph.checkpoint.conformance import (  # type: ignore[import-untyped]
    checkpointer_test,
    validate,
)
from langgraph.checkpoint.serde.types import ERROR, _DeltaSnapshot

import langchain_google_firestore
from langchain_google_firestore import (
    FirestoreCheckpointSaver,
    langgraph_checkpoint_utils,
)
from langchain_google_firestore.langgraph_checkpoint import (
    DEFAULT_COLLECTION,
    USER_AGENT,
)
from langchain_google_firestore.langgraph_checkpoint_utils import (
    CHECKPOINTS_COLLECTION,
    CHUNKS_COLLECTION,
    LIST_PAGE_SIZE,
    NAMESPACES_COLLECTION,
    WRITE_BATCH_SIZE,
    WRITES_COLLECTION,
    _BatchWriter,
    _document_bytes,
    _encode_doc_id,
    _encode_write_id,
    _inline_or_chunks,
    _request_bytes,
    _value_request_bytes,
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


def _chunk_paths(store: FakeFirestore, cp_path: Path, owner: str) -> List[Path]:
    """Paths of the stored chunks of a checkpoint (`cp`) or of a write, in order."""
    chunks: Path = (*cp_path, CHUNKS_COLLECTION)
    return sorted(
        path
        for path in store.docs
        if path[:-1] == chunks and path[-1].startswith(f"{owner}_")
    )


def test_large_values_are_split_across_documents(api: _Api) -> None:
    big = b"x" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1", {"blob": big, "small": 1}))
    cp_path = _cp_path("t1", "", "cp-1")
    document = api.store.docs[cp_path]
    assert document["chunk_count"] == 3
    assert "checkpoint_data" not in document
    assert api.store.commits == 1

    # The chunks are named after the SHA-256 of the value they hold together.
    chunk_paths = _chunk_paths(api.store, cp_path, "cp")
    payload = b"".join(api.store.docs[path]["data"] for path in chunk_paths)
    sha256 = hashlib.sha256(payload).hexdigest()
    assert document["chunk_sha256"] == sha256
    assert len(payload) == document["checkpoint_size"]
    assert [path[-1] for path in chunk_paths] == [
        f"cp_{sha256}_{index:06d}" for index in range(3)
    ]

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


def test_a_large_value_can_be_stored_again_after_a_failed_attempt(api: _Api) -> None:
    big = b"x" * (MAX_REQUEST_BYTES + MAX_DOCUMENT_BYTES)
    api.store.fail_commit_at = 2
    with pytest.raises(RuntimeError, match="injected commit failure"):
        api.put(_config(), _checkpoint("cp-1", {"blob": big}))
    # The chunks of the first commit are there. Storing the same checkpoint
    # again writes the same chunks over them.
    stored = api.put(_config(), _checkpoint("cp-1", {"blob": big}))
    assert api.must_get(stored).checkpoint["channel_values"] == {"blob": big}

    api.store.fail_commit_at = api.store.commits + 2
    with pytest.raises(RuntimeError, match="injected commit failure"):
        api.put_writes(stored, [("blob", big)], "task-1")
    assert api.must_get(stored).pending_writes == []
    api.put_writes(stored, [("blob", big)], "task-1")
    assert api.must_get(stored).pending_writes == [("task-1", "blob", big)]


def test_missing_chunk_is_an_error(api: _Api) -> None:
    big = b"x" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1", {"blob": big}))
    api.put_writes(stored, [("blob", big)], "task-1")
    cp_path = _cp_path("t1", "", "cp-1")

    del api.store.docs[
        _chunk_paths(api.store, cp_path, _encode_write_id("task-1", 0))[1]
    ]
    with pytest.raises(RuntimeError, match="Pending write .* is incomplete"):
        api.get_tuple(stored)

    del api.store.docs[_chunk_paths(api.store, cp_path, "cp")[1]]
    with pytest.raises(RuntimeError, match="Checkpoint 'cp-1' is incomplete"):
        api.get_tuple(stored)


def test_metadata_that_cannot_fit_is_rejected(api: _Api) -> None:
    with pytest.raises(ValueError, match="metadata"):
        api.put(_config(), _checkpoint("cp-1"), _metadata(note="x" * 1_000_000))
    assert not api.store.docs


def test_sizes_count_every_field_in_utf8_bytes(api: _Api) -> None:
    # 60,000 characters that take 180,000 bytes.
    wide = "\u9891" * 60_000
    payload = b"x" * 890_000

    # Next to such a namespace or channel name, the payload no longer fits in
    # the same document.
    stored = api.put(_config("t1", wide), _checkpoint("cp-1", {"blob": payload}))
    api.put_writes(stored, [(wide, payload)], "task-1")
    assert all(
        document_size(path, data) <= MAX_DOCUMENT_BYTES
        for path, data in api.store.docs.items()
    )
    loaded = api.must_get(stored)
    assert loaded.checkpoint["channel_values"] == {"blob": payload}
    assert loaded.pending_writes == [("task-1", wide, payload)]

    # 120 writes of about 90,000 bytes each, in a third as many characters,
    # are more than one request may carry.
    many = [("\u9891" * 30_000 + str(i), i) for i in range(120)]
    api.store.reset_counters()
    api.put_writes(stored, many, "task-2")
    assert api.store.commits == 2
    assert len(api.must_get(stored).pending_writes or []) == 121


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


def test_put_writes_keeps_the_first_value_when_the_rejection_is_misreported(
    api: _Api,
) -> None:
    big = b"a" * (3 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.put_writes(stored, [("a", 1), ("blob", big)], "task-1")

    # A real database does not always report a rejected create as
    # AlreadyExists.
    api.store.precondition_error_shape = "status_mismatch"
    api.put_writes(stored, [("a", 9), ("blob", b"other"), ("c", 7)], "task-1")
    api.put_writes(stored, [("a", 9), ("blob", b"other"), ("c", 8)], "task-1")

    assert api.must_get(stored).pending_writes == [
        ("task-1", "a", 1),
        ("task-1", "blob", big),
        ("task-1", "c", 7),
    ]


@pytest.mark.parametrize(
    "error", [ResourceExhausted("Quota exceeded."), ValueError("not about a create")]
)
def test_put_writes_raises_an_error_that_is_not_a_rejected_create(
    api: _Api, error: Exception
) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.put_writes(stored, [("a", 1)], "task-1")
    before = copy.deepcopy(api.store.docs)
    api.store.commit_failure = error

    api.store.reset_counters()
    api.store.fail_commit_at = 1
    with pytest.raises(type(error)) as raised:
        api.put_writes(stored, [("b", 2)], "task-2")
    assert raised.value is error
    # The write is not sent a second time.
    assert api.store.commits == 1

    # Writes to the special channels are never created, so nothing is looked
    # up either.
    api.store.reset_counters()
    api.store.fail_commit_at = 1
    with pytest.raises(type(error)):
        api.put_writes(stored, [(ERROR, "boom")], "task-2")
    assert api.store.rpcs == 1
    assert api.store.docs == before


def test_put_writes_keeps_a_write_that_another_writer_stores_meanwhile(
    api: _Api,
) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.put_writes(stored, [("a", 1)], "task-1")
    racing = FirestoreCheckpointSaver(
        client=FakeClient(api.store)  # type: ignore[arg-type]
    )

    def store_c() -> None:
        racing.put_writes(stored, [("a", 5), ("c", "theirs")], "task-1")

    # Runs right after put_writes has read that only "a" is stored.
    api.store.after_get_all_hook = store_c
    api.put_writes(stored, [("a", 9), ("c", "ours")], "task-1")

    assert api.must_get(stored).pending_writes == [
        ("task-1", "a", 1),
        ("task-1", "c", "theirs"),
    ]


def test_put_writes_retry_with_large_values(api: _Api) -> None:
    first = b"a" * (3 * MAX_DOCUMENT_BYTES // 2)
    second = b"b" * (5 * MAX_DOCUMENT_BYTES // 2)
    stored = api.put(_config(), _checkpoint("cp-1"))

    api.put_writes(stored, [("blob", first)], "task-1")
    api.store.reset_counters()
    api.put_writes(stored, [("blob", second)], "task-1")
    # The stored write is found before any chunk of the second value is sent.
    assert (api.store.rpcs, api.store.commits) == (1, 0)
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
    # One page of metadata, two batch gets for the 22 matches, and one read of
    # pending writes for each.
    assert api.store.rpcs == 1 + 2 + 22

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

    # Threads are walked as the listing is consumed: the threads, the
    # namespaces of the first one, its newest checkpoint and the pending
    # writes of that checkpoint.
    api.store.reset_counters()
    assert len(api.list(None, limit=1)) == 1
    assert api.store.rpcs == 4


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
    # A subgraph compiled with `checkpointer=True`: no task ID in its namespace.
    call("memory", "cp-0000")

    api.prune(["t1"])

    # The calls made from cp-0000 and cp-0001 are over: the root graph has
    # moved past those checkpoints. The call made from the latest root
    # checkpoint may still be running, and the one whose root checkpoint is
    # not stored may not have saved it yet: both keep their latest checkpoint.
    # So does the subgraph whose state outlives a call.
    assert _stored_checkpoints(api.store) == {
        _cp_path("t1", "", "cp-0002"),
        _cp_path("t1", "worker:task-b", "worker:task-b-1"),
        _cp_path("t1", "worker:task-c", "worker:task-c-1"),
        _cp_path("t1", "memory", "memory-1"),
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
    with patch(
        "langchain_google_firestore.langgraph_checkpoint_utils._DeltaSnapshot", None
    ):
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
# Deletions that stop part way, or that race
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["prune", "delete_for_runs"])
def test_a_deletion_cut_short_fails_loudly_and_can_be_finished(
    api: _Api, method: str
) -> None:
    # A checkpoint in chunks, with more pending writes than one commit deletes.
    big = b"x" * (3 * MAX_DOCUMENT_BYTES // 2)
    old = api.put(
        _config(), _checkpoint("cp-1", {"blob": big}), _metadata(run_id="run-a")
    )
    api.put_writes(old, [(f"ch{i}", i) for i in range(WRITE_BATCH_SIZE + 100)], "t-1")
    api.put(old, _checkpoint("cp-2", {"n": 2}), _metadata(run_id="run-b"))

    def delete() -> None:
        if method == "prune":
            api.prune(["t1"])
        else:
            api.delete_for_runs(["run-a"])

    api.store.reset_counters()
    api.store.fail_commit_at = 3
    with pytest.raises(RuntimeError, match="injected commit failure"):
        delete()

    # The checkpoint document is deleted last, so the checkpoint is still
    # there. Its chunks are gone, and reading it says so.
    assert _cp_path("t1", "", "cp-1") in api.store.docs
    with pytest.raises(RuntimeError, match="Checkpoint 'cp-1' is incomplete"):
        api.get_tuple(old)
    assert api.must_get(_config()).checkpoint["id"] == "cp-2"

    delete()
    assert set(api.store.docs) == {_cp_path("t1", "", "cp-2")}
    assert api.must_get(_config()).parent_config is None


def test_a_deletion_that_loses_a_race_raises_and_can_be_run_again(api: _Api) -> None:
    _put_run(api, "t1", "run-a", ["cp-1"])
    _put_run(api, "t1", "run-b", ["cp-2"], parent="cp-1")
    child = _cp_path("t1", "", "cp-2")

    # Another call deletes cp-2 right after this one has read that cp-2 is
    # about to lose its parent.
    def delete_child() -> None:
        del api.store.docs[child]

    def after_the_run_query() -> None:
        api.store.after_query_hook = delete_child

    api.store.after_query_hook = after_the_run_query
    with pytest.raises(NotFound, match="No document to update"):
        api.delete_for_runs(["run-a"])
    # The update did not bring cp-2 back, and nothing else was committed.
    assert set(api.store.docs) == {_cp_path("t1", "", "cp-1")}

    api.delete_for_runs(["run-a"])
    assert not api.store.docs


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


def test_sync_only_saver_lists_lazily_from_async_code() -> None:
    api = _Api("sync")
    _put_chain(api, "t1", 45)

    async def newest_two() -> List[str]:
        ids: List[str] = []
        async for item in api.saver.alist(_config()):
            ids.append(item.checkpoint["id"])
            if len(ids) == 2:
                break
        return ids

    api.store.reset_counters()
    assert asyncio.run(newest_two()) == ["cp-0044", "cp-0043"]
    # One page of checkpoints, and the pending writes of the two consumed.
    assert api.store.rpcs == 3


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


def test_close_closes_only_the_clients_the_saver_created() -> None:
    own_sync, own_async = FakeClient(), FakeAsyncClient()
    saver = FirestoreCheckpointSaver(
        client=own_sync, async_client=own_async  # type: ignore[arg-type]
    )
    with saver:
        pass
    asyncio.run(saver.aclose())
    assert not own_sync._transport.closed
    assert not own_async._transport.closed
    assert saver.client is own_sync

    with (
        patch(
            "langchain_google_firestore.common.firestore.Client",
            side_effect=lambda **_: FakeClient(),
        ),
        patch(
            "langchain_google_firestore.common.firestore.AsyncClient",
            side_effect=lambda **_: FakeAsyncClient(),
        ),
    ):
        saver = FirestoreCheckpointSaver()
        with saver as entered:
            first = saver.client
        assert entered is saver
        assert first._transport.closed  # type: ignore[attr-defined]
        # The saver stays usable, with a new client.
        assert saver.client is not first

        async def use() -> Tuple[Any, Any]:
            async with saver as entered:
                assert entered is saver
                return saver.client, saver.async_client

        sync_client, async_client = asyncio.run(use())
        assert sync_client._transport.closed
        assert async_client._transport.closed
        assert saver.async_client is not async_client


def test_close_closes_the_grpc_channel_of_a_real_client() -> None:
    real_sync, real_async = firestore.Client, firestore.AsyncClient
    offline = {"project": "offline", "credentials": AnonymousCredentials()}
    with (
        patch(
            "langchain_google_firestore.common.firestore.Client",
            side_effect=lambda **kwargs: real_sync(**offline, **kwargs),
        ),
        patch(
            "langchain_google_firestore.common.firestore.AsyncClient",
            side_effect=lambda **kwargs: real_async(**offline, **kwargs),
        ),
    ):
        saver = FirestoreCheckpointSaver()
        # A client that made no call has no channel yet.
        unused = saver.client
        saver.close()
        assert saver.client is not unused

        client = saver.client
        client._firestore_api  # opens the channel, as the first call does
        saver.close()
        with pytest.raises(ValueError, match="(?i)closed"):
            client.collection("c").document("d").get()

        async def use_and_close() -> None:
            unused_async = saver.async_client
            await saver.aclose()
            assert saver.async_client is not unused_async

            async_client = saver.async_client
            async_client._firestore_api
            await saver.aclose()
            with pytest.raises(UsageError, match="(?i)closed"):
                await async_client.collection("c").document("d").get()

        asyncio.run(use_and_close())


def test_slashes_around_the_collection_name_are_ignored(api: _Api) -> None:
    _put_run(api, "t1", "run-a", ["cp-1"])
    slashed = FirestoreCheckpointSaver(
        collection=f"/{DEFAULT_COLLECTION}/",
        client=FakeClient(api.store),  # type: ignore[arg-type]
    )
    assert slashed.collection_name == DEFAULT_COLLECTION
    assert slashed.get_tuple(_config()) is not None
    slashed.delete_for_runs(["run-a"])
    assert not api.store.docs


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
    # Before its first use the class is listed, but not loaded.
    vars(langchain_google_firestore).pop("FirestoreCheckpointSaver", None)
    assert "FirestoreCheckpointSaver" in dir(langchain_google_firestore)
    assert "FirestoreVectorStore" in dir(langchain_google_firestore)

    assert (
        langchain_google_firestore.FirestoreCheckpointSaver is FirestoreCheckpointSaver
    )
    # Once loaded, the class is an ordinary attribute of the package.
    assert vars(langchain_google_firestore)["FirestoreCheckpointSaver"] is (
        FirestoreCheckpointSaver
    )
    assert "FirestoreCheckpointSaver" not in langchain_google_firestore.__all__
    with pytest.raises(AttributeError):
        langchain_google_firestore.NoSuchName  # type: ignore[attr-defined]


def test_package_still_works_without_the_langgraph_extra() -> None:
    # Forget LangGraph and the module that imports it, then make LangGraph
    # impossible to import, as it is when the extra is not installed.
    module = "langchain_google_firestore.langgraph_checkpoint"
    with patch.dict(sys.modules):
        for name in [name for name in sys.modules if name.startswith("langgraph")]:
            del sys.modules[name]
        del sys.modules[module]
        sys.modules["langgraph"] = None  # type: ignore[assignment]

        namespace: Dict[str, Any] = {}
        exec("from langchain_google_firestore import *", namespace)
        assert "FirestoreVectorStore" in namespace
        assert "FirestoreCheckpointSaver" not in namespace
        with pytest.raises(
            ImportError, match=r"langchain-google-firestore\[langgraph\]"
        ):
            langchain_google_firestore.__getattr__("FirestoreCheckpointSaver")


def test_another_import_error_is_not_blamed_on_the_extra() -> None:
    module = "langchain_google_firestore.langgraph_checkpoint"
    with patch.dict(sys.modules, {module: None}):
        with pytest.raises(ImportError) as raised:
            langchain_google_firestore.__getattr__("FirestoreCheckpointSaver")
    assert "extra" not in str(raised.value)
    assert raised.value.name == module


# ---------------------------------------------------------------------------
# Values at the edges
# ---------------------------------------------------------------------------


def test_an_empty_value_is_never_put_in_chunks(api: _Api) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    api.put_writes(stored, [("", None)], "task-0")
    ((path, small),) = [
        item for item in api.store.docs.items() if item[0][-2] == WRITES_COLLECTION
    ]
    # None is serialized as no bytes at all.
    assert small["value_data"] == b""

    # A channel name so long that the value field no longer fits beside it.
    # There is nothing to put in a chunk, so the value stays where it is.
    room = 900_000 - (document_size(path, small) - len("value_data") - 1)
    channel = "c" * room
    api.put_writes(stored, [(channel, None)], "task-1")
    assert api.must_get(stored).pending_writes == [
        ("task-0", "", None),
        ("task-1", channel, None),
    ]
    assert not [path for path in api.store.docs if CHUNKS_COLLECTION in path]


def test_a_value_is_put_in_chunks_from_one_byte_over_the_limit() -> None:
    ref = FakeClient(FakeFirestore()).collection("Things").document("thing")
    room = 900_000 - _document_bytes(ref, {"value": b""})

    document, chunks = _inline_or_chunks(ref, ref, "owner", {}, "value", b"x" * room)
    assert document == {"value": b"x" * room} and not chunks

    over = b"x" * (room + 1)
    document, chunks = _inline_or_chunks(ref, ref, "owner", {}, "value", over)
    assert "value" not in document
    assert document["chunk_count"] == len(chunks) == 1


def test_a_pending_write_whose_names_cannot_fit_is_rejected(api: _Api) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    before = copy.deepcopy(api.store.docs)
    writes = [("a", 1), ("c" * 1_000_000, b"x" * 2_000_000)]
    with pytest.raises(ValueError, match="channel and IDs of pending write 1 take"):
        api.put_writes(stored, writes, "task-1")
    assert api.store.docs == before


def test_a_bytearray_value_is_stored_as_bytes(api: _Api) -> None:
    stored = api.put(_config(), _checkpoint("cp-1"))
    small, large = bytearray(b"abc"), bytearray(b"x" * 2_000_000)
    api.put_writes(stored, [("small", small), ("large", large)], "task-1")

    # LangGraph serializes a bytearray as itself; Firestore only takes bytes.
    values = [
        document[field]
        for document in api.store.docs.values()
        for field in ("value_data", "data")
        if field in document
    ]
    assert len(values) == 4 and all(type(value) is bytes for value in values)
    assert api.must_get(stored).pending_writes == [
        ("task-1", "small", small),
        ("task-1", "large", large),
    ]


# ---------------------------------------------------------------------------
# Writes in several commits
# ---------------------------------------------------------------------------


def test_writes_that_belong_together_share_a_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(langgraph_checkpoint_utils, "WRITE_BATCH_SIZE", 4)
    store = FakeFirestore()
    client = FakeClient(store)
    things = client.collection("Things")

    def group(name: str, count: int) -> List[Any]:
        return [("set", things.document(f"{name}{i}"), {"n": i}) for i in range(count)]

    writer = _BatchWriter(client)
    writer.add_group(group("a", 3))
    # Does not fit beside the first group, which is committed to make room.
    writer.add_group(group("b", 2))
    # More than one commit holds: split where a commit is full.
    writer.add_group(group("c", 6))
    assert writer.committed == 9
    writer.flush()
    assert writer.committed == 11
    assert [[path[-1] for path in commit] for commit in store.commit_log] == [
        ["a0", "a1", "a2"],
        ["b0", "b1"],
        ["c0", "c1", "c2", "c3"],
        ["c4", "c5"],
    ]


@pytest.mark.parametrize(
    "document",
    [
        {"data": b"x" * 900_000},
        {"text": "\u9891" * 30_000, "n": -1, "none": None, "flag": True},
        {"embedding": Vector([0.5] * 2048), "item": "$u!k"},
        {"value": {"a": [{"k": -1}, "", {}], "b": {}, "c": {"d": {"e": 1.5}}}},
        {"at": datetime(2026, 1, 1, tzinfo=timezone.utc), "strings": [""] * 1000},
    ],
)
def test_a_write_is_counted_as_at_least_what_it_takes_in_a_request(
    document: Dict[str, Any],
) -> None:
    # What the Firestore client sends for the write.
    name = "projects/demo/databases/(default)/documents/Things/thing-1"
    fields = _helpers.encode_dict(document)
    sent = write_pb.Write(update=document_pb.Document(name=name, fields=fields))
    actual = sent._pb.ByteSize()

    counted = _request_bytes(SimpleNamespace(path="Things/thing-1"), document)
    # Never less, and not much more: the allowance for the database name and
    # for a vector's wrapping is all that is added.
    assert actual <= counted <= actual + 400


@pytest.mark.parametrize(
    "value",
    [
        # A length that takes three bytes to write down.
        "x" * 20_000,
        {f"name-{i}": -1 for i in range(50)},
        {"none": None, "at": datetime(2026, 1, 1, tzinfo=timezone.utc)},
    ],
)
def test_no_kind_of_value_is_counted_as_less_than_it_takes(value: Any) -> None:
    actual = _helpers.encode_value(value)._pb.ByteSize()
    assert actual <= _value_request_bytes(value) <= actual + 100


def test_a_commit_is_filled_up_to_what_its_writes_take_in_a_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeFirestore()
    client = FakeClient(store)
    things = client.collection("Things")
    # A list of numbers takes far more room in a request than Firestore
    # counts for it in a document.
    document = {"embedding": [0.5] * 100}
    size = _request_bytes(things.document("a"), document)
    monkeypatch.setattr(langgraph_checkpoint_utils, "_MAX_BATCH_BYTES", 2 * size)

    writer = _BatchWriter(client)
    for name in "abc":
        writer.add("set", things.document(name), document)
    writer.flush()
    assert [[path[-1] for path in commit] for commit in store.commit_log] == [
        ["a", "b"],
        ["c"],
    ]


def test_put_writes_replaces_a_special_write_once_when_it_sends_again(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(langgraph_checkpoint_utils, "WRITE_BATCH_SIZE", 2)
    stored = api.put(_config(), _checkpoint("cp-1"))
    # Another caller has stored the fourth write of the task, and an error.
    theirs = [(ERROR, "x"), (ERROR, "x"), (ERROR, "old"), ("c", "theirs")]
    api.put_writes(stored, theirs, "task-1")

    api.store.commit_log.clear()
    api.put_writes(stored, [(ERROR, "boom"), ("a", 1), ("b", 2), ("c", 3)], "task-1")

    # The commit with "c" was rejected and everything left was sent again.
    # The error is in one commit only, the last: it replaced the old one once.
    error_id = _encode_write_id("task-1", -1)
    commits = [[path[-1] for path in commit] for commit in api.store.commit_log]
    assert [error_id in commit for commit in commits] == [False, True]
    assert api.must_get(stored).pending_writes == [
        ("task-1", ERROR, "boom"),
        ("task-1", "a", 1),
        ("task-1", "b", 2),
        ("task-1", "c", "theirs"),
    ]


def test_put_writes_does_not_send_again_once_its_regular_writes_are_stored(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(langgraph_checkpoint_utils, "WRITE_BATCH_SIZE", 2)
    stored = api.put(_config(), _checkpoint("cp-1"))

    api.store.reset_counters()
    api.store.commit_failure = ValueError("not about a document")
    api.store.fail_commit_at = 2
    with pytest.raises(ValueError, match="not about a document"):
        api.put_writes(stored, [("a", 1), ("b", 2), (ERROR, "boom")], "task-1")
    # The second commit held the error alone. No create was in it to be
    # rejected, so nothing is looked up and nothing is sent again.
    assert (api.store.rpcs, api.store.commits) == (2, 2)


# ---------------------------------------------------------------------------
# Calls that overlap, or stop part way
# ---------------------------------------------------------------------------


def test_copy_thread_leaves_out_a_write_stored_while_it_copies(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = api.put(_config("src"), _checkpoint("cp-1"))
    api.put_writes(stored, [("a", 1)], "task-1")
    racing = FirestoreCheckpointSaver(
        client=FakeClient(api.store)  # type: ignore[arg-type]
    )
    query = api.store.query

    def query_then_write(col_path: Path, *args: Any, **kwargs: Any) -> Any:
        rows = query(col_path, *args, **kwargs)
        if col_path[-1] in (WRITES_COLLECTION, CHUNKS_COLLECTION):
            # A write in chunks, stored once the copy has read the first of
            # the two collections.
            monkeypatch.setattr(api.store, "query", query)
            racing.put_writes(stored, [("big", b"x" * 2_000_000)], "task-2")
        return rows

    monkeypatch.setattr(api.store, "query", query_then_write)
    api.copy_thread("src", "dst")

    source_writes = api.must_get(stored).pending_writes
    assert source_writes is not None and len(source_writes) == 2
    # The copy has no write whose chunks it did not copy.
    assert api.must_get(_config("dst")).pending_writes == [("task-1", "a", 1)]


def test_a_filtered_listing_returns_checkpoints_as_they_are_now(api: _Api) -> None:
    api.put(_config(), _checkpoint("cp-1", {"n": 1}), _metadata(tag="keep"))
    api.put(_config(), _checkpoint("cp-2", {"n": 2}), _metadata(tag="keep"))
    racing = FirestoreCheckpointSaver(
        client=FakeClient(api.store)  # type: ignore[arg-type]
    )

    def write_again() -> None:
        racing.put(_config(), _checkpoint("cp-1", {"n": 10}), _metadata(tag="drop"), {})
        racing.put(
            _config(), _checkpoint("cp-2", {"n": 20}), _metadata(tag="keep", step=7), {}
        )

    # Runs after the listing has scanned the metadata of both checkpoints.
    api.store.after_query_hook = write_again
    found = api.list(_config(), filter={"tag": "keep"})
    assert [
        (item.checkpoint["id"], item.checkpoint["channel_values"], item.metadata)
        for item in found
    ] == [("cp-2", {"n": 20}, _metadata(tag="keep", step=7))]


def test_prune_can_be_run_again_wherever_it_stops(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(langgraph_checkpoint_utils, "WRITE_BATCH_SIZE", 24)
    big = b"x" * (3 * MAX_DOCUMENT_BYTES // 2)

    def thread(fresh: _Api) -> None:
        """A root graph that has moved past a subgraph call of two checkpoints."""
        root = fresh.put(_config(), _checkpoint("cp-1"))
        parents = _metadata(parents={"": "cp-1"})
        first = fresh.put(_config("t1", "worker:task-a"), _checkpoint("a-1"), parents)
        fresh.put_writes(first, [(f"ch{i}", i) for i in range(5)], "task-1")
        # In chunks, and with its writes it takes most of a commit to delete.
        last = fresh.put(first, _checkpoint("a-2", {"blob": big}), parents)
        fresh.put_writes(last, [(f"ch{i}", i) for i in range(20)], "task-1")
        fresh.put(root, _checkpoint("cp-2"))

    stops = 0
    for commit in itertools.count(1):
        fresh = _Api(api.mode)
        thread(fresh)
        fresh.store.reset_counters()
        fresh.store.fail_commit_at = commit
        try:
            fresh.prune(["t1"])
        except RuntimeError as error:
            assert "injected commit failure" in str(error)
            stops += 1
        else:
            break
        # Whatever was deleted, what is left can be read, and pruned again.
        fresh.store.fail_commit_at = None
        fresh.prune(["t1"])
        assert _stored_checkpoints(fresh.store) == {_cp_path("t1", "", "cp-2")}
    assert stops >= 2


def test_prune_deletes_a_subgraph_call_whose_root_checkpoint_is_gone(
    api: _Api,
) -> None:
    first = api.put(_config(), _checkpoint("cp-1"), _metadata(run_id="run-a"))
    call = _metadata(parents={"": "cp-1"}, run_id="run-b")
    api.put(_config("t1", "worker:task-a"), _checkpoint("a-1"), call)
    api.put(first, _checkpoint("cp-2"), _metadata(run_id="run-b"))

    api.delete_for_runs(["run-a"])
    assert _cp_path("t1", "worker:task-a", "a-1") in api.store.docs

    # The root graph has moved past the checkpoint the call started from, so
    # the call is over, although that checkpoint is no longer there to say so.
    api.prune(["t1"])
    assert _stored_checkpoints(api.store) == {_cp_path("t1", "", "cp-2")}


def test_prune_takes_a_thread_that_is_named_twice_once(api: _Api) -> None:
    for thread_id in ("t1", "t2"):
        root = api.put(_config(thread_id), _checkpoint("cp-1"))
        parents = _metadata(parents={"": "cp-1"})
        call = _config(thread_id, "worker:task-a")
        call = api.put(call, _checkpoint("a-1"), parents)
        api.put(call, _checkpoint("a-2"), parents)
        api.put(root, _checkpoint("cp-2"))

    api.store.reset_counters()
    api.prune(["t1"])
    calls_for_one_thread = api.store.rpcs

    api.store.reset_counters()
    api.prune(["t2", "t2"])
    assert api.store.rpcs == calls_for_one_thread
    assert _stored_checkpoints(api.store) == {
        _cp_path("t1", "", "cp-2"),
        _cp_path("t2", "", "cp-2"),
    }


def test_prune_keeps_a_subgraph_call_of_a_thread_with_no_root_checkpoint(
    api: _Api,
) -> None:
    parents = _metadata(parents={"": "cp-1"})
    call = api.put(_config("t1", "worker:task-a"), _checkpoint("a-1"), parents)
    api.put(call, _checkpoint("a-2"), parents)

    api.prune(["t1"])
    assert _stored_checkpoints(api.store) == {_cp_path("t1", "worker:task-a", "a-2")}


def test_prune_and_delete_for_runs_refuse_bytes(api: _Api) -> None:
    with pytest.raises(TypeError, match="thread IDs, not a bytes"):
        api.prune(b"t1")
    with pytest.raises(TypeError, match="run IDs, not a bytes"):
        api.delete_for_runs(b"run-a")


def test_delete_for_runs_leaves_other_documents_under_its_collection_alone(
    api: _Api,
) -> None:
    _put_run(api, "t1", "run-a", ["cp-1"])
    client = FakeClient(api.store)
    # Not a checkpoint of the saver, although it is in a collection of that
    # name below the saver's own, and has the run ID.
    stray = (
        client.collection(DEFAULT_COLLECTION)
        .document(_encode_doc_id("t1"))
        .collection("notes")
        .document("n1")
        .collection(CHECKPOINTS_COLLECTION)
        .document("cp-1")
    )
    batch = client.batch()
    batch.set(stray, {"run_id": "run-a", "checkpoint_id": "cp-1"})
    batch.commit()

    api.delete_for_runs(["run-a"])
    assert list(api.store.docs) == [stray._path]


def test_delete_for_runs_deletes_the_newest_checkpoint_first(api: _Api) -> None:
    _put_run(api, "t1", "run-a", ["cp-1", "cp-2", "cp-3"])
    api.store.commit_log.clear()
    api.delete_for_runs(["run-a"])
    # Stopped after any of them, no checkpoint is left with a deleted parent.
    deleted = [path[-1] for commit in api.store.commit_log for path in commit]
    assert deleted == [_encode_doc_id(f"cp-{i}") for i in (3, 2, 1)]


def test_aclose_closes_the_sync_client_when_the_async_one_fails_to_close() -> None:
    with (
        patch(
            "langchain_google_firestore.common.firestore.Client",
            side_effect=lambda **_: FakeClient(),
        ),
        patch(
            "langchain_google_firestore.common.firestore.AsyncClient",
            side_effect=lambda **_: FakeAsyncClient(),
        ),
    ):
        saver = FirestoreCheckpointSaver()
        sync_client, async_client = saver.client, saver.async_client

        async def fail() -> None:
            raise RuntimeError("Event loop is closed")

        async_client._transport.close = fail  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="Event loop is closed"):
            asyncio.run(saver.aclose())
        assert sync_client._transport.closed  # type: ignore[attr-defined]
