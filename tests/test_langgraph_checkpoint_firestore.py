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

"""Runs FirestoreCheckpointSaver against Firestore itself.

These tests use the real Firestore client, either against a database (with
application default credentials) or against the emulator (with
FIRESTORE_EMULATOR_HOST set). They are skipped when neither is available.
LANGCHAIN_FIRESTORE_TEST_DATABASE selects a database other than the default one.

Against a Standard edition database, the tests that delete runs need the
collection group index that `FirestoreCheckpointSaver.delete_for_runs`
describes. The emulator needs no index.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Dict, Optional, TypedDict

import pytest
from firestore_backend import async_client, backend_available, sync_client
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata
from langgraph.checkpoint.conformance import (  # type: ignore[import-untyped]
    checkpointer_test,
    validate,
)
from langgraph.checkpoint.serde.types import ERROR
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langchain_google_firestore import FirestoreCheckpointSaver

_MIB = 1_048_576


pytestmark = pytest.mark.skipif(
    not backend_available(),
    reason="needs Firestore credentials or FIRESTORE_EMULATOR_HOST",
)


class AskState(TypedDict):
    question: str
    answer: str
    log: Annotated[list, lambda left, right: left + right]


class QuestionState(TypedDict):
    question: str
    answer: str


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
    thread_id: str, ns: str = "", checkpoint_id: Optional[str] = None
) -> RunnableConfig:
    configurable: Dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ns}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


@pytest.fixture
def collection() -> Iterator[str]:
    name = f"LangGraphCheckpointsTest-{uuid.uuid4().hex}"
    yield name
    client = sync_client()
    client.recursive_delete(client.collection(name))


async def _assert_conformance(factory: Any) -> None:
    report = await validate(factory)
    assert report.passed_all_base(), report.results
    assert report.passed_all(), report.results
    passed = {
        name
        for name, result in report.results.items()
        if result.detected and result.passed
    }
    assert passed == {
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
async def test_conformance_with_sync_client(collection: str) -> None:
    @checkpointer_test(name="FirestoreCheckpointSaver on Firestore (sync client)")
    async def factory() -> AsyncIterator[FirestoreCheckpointSaver]:
        yield FirestoreCheckpointSaver(collection=collection, client=sync_client())

    await _assert_conformance(factory)


@pytest.mark.asyncio
async def test_conformance_with_async_client(collection: str) -> None:
    @checkpointer_test(name="FirestoreCheckpointSaver on Firestore (async client)")
    async def factory() -> AsyncIterator[FirestoreCheckpointSaver]:
        yield FirestoreCheckpointSaver(
            collection=collection, async_client=async_client()
        )

    await _assert_conformance(factory)


def test_values_over_one_mebibyte_round_trip(collection: str) -> None:
    saver = FirestoreCheckpointSaver(collection=collection, client=sync_client())
    big = b"x" * (5 * _MIB // 2)
    thread_id = uuid.uuid4().hex
    stored = saver.put(
        _config(thread_id), _checkpoint("cp-1", {"blob": big, "n": 1}), _metadata(), {}
    )
    saver.put_writes(stored, [("blob", big), ("n", 2)], "task-1")

    for config in (stored, _config(thread_id)):
        loaded = saver.get_tuple(config)
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == {"blob": big, "n": 1}
        assert loaded.pending_writes == [("task-1", "blob", big), ("task-1", "n", 2)]

    saver.delete_thread(thread_id)
    assert saver.get_tuple(_config(thread_id)) is None


def test_put_writes_keeps_the_first_value(collection: str) -> None:
    saver = FirestoreCheckpointSaver(collection=collection, client=sync_client())
    stored = saver.put(_config(uuid.uuid4().hex), _checkpoint("cp-1"), _metadata(), {})

    saver.put_writes(stored, [("a", 1), ("b", 2)], "task-1")
    saver.put_writes(stored, [("a", 9), ("b", 8), ("c", 7)], "task-1")
    # A database does not report every rejected create the same way, so the
    # retry is repeated to meet the different ways.
    for attempt in range(10):
        saver.put_writes(stored, [("a", attempt), ("b", 8), ("c", 6)], "task-1")
    saver.put_writes(stored, [(ERROR, "first")], "task-1")
    saver.put_writes(stored, [(ERROR, "second")], "task-1")

    loaded = saver.get_tuple(stored)
    assert loaded is not None
    writes = {channel: value for _, channel, value in loaded.pending_writes or []}
    assert writes == {"a": 1, "b": 2, "c": 7, ERROR: "second"}


def test_a_bytearray_and_empty_values_round_trip(collection: str) -> None:
    saver = FirestoreCheckpointSaver(collection=collection, client=sync_client())
    stored = saver.put(_config(uuid.uuid4().hex), _checkpoint("cp-1"), _metadata(), {})
    writes = [("raw", bytearray(b"abc")), ("empty", b""), ("nothing", None)]

    saver.put_writes(stored, writes, "task-1")

    loaded = saver.get_tuple(stored)
    assert loaded is not None
    assert loaded.pending_writes == [("task-1", *write) for write in writes]


def test_concurrent_writers_of_a_large_value_keep_one_whole_value(
    collection: str,
) -> None:
    # Each value takes two commits, so the commits of the two writers can
    # reach the database in any order.
    values = [bytes([65 + writer]) * (9 * _MIB) for writer in range(2)]
    reader = FirestoreCheckpointSaver(collection=collection, client=sync_client())
    stored = reader.put(_config(uuid.uuid4().hex), _checkpoint("cp-1"), _metadata(), {})

    def store(value: bytes) -> None:
        saver = FirestoreCheckpointSaver(collection=collection, client=sync_client())
        saver.put_writes(stored, [("blob", value)], "task-1")

    with ThreadPoolExecutor(max_workers=2) as pool:
        # Neither writer fails: the slower one finds the write stored.
        list(pool.map(store, values))

    for _ in range(2):
        loaded = reader.get_tuple(stored)
        assert loaded is not None
        ((task_id, channel, value),) = loaded.pending_writes or []
        assert (task_id, channel) == ("task-1", "blob")
        assert value in values


@pytest.mark.asyncio
async def test_async_client_large_values_and_write_retries(collection: str) -> None:
    saver = FirestoreCheckpointSaver(collection=collection, async_client=async_client())
    big = b"x" * (5 * _MIB // 2)
    thread_id = uuid.uuid4().hex
    stored = await saver.aput(
        _config(thread_id), _checkpoint("cp-1", {"blob": big}), _metadata(), {}
    )
    await saver.aput_writes(stored, [("blob", big), ("n", 1)], "task-1")
    await saver.aput_writes(stored, [("blob", b"other"), ("n", 2)], "task-1")

    loaded = await saver.aget_tuple(_config(thread_id))
    assert loaded is not None
    assert loaded.checkpoint["channel_values"] == {"blob": big}
    assert loaded.pending_writes == [("task-1", "blob", big), ("task-1", "n", 1)]

    await saver.adelete_thread(thread_id)
    assert await saver.aget_tuple(_config(thread_id)) is None


def test_threads_and_namespaces_need_no_documents(collection: str) -> None:
    client = sync_client()
    saver = FirestoreCheckpointSaver(collection=collection, client=client)
    thread_id = uuid.uuid4().hex
    saver.put(_config(thread_id, ""), _checkpoint("cp-a"), _metadata(), {})
    saver.put(_config(thread_id, "child:1"), _checkpoint("cp-b"), _metadata(), {})

    # No thread document was written, yet the thread and both namespaces list.
    assert not client.collection(collection).document(f"id_{thread_id}").get().exists
    listed = saver.list({"configurable": {"thread_id": thread_id}})
    assert sorted(item.checkpoint["id"] for item in listed) == ["cp-a", "cp-b"]
    assert sorted(item.checkpoint["id"] for item in saver.list(None)) == [
        "cp-a",
        "cp-b",
    ]

    saver.copy_thread(thread_id, thread_id + "-copy")
    assert (
        len(list(saver.list({"configurable": {"thread_id": thread_id + "-copy"}}))) == 2
    )

    saver.delete_thread(thread_id)
    saver.delete_thread(thread_id + "-copy")
    assert list(client.collection(collection).list_documents()) == []


def test_graph_interrupt_and_resume(collection: str) -> None:
    def ask(state: AskState) -> Dict[str, Any]:
        return {"answer": interrupt({"question": state["question"]}), "log": ["asked"]}

    builder = StateGraph(AskState)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    saver = FirestoreCheckpointSaver(collection=collection, client=sync_client())
    graph: Any = builder.compile(checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": uuid.uuid4().hex}}

    paused = graph.invoke({"question": "name?", "log": ["start"]}, config)
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume="bob"), config)
    assert resumed["answer"] == "bob"
    assert resumed["log"] == ["start", "asked"]
    assert len(list(graph.get_state_history(config))) >= 2


def test_delete_for_runs_and_prune_stay_inside_their_collection(
    collection: str,
) -> None:
    client = sync_client()
    saver = FirestoreCheckpointSaver(collection=collection, client=client)
    # A second saver in the same database, with the same thread and run IDs.
    nested = FirestoreCheckpointSaver(
        collection=f"{collection}/tenant/Nested", client=client
    )
    thread_id = uuid.uuid4().hex
    runs = {name: f"{thread_id}-{name}" for name in ("a", "b", "c")}
    for target in (saver, nested):
        parent: Optional[str] = None
        for checkpoint_id, run in (("cp-1", "a"), ("cp-2", "b"), ("cp-3", "c")):
            stored = target.put(
                _config(thread_id, "", parent),
                _checkpoint(checkpoint_id, {"n": checkpoint_id}),
                _metadata(run_id=runs[run]),
                {},
            )
            target.put_writes(stored, [("n", 1)], "task-1")
            parent = checkpoint_id

    def ids(target: FirestoreCheckpointSaver) -> list:
        return [item.checkpoint["id"] for item in target.list(_config(thread_id))]

    saver.delete_for_runs([runs["b"]])
    assert ids(saver) == ["cp-3", "cp-1"]
    latest = saver.get_tuple(_config(thread_id))
    assert latest is not None
    assert latest.parent_config is None
    assert ids(nested) == ["cp-3", "cp-2", "cp-1"]

    saver.prune([thread_id])
    assert ids(saver) == ["cp-3"]
    latest = saver.get_tuple(_config(thread_id))
    assert latest is not None
    assert latest.checkpoint["channel_values"] == {"n": "cp-3"}
    assert latest.pending_writes == [("task-1", "n", 1)]
    assert ids(nested) == ["cp-3", "cp-2", "cp-1"]


def test_prune_keeps_a_subgraph_call_that_waits_for_input(collection: str) -> None:
    def ask(state: QuestionState) -> Dict[str, Any]:
        return {"answer": interrupt({"question": state["question"]})}

    child = StateGraph(QuestionState)
    child.add_node("ask", ask)
    child.add_edge(START, "ask")
    child.add_edge("ask", END)
    parent = StateGraph(QuestionState)
    parent.add_node("child", child.compile())
    parent.add_edge(START, "child")
    parent.add_edge("child", END)
    saver = FirestoreCheckpointSaver(collection=collection, client=sync_client())
    graph: Any = parent.compile(checkpointer=saver)
    thread_id = uuid.uuid4().hex
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    graph.invoke({"question": "first?"}, config)
    assert graph.invoke(Command(resume="one"), config)["answer"] == "one"
    assert "__interrupt__" in graph.invoke({"question": "name?"}, config)
    before = list(saver.list(config))
    assert len({item.config["configurable"]["checkpoint_ns"] for item in before}) == 3

    saver.prune([thread_id])

    # One checkpoint for the parent graph and one for the paused call.
    after = list(saver.list(config))
    assert len(after) == 2
    assert len({item.config["configurable"]["checkpoint_ns"] for item in after}) == 2
    resumed = graph.invoke(Command(resume="bob"), config)
    assert resumed == {"question": "name?", "answer": "bob"}
