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
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Annotated, Any, Dict, Optional, TypedDict

import google.auth
import pytest
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import firestore  # type: ignore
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


def _backend_available() -> bool:
    """Whether there is an emulator, or credentials that name a project."""
    if os.environ.get("FIRESTORE_EMULATOR_HOST"):
        return True
    try:
        _, project = google.auth.default()
    except DefaultCredentialsError:
        return False
    return bool(project)


pytestmark = pytest.mark.skipif(
    not _backend_available(),
    reason="needs Firestore credentials or FIRESTORE_EMULATOR_HOST",
)


class AskState(TypedDict):
    question: str
    answer: str
    log: Annotated[list, lambda left, right: left + right]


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


def _metadata() -> CheckpointMetadata:
    return {"source": "loop", "step": 0, "parents": {}}


def _config(thread_id: str, ns: str = "") -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns}}


@pytest.fixture
def collection() -> Iterator[str]:
    name = f"LangGraphCheckpointsTest-{uuid.uuid4().hex}"
    yield name
    client = firestore.Client()
    client.recursive_delete(client.collection(name))


async def _assert_conformance(factory: Any) -> None:
    report = await validate(factory)
    assert report.passed_all_base(), report.results
    assert report.passed_all(), report.results
    assert report.results["copy_thread"].passed


@pytest.mark.asyncio
async def test_conformance_with_sync_client(collection: str) -> None:
    @checkpointer_test(name="FirestoreCheckpointSaver on Firestore (sync client)")
    async def factory() -> AsyncIterator[FirestoreCheckpointSaver]:
        yield FirestoreCheckpointSaver(collection=collection, client=firestore.Client())

    await _assert_conformance(factory)


@pytest.mark.asyncio
async def test_conformance_with_async_client(collection: str) -> None:
    @checkpointer_test(name="FirestoreCheckpointSaver on Firestore (async client)")
    async def factory() -> AsyncIterator[FirestoreCheckpointSaver]:
        yield FirestoreCheckpointSaver(
            collection=collection, async_client=firestore.AsyncClient()
        )

    await _assert_conformance(factory)


def test_values_over_one_mebibyte_round_trip(collection: str) -> None:
    saver = FirestoreCheckpointSaver(collection=collection, client=firestore.Client())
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
    saver = FirestoreCheckpointSaver(collection=collection, client=firestore.Client())
    stored = saver.put(_config(uuid.uuid4().hex), _checkpoint("cp-1"), _metadata(), {})

    saver.put_writes(stored, [("a", 1), ("b", 2)], "task-1")
    saver.put_writes(stored, [("a", 9), ("b", 8), ("c", 7)], "task-1")
    saver.put_writes(stored, [(ERROR, "first")], "task-1")
    saver.put_writes(stored, [(ERROR, "second")], "task-1")

    loaded = saver.get_tuple(stored)
    assert loaded is not None
    writes = {channel: value for _, channel, value in loaded.pending_writes or []}
    assert writes == {"a": 1, "b": 2, "c": 7, ERROR: "second"}


@pytest.mark.asyncio
async def test_async_client_large_values_and_write_retries(collection: str) -> None:
    saver = FirestoreCheckpointSaver(
        collection=collection, async_client=firestore.AsyncClient()
    )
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
    client = firestore.Client()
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
    saver = FirestoreCheckpointSaver(collection=collection, client=firestore.Client())
    graph: Any = builder.compile(checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": uuid.uuid4().hex}}

    paused = graph.invoke({"question": "name?", "log": ["start"]}, config)
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume="bob"), config)
    assert resumed["answer"] == "bob"
    assert resumed["log"] == ["start", "asked"]
    assert len(list(graph.get_state_history(config))) >= 2
