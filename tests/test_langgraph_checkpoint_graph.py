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

"""Runs real LangGraph graphs on FirestoreCheckpointSaver.

The backend is the in-memory fake, so these tests cover how LangGraph drives
the checkpointer, not how Firestore itself behaves.
"""

from __future__ import annotations

import collections
import operator
from typing import Annotated, Any, Dict, List, Sequence, TypedDict

import pytest
from fake_firestore import (
    MAX_DOCUMENT_BYTES,
    FakeAsyncClient,
    FakeClient,
    FakeFirestore,
)
from langchain_core.runnables import RunnableConfig
from langgraph.channels import DeltaChannel
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from langchain_google_firestore import FirestoreCheckpointSaver
from langchain_google_firestore.langgraph_checkpoint import (
    CHECKPOINTS_COLLECTION,
    WRITES_COLLECTION,
)


class ChatState(TypedDict):
    messages: Annotated[list, operator.add]
    turns: int


class AskState(TypedDict):
    question: str
    answer: str


class ItemState(TypedDict):
    item: int
    results: Annotated[list, operator.add]


class FanOutState(TypedDict):
    items: list
    results: Annotated[list, operator.add]


def _extend(state: list, writes: Sequence[list]) -> list:
    merged = list(state)
    for write in writes:
        merged.extend(write)
    return merged


class DeltaState(TypedDict):
    messages: Annotated[list, DeltaChannel(_extend)]


def _fan_out(state: FanOutState) -> List[Send]:
    return [Send("worker", {"item": item}) for item in state["items"]]


def _thread(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _sync_saver() -> tuple[FakeFirestore, FirestoreCheckpointSaver]:
    store = FakeFirestore()
    saver = FirestoreCheckpointSaver(client=FakeClient(store))  # type: ignore[arg-type]
    return store, saver


def _chat_graph(saver: FirestoreCheckpointSaver, payload: int = 200) -> Any:
    def agent(state: ChatState) -> Dict[str, Any]:
        return {"messages": ["ai:" + "x" * payload], "turns": state.get("turns", 0) + 1}

    def tool(state: ChatState) -> Dict[str, Any]:
        return {"messages": ["tool:" + "y" * payload]}

    builder = StateGraph(ChatState)
    builder.add_node("agent", agent)
    builder.add_node("tool", tool)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "tool")
    builder.add_edge("tool", END)
    return builder.compile(checkpointer=saver)


def _subgraph_parent(saver: FirestoreCheckpointSaver) -> Any:
    child = StateGraph(ItemState)
    child.add_node("work", lambda state: {"results": [state["item"] * 2]})
    child.add_edge(START, "work")
    child.add_edge("work", END)

    parent = StateGraph(FanOutState)
    parent.add_node("worker", child.compile())
    parent.add_conditional_edges(START, _fan_out, ["worker"])
    parent.add_edge("worker", END)
    return parent.compile(checkpointer=saver)


def _write_counts(store: FakeFirestore) -> collections.Counter:
    """How many times each document was written."""
    return collections.Counter(path for commit in store.commit_log for path in commit)


def test_state_accumulates_across_turns() -> None:
    store, saver = _sync_saver()
    graph = _chat_graph(saver)
    config = _thread("chat")
    result: Dict[str, Any] = {}
    for turn in range(3):
        result = graph.invoke({"messages": [f"user{turn}"]}, config)

    assert len(result["messages"]) == 9
    assert result["turns"] == 3
    assert graph.get_state(config).values == result

    checkpoints = [path for path in store.docs if len(path) == 6]
    assert len(list(graph.get_state_history(config))) == len(checkpoints)
    assert len(list(graph.get_state_history(config, limit=2))) == 2

    # Only checkpoints and their pending writes are stored, each written once.
    assert {len(path) for path in store.docs} == {6, 8}
    assert set(store.writes) == {CHECKPOINTS_COLLECTION, WRITES_COLLECTION}
    assert set(_write_counts(store).values()) == {1}


def test_interrupt_and_resume() -> None:
    def ask(state: AskState) -> Dict[str, Any]:
        return {"answer": interrupt({"question": state["question"]})}

    builder = StateGraph(AskState)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    _, saver = _sync_saver()
    graph: Any = builder.compile(checkpointer=saver)
    config = _thread("ask")

    paused = graph.invoke({"question": "name?"}, config)
    assert "__interrupt__" in paused
    assert graph.get_state(config).next == ("ask",)

    resumed = graph.invoke(Command(resume="bob"), config)
    assert resumed["answer"] == "bob"
    assert graph.get_state(config).next == ()


def test_subgraphs_use_their_own_namespaces() -> None:
    store, saver = _sync_saver()
    graph = _subgraph_parent(saver)
    config = _thread("fan-out")

    result = graph.invoke({"items": list(range(20))}, config)
    assert sorted(result["results"]) == [item * 2 for item in range(20)]

    namespaces = {path[3] for path in store.docs}
    assert len(namespaces) == 21  # the parent graph and one per subgraph call
    # Parallel branches never write the same document.
    assert set(_write_counts(store).values()) == {1}

    saver.delete_thread("fan-out")
    assert not store.docs


def test_fork_keeps_the_original_branch() -> None:
    _, saver = _sync_saver()
    graph = _chat_graph(saver)
    config = _thread("fork")
    graph.invoke({"messages": ["u0"]}, config)
    graph.invoke({"messages": ["u1"]}, config)

    history = list(graph.get_state_history(config))
    latest = history[0]
    first_turn_end = next(
        state
        for state in history
        if not state.next and len(state.values["messages"]) == 3
    )
    fork_config = graph.update_state(first_turn_end.config, {"messages": ["forked"]})
    graph.invoke({"messages": ["u-fork"]}, fork_config)

    assert len(graph.get_state(latest.config).values["messages"]) == 6
    forked = graph.get_state(config).values["messages"]
    assert forked[:5] == [
        "u0",
        "ai:" + "x" * 200,
        "tool:" + "y" * 200,
        "forked",
        "u-fork",
    ]
    assert len(forked) == 7


@pytest.mark.asyncio
async def test_async_graph() -> None:
    saver = FirestoreCheckpointSaver(
        async_client=FakeAsyncClient()  # type: ignore[arg-type]
    )
    graph = _chat_graph(saver)
    config = _thread("async")
    await graph.ainvoke({"messages": ["u0"]}, config)
    result = await graph.ainvoke({"messages": ["u1"]}, config)
    assert len(result["messages"]) == 6
    state = await graph.aget_state(config)
    assert state.values == result
    history = [item async for item in graph.aget_state_history(config, limit=3)]
    assert len(history) == 3


def test_delta_channel_state_survives_copy_thread() -> None:
    builder = StateGraph(DeltaState)
    builder.add_node("agent", lambda state: {"messages": ["ai"]})
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    _, saver = _sync_saver()
    graph = builder.compile(checkpointer=saver)
    config = _thread("delta")
    for turn in range(5):
        graph.invoke({"messages": [f"u{turn}"]}, config)
    expected = [message for turn in range(5) for message in (f"u{turn}", "ai")]
    assert graph.get_state(config).values["messages"] == expected

    saver.copy_thread("delta", "delta-copy")
    copy_config = _thread("delta-copy")
    assert graph.get_state(copy_config).values["messages"] == expected
    result = graph.invoke({"messages": ["u-copy"]}, copy_config)
    assert result["messages"] == expected + ["u-copy", "ai"]
    assert graph.get_state(config).values["messages"] == expected


def test_state_larger_than_one_document() -> None:
    store, saver = _sync_saver()
    graph = _chat_graph(saver, payload=40_000)
    config = _thread("large")
    result: Dict[str, Any] = {}
    for _ in range(12):
        result = graph.invoke({"messages": ["u" * 40_000]}, config)

    assert len(result["messages"]) == 36
    sizes = [
        data["checkpoint_size"] for path, data in store.docs.items() if len(path) == 6
    ]
    assert max(sizes) > MAX_DOCUMENT_BYTES
    assert graph.get_state(config).values == result
    assert len(list(graph.get_state_history(config, limit=2))) == 2
