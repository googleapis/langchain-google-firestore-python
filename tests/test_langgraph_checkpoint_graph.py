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
from langchain_google_firestore.langgraph_checkpoint_utils import (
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


class EagerDeltaState(TypedDict):
    """Stores its DeltaChannel value in full on every update."""

    messages: Annotated[list, DeltaChannel(_extend, snapshot_frequency=1)]


def _fan_out(state: FanOutState) -> List[Send]:
    return [Send("worker", {"item": item}) for item in state["items"]]


def _thread(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _run(thread_id: str, run_id: str) -> RunnableConfig:
    """A config that tags the checkpoints of one invocation with a run ID."""
    return {"configurable": {"thread_id": thread_id}, "metadata": {"run_id": run_id}}


def _namespaces(store: FakeFirestore) -> set:
    return {path[3] for path in store.docs}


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


def _delta_graph(saver: FirestoreCheckpointSaver, state: Any = DeltaState) -> Any:
    builder = StateGraph(state)
    builder.add_node("agent", lambda state: {"messages": ["ai"]})
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(checkpointer=saver)


def _asking_subgraph_parent(saver: FirestoreCheckpointSaver) -> Any:
    """A graph whose only node is a subgraph that interrupts to ask a question."""

    def ask(state: AskState) -> Dict[str, Any]:
        return {"answer": interrupt({"question": state["question"]})}

    child = StateGraph(AskState)
    child.add_node("ask", ask)
    child.add_edge(START, "ask")
    child.add_edge("ask", END)

    parent = StateGraph(AskState)
    parent.add_node("child", child.compile())
    parent.add_edge(START, "child")
    parent.add_edge("child", END)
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
    _, saver = _sync_saver()
    graph = _delta_graph(saver)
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


# ---------------------------------------------------------------------------
# prune
# ---------------------------------------------------------------------------


def test_pruned_thread_keeps_its_state_and_keeps_running() -> None:
    store, saver = _sync_saver()
    graph = _chat_graph(saver)
    config = _thread("chat")
    result: Dict[str, Any] = {}
    for turn in range(3):
        result = graph.invoke({"messages": [f"user{turn}"]}, config)
    before = graph.get_state(config)

    saver.prune(["chat"])

    after = graph.get_state(config)
    assert after.values == before.values == result
    assert after.config == before.config
    assert after.next == before.next
    assert after.parent_config is None
    assert len(list(graph.get_state_history(config))) == 1
    assert len(store.docs) == 1

    result = graph.invoke({"messages": ["user3"]}, config)
    assert len(result["messages"]) == 12
    assert result["turns"] == 4


def test_prune_removes_finished_subgraph_calls() -> None:
    store, saver = _sync_saver()
    graph = _subgraph_parent(saver)
    config = _thread("fan-out")
    first = graph.invoke({"items": list(range(20))}, config)
    assert len(_namespaces(store)) == 21

    saver.prune(["fan-out"])

    assert len(store.docs) == 1
    assert graph.get_state(config).values == first
    second = graph.invoke({"items": [100, 200]}, config)
    assert sorted(second["results"]) == sorted(first["results"] + [200, 400])


def test_prune_keeps_a_subgraph_call_that_waits_for_input() -> None:
    store, saver = _sync_saver()
    graph = _asking_subgraph_parent(saver)
    config = _thread("ask")
    graph.invoke({"question": "first?"}, config)
    assert graph.invoke(Command(resume="one"), config)["answer"] == "one"
    paused = graph.invoke({"question": "name?"}, config)
    assert "__interrupt__" in paused
    assert len(_namespaces(store)) == 3  # the parent graph and two subgraph calls

    saver.prune(["ask"])

    # The finished call is gone; the paused one keeps its latest checkpoint.
    assert len(_namespaces(store)) == 2
    assert len([path for path in store.docs if len(path) == 6]) == 2
    assert graph.get_state(config).next == ("child",)
    resumed = graph.invoke(Command(resume="bob"), config)
    assert resumed == {"question": "name?", "answer": "bob"}


@pytest.mark.parametrize("state", [DeltaState, EagerDeltaState])
def test_prune_refuses_a_graph_with_a_delta_channel(state: Any) -> None:
    store, saver = _sync_saver()
    graph = _delta_graph(saver, state)
    config = _thread("delta")
    for turn in range(3):
        graph.invoke({"messages": [f"u{turn}"]}, config)
    expected = [message for turn in range(3) for message in (f"u{turn}", "ai")]
    # The latest checkpoint of one graph has to be rebuilt from older ones; the
    # latest checkpoint of the other holds the value in full.
    rebuilt = "counters_since_delta_snapshot" in graph.get_state(config).metadata
    assert rebuilt == (state is DeltaState)
    stored = dict(store.docs)

    with pytest.raises(NotImplementedError, match="DeltaChannel: delta"):
        saver.prune(["delta"])

    assert store.docs == stored
    assert graph.get_state(config).values["messages"] == expected


@pytest.mark.asyncio
async def test_async_prune_and_delete_for_runs() -> None:
    store = FakeFirestore()
    saver = FirestoreCheckpointSaver(
        async_client=FakeAsyncClient(store)  # type: ignore[arg-type]
    )
    graph = _chat_graph(saver)
    results = [
        await graph.ainvoke({"messages": [f"user{turn}"]}, _run("async", f"run-{turn}"))
        for turn in range(3)
    ]
    config = _thread("async")

    await saver.adelete_for_runs(["run-2"])
    assert (await graph.aget_state(config)).values == results[1]

    await saver.aprune(["async"])
    assert len(store.docs) == 1
    assert (await graph.aget_state(config)).values == results[1]


# ---------------------------------------------------------------------------
# delete_for_runs
# ---------------------------------------------------------------------------


def test_delete_for_runs_rolls_a_thread_back() -> None:
    _, saver = _sync_saver()
    graph = _chat_graph(saver)
    config = _thread("chat")
    results = [
        graph.invoke({"messages": [f"user{turn}"]}, _run("chat", f"run-{turn}"))
        for turn in range(3)
    ]

    saver.delete_for_runs(["run-2"])

    assert graph.get_state(config).values == results[1]
    history = list(graph.get_state_history(config))
    assert {state.metadata["run_id"] for state in history} == {"run-0", "run-1"}

    again = graph.invoke({"messages": ["user2-again"]}, _run("chat", "run-3"))
    assert again["messages"][:6] == results[1]["messages"]
    assert again["messages"][6] == "user2-again"
    assert again["turns"] == 3

    # A run in the middle of the thread can go too: the latest checkpoint
    # holds the whole state, so it does not depend on that run's checkpoints.
    saver.delete_for_runs(["run-1"])
    assert graph.get_state(config).values == again
    history = list(graph.get_state_history(config))
    assert {state.metadata["run_id"] for state in history} == {"run-0", "run-3"}


def test_delete_for_runs_removes_the_subgraph_calls_of_a_run() -> None:
    store, saver = _sync_saver()
    graph = _subgraph_parent(saver)
    config = _thread("fan-out")
    first = graph.invoke({"items": list(range(5))}, _run("fan-out", "run-0"))
    kept = dict(store.docs)
    graph.invoke({"items": list(range(5, 10))}, _run("fan-out", "run-1"))
    assert len(_namespaces(store)) == 11  # the parent graph and ten subgraph calls

    saver.delete_for_runs(["run-1"])

    assert store.docs == kept
    assert graph.get_state(config).values == first


def test_delete_for_runs_on_a_graph_with_a_delta_channel() -> None:
    store, saver = _sync_saver()
    graph = _delta_graph(saver)
    config = _thread("delta")
    for turn in range(3):
        graph.invoke({"messages": [f"u{turn}"]}, _run("delta", f"run-{turn}"))
    expected = [message for turn in range(3) for message in (f"u{turn}", "ai")]
    stored = dict(store.docs)

    # The latest checkpoint is rebuilt from the checkpoints of every run.
    with pytest.raises(NotImplementedError, match="DeltaChannel from: delta"):
        saver.delete_for_runs(["run-1"])
    assert store.docs == stored
    assert graph.get_state(config).values["messages"] == expected

    saver.delete_for_runs(["run-2"])
    assert graph.get_state(config).values["messages"] == expected[:4]
    result = graph.invoke({"messages": ["u-again"]}, _run("delta", "run-3"))
    assert result["messages"] == expected[:4] + ["u-again", "ai"]
