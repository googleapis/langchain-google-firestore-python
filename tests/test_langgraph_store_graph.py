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

"""Runs real LangGraph graphs that use FirestoreStore as their store.

The backend is the in-memory fake, so these tests cover how a graph reaches
the store, not how Firestore itself behaves.
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict

import pytest
from fake_firestore import FakeAsyncClient, FakeClient, FakeFirestore
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from letter_embeddings import letter_index

from langchain_google_firestore import FirestoreCheckpointSaver, FirestoreStore
from langchain_google_firestore.langgraph_store import DEFAULT_COLLECTION


class ChatState(TypedDict):
    user: str
    message: str
    recalled: List[str]


def _thread(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def test_memories_are_shared_across_threads_and_kept_apart_by_namespace() -> None:
    def chat(state: ChatState, *, store: BaseStore) -> Dict[str, Any]:
        """Recall what this user said before, then remember the new message."""
        namespace = ("memories", state["user"])
        recalled = store.search(namespace, query=state["message"], limit=2)
        store.put(namespace, state["message"], {"text": state["message"]})
        return {"recalled": [item.value["text"] for item in recalled]}

    backend = FakeFirestore()
    client: Any = FakeClient(backend)
    builder = StateGraph(ChatState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    graph: Any = builder.compile(
        checkpointer=FirestoreCheckpointSaver(client=client),
        store=FirestoreStore(client=client, index=letter_index()),
    )

    def say(thread_id: str, user: str, message: str) -> List[str]:
        state = {"user": user, "message": message}
        return graph.invoke(state, _thread(thread_id))["recalled"]

    assert say("t1", "ada", "aaab") == []
    assert say("t1", "ada", "bbb") == ["aaab"]
    # Another thread of the same user recalls both, nearest first.
    assert say("t2", "ada", "aaa") == ["aaab", "bbb"]
    assert say("t2", "ada", "bb") == ["bbb", "aaab"]
    # Another user starts with nothing.
    assert say("t3", "bob", "aaa") == []

    # The store and the checkpointer keep to their own collections.
    stored = sorted(path[1] for path in backend.docs if path[0] == DEFAULT_COLLECTION)
    assert stored == [
        "$memories$ada!aaa",
        "$memories$ada!aaab",
        "$memories$ada!bb",
        "$memories$ada!bbb",
        "$memories$bob!aaa",
    ]
    assert graph.get_state(_thread("t2")).values["recalled"] == ["bbb", "aaab"]


@pytest.mark.asyncio
async def test_async_graph_reaches_the_store() -> None:
    # The store is passed to the node. `get_store()` is not used here because
    # LangGraph cannot provide it to async nodes before Python 3.11.
    async def chat(state: ChatState, *, store: BaseStore) -> Dict[str, Any]:
        namespace = ("memories", state["user"])
        recalled = await store.asearch(namespace, filter={"kind": "fact"})
        await store.aput(namespace, state["message"], {"kind": "fact"})
        return {"recalled": [item.key for item in recalled]}

    builder = StateGraph(ChatState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    store = FirestoreStore(async_client=FakeAsyncClient())  # type: ignore[arg-type]
    graph: Any = builder.compile(store=store)

    first = await graph.ainvoke({"user": "ada", "message": "one"})
    second = await graph.ainvoke({"user": "ada", "message": "two"})
    third = await graph.ainvoke({"user": "ada", "message": "three"})
    assert first["recalled"] == []
    assert second["recalled"] == ["one"]
    assert third["recalled"] == ["one", "two"]
    assert await store.alist_namespaces() == [("memories", "ada")]
