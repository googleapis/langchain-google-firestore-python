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

"""Runs FirestoreStore against Firestore itself.

These tests use the real Firestore client, either against a database (with
application default credentials) or against the emulator (with
FIRESTORE_EMULATOR_HOST set). They are skipped when neither is available.
LANGCHAIN_FIRESTORE_TEST_DATABASE selects a database other than the default one.

Against a database, the tests that pass a `query` need the vector index that
the data model guide describes, with 8 dimensions, on the collection
`LangGraphStoreTest-py{version}Vectors`, for example
`LangGraphStoreTest-py311Vectors`. The emulator needs no index.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from typing import Any, Dict, List, Tuple, TypedDict

import pytest
from firestore_backend import async_client, backend_available, sync_client
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore, GetOp, PutOp, SearchOp
from letter_embeddings import cosine, letter_index

from langchain_google_firestore import FirestoreStore
from langchain_google_firestore.langgraph_store import (
    NAMESPACE_PAGE_SIZE,
    SCAN_PAGE_SIZE,
)

pytestmark = pytest.mark.skipif(
    not backend_available(),
    reason="needs Firestore credentials or FIRESTORE_EMULATOR_HOST",
)


class ChatState(TypedDict):
    user: str
    message: str
    recalled: List[str]


def _clear(name: str) -> None:
    client = sync_client()
    client.recursive_delete(client.collection(name))
    client.recursive_delete(client.collection(name + "Vectors"))


@pytest.fixture
def collection() -> Iterator[str]:
    """A collection that is empty before the test and again after it.

    A vector index belongs to one collection ID, so the name cannot be random.
    It carries the Python version, so that test runs on different versions can
    share a database.
    """
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    name = f"LangGraphStoreTest-py{version}"
    _clear(name)
    yield name
    _clear(name)


def _ids(client: Any, collection: str) -> List[str]:
    return sorted(snapshot.id for snapshot in client.collection(collection).stream())


def _keys(items: Any) -> List[str]:
    return [item.key for item in items]


def test_items_round_trip_with_awkward_names_and_values(collection: str) -> None:
    store = FirestoreStore(collection, client=sync_client())
    addresses: List[Tuple[Tuple[str, ...], str]] = [
        (("a",), "_b"),
        (("a_",), "b"),
        (("a$b",), "k"),
        (("a!b",), "k"),
        (("a",), "b!k"),
        (("__a",), "b__"),
        (("n",), "a/b"),
        (("n",), "a.b"),
        (("n",), ""),
        (("n",), "%"),
        (("n",), "é 漢"),
        (("n s",), "k"),
        (("n\n",), "k"),
        (("n",), "k" * 2000),
    ]
    values: List[Dict[str, Any]] = [
        {"text": "plain", "n": 1, "ratio": 1.5, "flag": True, "none": None},
        {"list": [1, {"inner": [2, 3]}], "map": {"empty": {}}},
        {"grid": [[1, 2], [3, 4]]},
        {"": "an empty key"},
        {"__reserved__": 1},
        {"big": 2**70},
    ]
    for i, (namespace, key) in enumerate(addresses):
        store.put(namespace, key, values[i % len(values)])

    for i, (namespace, key) in enumerate(addresses):
        item = store.get(namespace, key)
        assert item is not None
        assert (item.namespace, item.key) == (namespace, key)
        assert item.value == values[i % len(values)]
        assert item.created_at <= item.updated_at
    assert len(store.search((), limit=100)) == len(addresses)

    first = store.get(("a",), "_b")
    store.put(("a",), "_b", {"text": "again"})
    second = store.get(("a",), "_b")
    assert first is not None and second is not None
    assert second.created_at == first.created_at
    assert second.updated_at > first.updated_at
    store.delete(("a",), "_b")
    assert store.get(("a",), "_b") is None


def test_search_by_prefix_filter_and_page(collection: str) -> None:
    store = FirestoreStore(collection, client=sync_client())
    namespaces: List[Tuple[str, ...]] = [
        ("a",),
        ("a", "b"),
        ("a", "b", "c"),
        ("ab",),
        ("a b",),
        ("a-b",),
        ("a_",),
        ("a%",),
        ("b",),
    ]
    for namespace in namespaces:
        store.put(namespace, "k", {"depth": len(namespace)})

    def found(prefix: Tuple[str, ...], **kwargs: Any) -> List[Tuple[str, ...]]:
        return [item.namespace for item in store.search(prefix, limit=100, **kwargs)]

    assert found(("a",)) == [("a",), ("a", "b"), ("a", "b", "c")]
    assert found(("a", "b")) == [("a", "b"), ("a", "b", "c")]
    assert found(("a_",)) == [("a_",)]
    assert found(("a%",)) == [("a%",)]
    assert sorted(found(())) == sorted(namespaces)
    assert found(("a",), filter={"depth": {"$gte": 2}}) == [("a", "b"), ("a", "b", "c")]

    count = 2 * SCAN_PAGE_SIZE + 7
    store.batch(
        [PutOp(("page",), f"k{i:04d}", {"even": i % 2 == 0}) for i in range(count)]
    )
    keys = [f"k{i:04d}" for i in range(count)]
    paged: List[str] = []
    for offset in range(0, count, 60):
        paged += _keys(store.search(("page",), limit=60, offset=offset))
    assert paged == keys
    evens = [key for i, key in enumerate(keys) if i % 2 == 0]
    paged = []
    for offset in range(0, len(evens), 45):
        paged += _keys(
            store.search(("page",), filter={"even": True}, limit=45, offset=offset)
        )
    assert paged == evens


def test_semantic_search(collection: str) -> None:
    client = sync_client()
    store = FirestoreStore(
        collection, client=client, index=letter_index(["title", "chunks[*]"])
    )
    store.put(("docs", "u1"), "a", {"title": "aaab", "chunks": []})
    store.put(("docs", "u1"), "b", {"title": "bbb", "chunks": ["ccc", "ddd"]})
    store.put(("docs", "u2"), "c", {"title": "aa", "chunks": []})
    store.put(("docs2",), "d", {"title": "aaa", "chunks": []})
    store.put(("docs", "u1"), "hidden", {"title": "aaa"}, index=False)

    results = store.search(("docs",), query="aaa")
    assert [(item.namespace, item.key) for item in results] == [
        (("docs", "u2"), "c"),
        (("docs", "u1"), "a"),
        (("docs", "u1"), "b"),
    ]
    assert [item.score for item in results] == pytest.approx(
        [1.0, cosine("aaab", "aaa"), 0.0], abs=1e-6
    )
    # An item is scored by its nearest text.
    assert store.search(("docs",), query="ddd")[0].key == "b"
    assert store.search(("docs",), query="ddd")[0].score == pytest.approx(1.0, abs=1e-6)
    assert _keys(store.search((), query="aaa", limit=2)) in (["c", "d"], ["d", "c"])
    assert _keys(store.search(("docs", "u1"), query="aaa", limit=1, offset=1)) == ["b"]

    # Overwriting with fewer texts, and deleting, leave no vector behind.
    vectors = collection + "Vectors"
    assert len(_ids(client, vectors)) == 6
    store.put(("docs", "u1"), "b", {"title": "eee", "chunks": []})
    assert store.search(("docs",), query="ddd")[0].score == pytest.approx(0.0, abs=1e-6)
    store.delete(("docs", "u1"), "a")
    assert _ids(client, vectors) == [
        "$docs$u1!b!0000",
        "$docs$u2!c!0000",
        "$docs2!d!0000",
    ]

    # A filter reaches past the nearest items.
    puts = [
        PutOp(("many",), f"skip{i:02d}", {"title": "aaaa", "kind": "skip"})
        for i in range(30)
    ]
    puts += [
        PutOp(("many",), f"keep{i:02d}", {"title": "aaab", "kind": "keep"})
        for i in range(5)
    ]
    store.batch(puts)
    kept = store.search(("many",), query="aaaa", filter={"kind": "keep"}, limit=5)
    assert sorted(_keys(kept)) == [f"keep{i:02d}" for i in range(5)]


def test_list_namespaces(collection: str) -> None:
    store = FirestoreStore(collection, client=sync_client())
    per_namespace = NAMESPACE_PAGE_SIZE + 10
    for name in ("a", "b"):
        store.batch([PutOp((name, "x"), f"k{i:04d}", {}) for i in range(per_namespace)])
    for namespace in (("a", "y", "z"), ("c",), ("users", "1"), ("users", "2", "f")):
        store.put(namespace, "k", {})

    everything = [
        ("a", "x"),
        ("a", "y", "z"),
        ("b", "x"),
        ("c",),
        ("users", "1"),
        ("users", "2", "f"),
    ]
    assert store.list_namespaces() == everything
    assert store.list_namespaces(prefix=("a",)) == [("a", "x"), ("a", "y", "z")]
    assert store.list_namespaces(suffix=("x",)) == [("a", "x"), ("b", "x")]
    assert store.list_namespaces(prefix=("*", "x")) == [("a", "x"), ("b", "x")]
    assert store.list_namespaces(max_depth=1) == [("a",), ("b",), ("c",), ("users",)]
    assert store.list_namespaces(limit=2, offset=1) == everything[1:3]
    store.delete(("c",), "k")
    assert ("c",) not in store.list_namespaces()


def test_batch_and_ttl(collection: str) -> None:
    client = sync_client()
    store = FirestoreStore(
        collection, client=client, index=letter_index(), ttl={"omit_expired": True}
    )
    store.put(("n",), "k", {"text": "aaa", "v": "old"})
    results = store.batch(
        [
            PutOp(("n",), "k", {"text": "bbb", "v": "new"}),
            GetOp(("n",), "k"),
            SearchOp(("n",)),
            GetOp(("n",), "missing"),
        ]
    )
    assert results[0] is None and results[3] is None
    assert results[1].value["v"] == "old"  # type: ignore[union-attr]
    assert [item.value["v"] for item in results[2]] == ["old"]  # type: ignore[union-attr]
    stored = store.get(("n",), "k")
    assert stored is not None and stored.value["v"] == "new"

    # 0.02 minutes is 1.2 seconds.
    store.put(("n",), "brief", {"text": "ccc"}, ttl=0.02)
    store.put(("n",), "kept", {"text": "ddd"}, ttl=60)
    assert store.get(("n",), "brief", refresh_ttl=False) is not None
    time.sleep(1.5)
    assert store.get(("n",), "brief") is None
    assert _keys(store.search(("n",))) == ["k", "kept"]
    assert sorted(_keys(store.search(("n",), query="ccc"))) == ["k", "kept"]

    before = client.collection(collection).document("$n!kept").get().get("expires_at")
    store.get(("n",), "kept")
    after = client.collection(collection).document("$n!kept").get().get("expires_at")
    vector = client.collection(collection + "Vectors").document("$n!kept!0000").get()
    assert after > before and vector.get("expires_at") == after

    assert store.sweep_ttl() == 1
    assert _ids(client, collection) == ["$n!k", "$n!kept"]
    assert _ids(client, collection + "Vectors") == ["$n!k!0000", "$n!kept!0000"]


@pytest.mark.asyncio
async def test_async_client(collection: str) -> None:
    client = async_client()
    store = FirestoreStore(collection, async_client=client, index=letter_index())
    await store.aput(("docs", "u1"), "a", {"text": "aaab", "n": 1}, ttl=60)
    await store.aput(("docs", "u1"), "b", {"text": "bbb", "n": 2})
    await store.aput(("docs", "u2"), "c", {"text": "aa", "grid": [[1]]})
    await store.abatch(
        [PutOp(("page",), f"k{i:04d}", {}) for i in range(SCAN_PAGE_SIZE + 5)]
    )

    item = await store.aget(("docs", "u2"), "c")
    assert item is not None and item.value == {"text": "aa", "grid": [[1]]}
    assert _keys(await store.asearch(("docs",), query="aaa")) == ["c", "a", "b"]
    assert _keys(await store.asearch(("docs",), filter={"n": {"$gt": 1}})) == ["b"]
    # A filter that every item passes still reads the namespace page by page.
    everything = await store.asearch(("page",), filter={"absent": None}, limit=500)
    assert len(everything) == SCAN_PAGE_SIZE + 5
    assert await store.alist_namespaces(max_depth=1) == [("docs",), ("page",)]
    assert await store.alist_namespaces(prefix=("docs",)) == [
        ("docs", "u1"),
        ("docs", "u2"),
    ]

    await store.aput(("docs", "u1"), "a", {"text": "ccc"}, index=False)
    await store.adelete(("docs", "u1"), "b")
    assert _keys(await store.asearch(("docs",), query="aaa")) == ["c"]
    assert await store.asweep_ttl() == 0
    vectors = client.collection(collection + "Vectors")
    assert sorted([snap.id async for snap in vectors.stream()]) == ["$docs$u2!c!0000"]


def test_graph_shares_memories_across_threads(collection: str) -> None:
    def chat(state: ChatState, *, store: BaseStore) -> Dict[str, Any]:
        namespace = ("memories", state["user"])
        recalled = store.search(namespace, query=state["message"], limit=2)
        store.put(namespace, state["message"], {"text": state["message"]})
        return {"recalled": [item.value["text"] for item in recalled]}

    client = sync_client()
    builder = StateGraph(ChatState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    graph: Any = builder.compile(
        checkpointer=InMemorySaver(),
        store=FirestoreStore(collection, client=client, index=letter_index()),
    )

    def say(thread_id: str, user: str, message: str) -> List[str]:
        config = {"configurable": {"thread_id": thread_id}}
        return graph.invoke({"user": user, "message": message}, config)["recalled"]

    assert say("t1", "ada", "aaab") == []
    assert say("t2", "ada", "bbb") == ["aaab"]
    assert say("t3", "ada", "aaa") == ["aaab", "bbb"]
    assert say("t4", "bob", "aaa") == []
