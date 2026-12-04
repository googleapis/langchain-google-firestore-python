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

"""Unit tests for FirestoreStore against the in-memory fake.

Each behaviour test runs twice, once through the synchronous methods and once
through the asynchronous ones.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import pytest
from fake_firestore import (
    MAX_DOCUMENT_BYTES,
    FakeAsyncClient,
    FakeClient,
    FakeFirestore,
)
from google.api_core.exceptions import InvalidArgument
from google.cloud.firestore_v1.vector import Vector  # type: ignore
from langgraph.store.base import (
    GetOp,
    InvalidNamespaceError,
    Item,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    SearchItem,
    SearchOp,
)
from letter_embeddings import LetterEmbeddings, cosine, letter_index

import langchain_google_firestore
from langchain_google_firestore import FirestoreStore, langgraph_store
from langchain_google_firestore.langgraph_store import (
    DEFAULT_COLLECTION,
    MAX_NEAREST_NEIGHBORS,
    NAMESPACE_PAGE_SIZE,
    SCAN_PAGE_SIZE,
    USER_AGENT,
)

VECTORS = DEFAULT_COLLECTION + "Vectors"


class _Api:
    """Drives one store through its sync methods or its async methods."""

    def __init__(self, mode: str, **kwargs: Any) -> None:
        self.mode = mode
        self.backend = FakeFirestore()
        if mode == "sync":
            kwargs["client"] = FakeClient(self.backend)
        else:
            kwargs["async_client"] = FakeAsyncClient(self.backend)
        self.store = FirestoreStore(**kwargs)

    def _run(
        self,
        sync: Callable[..., Any],
        aio: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if self.mode == "sync":
            return sync(*args, **kwargs)
        return asyncio.run(aio(*args, **kwargs))

    def put(
        self, namespace: Any, key: str, value: Dict[str, Any], **kwargs: Any
    ) -> None:
        self._run(self.store.put, self.store.aput, namespace, key, value, **kwargs)

    def get(self, namespace: Any, key: str, **kwargs: Any) -> Optional[Item]:
        return self._run(self.store.get, self.store.aget, namespace, key, **kwargs)

    def delete(self, namespace: Any, key: str) -> None:
        self._run(self.store.delete, self.store.adelete, namespace, key)

    def search(self, prefix: Any, **kwargs: Any) -> List[SearchItem]:
        return self._run(self.store.search, self.store.asearch, prefix, **kwargs)

    def list_namespaces(self, **kwargs: Any) -> List[Tuple[str, ...]]:
        return self._run(
            self.store.list_namespaces, self.store.alist_namespaces, **kwargs
        )

    def batch(self, ops: Sequence[Any]) -> List[Any]:
        return self._run(self.store.batch, self.store.abatch, ops)

    def sweep_ttl(self) -> int:
        return self._run(self.store.sweep_ttl, self.store.asweep_ttl)

    def item_doc(self, namespace_and_key_id: str) -> Dict[str, Any]:
        return self.backend.docs[(DEFAULT_COLLECTION, namespace_and_key_id)]

    def item_ids(self) -> List[str]:
        return sorted(p[1] for p in self.backend.docs if p[0] == DEFAULT_COLLECTION)

    def vector_ids(self) -> List[str]:
        return sorted(p[1] for p in self.backend.docs if p[0] == VECTORS)


@pytest.fixture(params=["sync", "async"])
def new_store(request: pytest.FixtureRequest) -> Callable[..., _Api]:
    return lambda **kwargs: _Api(request.param, **kwargs)


class _Clock:
    """The store's clock, moved by hand."""

    def __init__(self) -> None:
        self.now = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: float) -> None:
        self.now += timedelta(minutes=minutes)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(langgraph_store, "_utcnow", clock)
    return clock


def _keys(items: Sequence[Item]) -> List[str]:
    return [item.key for item in items]


def _namespaces(items: Sequence[Item]) -> List[Tuple[str, ...]]:
    return [item.namespace for item in items]


# ---------------------------------------------------------------------------
# Documents and round trips
# ---------------------------------------------------------------------------


def test_an_item_is_one_document_named_after_its_namespace_and_key(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    value = {"name": "Ada", "tags": ["x", "y"], "age": 36, "address": {"city": "X"}}
    api.put(("users", "u1"), "profile", value)

    assert api.item_ids() == ["$users$u1!profile"]
    doc = api.item_doc("$users$u1!profile")
    assert doc == {
        "namespace": ["users", "u1"],
        "key": "profile",
        "value": value,
        "updated_at": doc["updated_at"],
        "vector_count": 0,
    }

    item = api.get(("users", "u1"), "profile")
    assert item is not None
    assert (item.namespace, item.key, item.value) == (("users", "u1"), "profile", value)
    assert item.created_at == item.updated_at
    assert item.updated_at.tzinfo is not None

    assert api.get(("users", "u1"), "other") is None
    assert api.get(("users",), "profile") is None


def test_overwrite_keeps_created_at_and_delete_removes_the_document(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    namespace = ("n",)
    api.put(namespace, "k", {"v": 1})
    first = api.get(namespace, "k")
    api.put(namespace, "k", {"v": 2})
    second = api.get(namespace, "k")
    assert first is not None and second is not None
    assert second.value == {"v": 2}
    assert second.created_at == first.created_at
    assert second.updated_at > first.updated_at

    api.delete(namespace, "k")
    assert api.get(namespace, "k") is None
    assert not api.backend.docs
    api.delete(namespace, "k")  # deleting an item that is not there is fine

    api.put(namespace, "k", {"v": 3})
    third = api.get(namespace, "k")
    assert third is not None and third.created_at > first.created_at


def _nested(levels: int) -> Any:
    value: Any = "leaf"
    for _ in range(levels):
        value = {"k": value}
    return value


@pytest.mark.parametrize(
    "value",
    [
        {"grid": [[1, 2], [3, 4]]},
        {"rows": [{"cells": [[1], [2]]}]},
        {"": "an empty key"},
        {"__reserved__": 1},
        {"big": 2**70},
        {"deep": _nested(25)},
    ],
    ids=[
        "nested-arrays",
        "nested-arrays-in-a-map",
        "empty-key",
        "reserved-key",
        "big-int",
        "deep",
    ],
)
def test_a_value_firestore_cannot_hold_as_a_map_is_stored_as_json(
    new_store: Callable[..., _Api], value: Dict[str, Any]
) -> None:
    api = new_store()
    api.put(("n",), "k", value)

    doc = api.item_doc("$n!k")
    assert "value" not in doc
    assert json.loads(doc["value_json"]) == value
    item = api.get(("n",), "k")
    assert item is not None and item.value == value
    assert [found.value for found in api.search(("n",))] == [value]


def test_other_values_are_stored_as_a_map(new_store: Callable[..., _Api]) -> None:
    api = new_store()
    value = {
        "none": None,
        "flag": True,
        "ratio": 1.5,
        "text": "x",
        "list": [1, {"inner": [2, 3]}],
        "map": {"empty": {}, "deep": _nested(10)},
    }
    api.put(("n",), "k", value)
    assert api.item_doc("$n!k")["value"] == value
    item = api.get(("n",), "k")
    assert item is not None and item.value == value

    with pytest.raises(TypeError, match="not JSON serializable"):
        api.put(("n",), "bad", {"tags": {"a", "set"}})
    with pytest.raises(InvalidArgument, match="byte limit"):
        api.put(("n",), "huge", {"text": "x" * MAX_DOCUMENT_BYTES})
    assert api.item_ids() == ["$n!k"]


def test_document_ids_keep_namespaces_and_keys_apart(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    addresses: List[Tuple[Tuple[str, ...], str]] = [
        (("a",), "_b"),
        (("a_",), "b"),
        (("u", "1"), "x__y"),
        (("u", "1__x"), "y"),
        (("a", "b"), "k"),
        (("a$b",), "k"),
        (("a!b",), "k"),
        (("a",), "b!k"),
        (("a",), "b$k"),
        (("__a",), "b__"),
        (("n",), "a/b"),
        (("n",), "a.b"),
        (("n",), ""),
        (("n",), "%"),
        (("n",), "é 漢"),
        (("n s",), "k"),
        (("n\n",), "k"),
    ]
    for i, (namespace, key) in enumerate(addresses):
        api.put(namespace, key, {"i": i})

    assert len(api.item_ids()) == len(addresses)
    for i, (namespace, key) in enumerate(addresses):
        item = api.get(namespace, key)
        assert item is not None
        assert (item.namespace, item.key, item.value) == (namespace, key, {"i": i})
    for item_id in api.item_ids():
        assert item_id.startswith("$") and "/" not in item_id


def test_a_long_key_is_hashed_and_a_long_namespace_is_rejected(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    long_key = "k" * 2000
    wide_key = "漢" * 200  # 1,800 bytes once percent-encoded
    for key in (long_key, wide_key, "short"):
        api.put(("n",), key, {"key": key})

    digest = hashlib.sha256(long_key.encode()).hexdigest()
    assert f"$n!#{digest}" in api.item_ids()
    assert max(len(item_id) for item_id in api.item_ids()) < 1500
    for key in (long_key, wide_key, "short"):
        item = api.get(("n",), key)
        assert item is not None and item.key == key
    assert sorted(_keys(api.search(("n",)))) == sorted([long_key, wide_key, "short"])
    assert api.list_namespaces() == [("n",)]

    too_long = ("n" * 1300,)
    with pytest.raises(InvalidNamespaceError, match="too long"):
        api.put(too_long, "k", {})
    with pytest.raises(InvalidNamespaceError, match="too long"):
        api.get(too_long, "k")
    with pytest.raises(InvalidNamespaceError, match="too long"):
        api.search(too_long)


# ---------------------------------------------------------------------------
# search without a query
# ---------------------------------------------------------------------------


def test_search_matches_whole_labels_and_returns_items_in_id_order(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    namespaces: List[Tuple[str, ...]] = [
        ("a",),
        ("a", "b"),
        ("a", "b", "c"),
        ("ab",),
        ("a b",),
        ("a-b",),
        ("a_",),
        ("a%",),
        ("a\n",),
        ("b",),
    ]
    for namespace in namespaces:
        api.put(namespace, "k", {})

    def found(prefix: Tuple[str, ...]) -> List[Tuple[str, ...]]:
        return _namespaces(api.search(prefix, limit=100))

    assert found(("a",)) == [("a",), ("a", "b"), ("a", "b", "c")]
    assert found(("a", "b")) == [("a", "b"), ("a", "b", "c")]
    assert found(("a_",)) == [("a_",)]
    assert found(("a%",)) == [("a%",)]
    assert found(("a\n",)) == [("a\n",)]
    assert found(("missing",)) == []
    assert sorted(found(())) == sorted(namespaces)

    # Within a namespace items come by key, then the namespaces below it.
    for key in ("b", "a", "c"):
        api.put(("n",), key, {})
    api.put(("n", "x"), "a", {})
    assert [(item.namespace, item.key) for item in api.search(("n",))] == [
        (("n",), "a"),
        (("n",), "b"),
        (("n",), "c"),
        (("n", "x"), "a"),
    ]


def test_search_pages_add_up_to_the_full_listing(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    count = 2 * SCAN_PAGE_SIZE + 7
    api.batch(
        [PutOp(("n",), f"k{i:04d}", {"i": i, "even": i % 2 == 0}) for i in range(count)]
    )
    keys = [f"k{i:04d}" for i in range(count)]

    assert _keys(api.search(("n",), limit=count + 10)) == keys
    paged: List[str] = []
    for offset in range(0, count, 50):
        paged += _keys(api.search(("n",), limit=50, offset=offset))
    assert paged == keys
    assert api.search(("n",), limit=0) == []
    assert api.search(("n",), offset=count) == []

    # Without a filter the query skips and limits by itself.
    api.backend.reset_counters()
    assert _keys(api.search(("n",), limit=5, offset=150)) == keys[150:155]
    assert api.backend.rpcs == 1

    # A filter is applied to the documents read, page after page.
    evens = [key for i, key in enumerate(keys) if i % 2 == 0]
    paged = []
    for offset in range(0, len(evens), 40):
        paged += _keys(
            api.search(("n",), filter={"even": True}, limit=40, offset=offset)
        )
    assert paged == evens


_FILTERED: Dict[str, Dict[str, Any]] = {
    "a": {
        "kind": "note",
        "score": 3,
        "tags": ["x", "y"],
        "meta": {"lang": "en", "len": 5},
        "title": "apple",
    },
    "b": {
        "kind": "note",
        "score": 7.5,
        "tags": ["x"],
        "meta": {"lang": "fr"},
        "title": "banana",
        "flag": None,
    },
    "c": {"kind": "task", "score": "9", "title": "cherry", "done": True},
    "d": {"kind": "task"},
}


@pytest.mark.parametrize(
    "filter_, expected",
    [
        ({"kind": "note"}, "ab"),
        ({"kind": "note", "score": 3}, "a"),
        ({"score": 3.0}, "a"),
        ({"tags": ["x", "y"]}, "a"),
        ({"tags": ["x"]}, "b"),
        ({"tags": ["y", "x"]}, ""),
        ({"meta": {"lang": "en"}}, "a"),
        ({"meta": {"lang": "en", "len": 5}}, "a"),
        ({"meta": {"len": 6}}, ""),
        # A field that is missing equals None.
        ({"flag": None}, "abcd"),
        ({"score": {"$eq": 3}}, "a"),
        ({"score": {"$ne": 3}}, "bcd"),
        ({"done": {"$eq": True}}, "c"),
        ({"kind": {"$ne": "note"}, "score": {"$ne": None}}, "c"),
        # Ranges compare numbers with numbers and strings with strings. The
        # string "9" is not a number, and a missing score is in no range.
        ({"score": {"$gt": 3}}, "b"),
        ({"score": {"$gte": 3}}, "ab"),
        ({"score": {"$lt": 7.5}}, "a"),
        ({"score": {"$lte": 7.5}}, "ab"),
        ({"score": {"$gte": 3, "$lt": 7}}, "a"),
        ({"score": {"$gt": "8"}}, "c"),
        ({"title": {"$gt": "apple"}}, "bc"),
        ({"title": {"$lte": "banana"}}, "ab"),
        ({"done": {"$gte": True}}, ""),
    ],
)
def test_search_filter(
    new_store: Callable[..., _Api], filter_: Dict[str, Any], expected: str
) -> None:
    api = new_store()
    for key, value in _FILTERED.items():
        api.put(("n",), key, value)
    assert "".join(_keys(api.search(("n",), filter=filter_))) == expected


@pytest.mark.parametrize(
    "filter_",
    [
        {"score": {"$in": [1, 2]}},
        {"score": {"$gt": 1, "plain": 2}},
        {"meta": {"lang": {"$regex": "e"}}},
    ],
)
def test_search_rejects_an_unknown_operator_before_reading_anything(
    new_store: Callable[..., _Api], filter_: Dict[str, Any]
) -> None:
    api = new_store()
    with pytest.raises(ValueError, match="Unsupported operator"):
        api.search(("n",), filter=filter_)
    assert api.backend.rpcs == 0


def test_a_query_is_ignored_by_a_store_without_an_index(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    api.put(("n",), "a", {"text": "aaa"}, index=["text"])
    api.put(("n",), "b", {"text": "bbb"})

    results = api.search(("n",), query="bbb")
    assert [(item.key, item.score) for item in results] == [("a", None), ("b", None)]
    assert api.vector_ids() == []
    assert "vector_version" not in api.item_doc("$n!a")

    # So is an empty query by a store with one.
    indexed = new_store(index=letter_index())
    indexed.put(("n",), "a", {"text": "aaa"})
    assert [item.score for item in indexed.search(("n",), query="")] == [None]


# ---------------------------------------------------------------------------
# Semantic search
# ---------------------------------------------------------------------------


def test_semantic_search_ranks_items_by_their_nearest_text(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store(index=letter_index())
    api.put(("docs", "u1"), "a", {"text": "aaab"})
    api.put(("docs", "u1"), "b", {"text": "bbb"})
    api.put(("docs", "u2"), "c", {"text": "aa"})
    api.put(("other",), "d", {"text": "aaac"})
    api.put(("docs", "u1"), "untexted", {"note": "nothing to embed"})

    results = api.search(("docs",), query="aaa")
    assert [(item.namespace, item.key) for item in results] == [
        (("docs", "u2"), "c"),
        (("docs", "u1"), "a"),
        (("docs", "u1"), "b"),
    ]
    assert [item.score for item in results] == pytest.approx(
        [1.0, cosine("aaab", "aaa"), 0.0]
    )
    assert _keys(api.search(("docs", "u1"), query="aaa")) == ["a", "b"]
    assert _keys(api.search((), query="aaac", limit=1)) == ["d"]

    # One vector document per embedded text, tied to its item by a version.
    assert api.vector_ids() == [
        "$docs$u1!a!0000",
        "$docs$u1!b!0000",
        "$docs$u2!c!0000",
        "$other!d!0000",
    ]
    vector = api.backend.docs[(VECTORS, "$docs$u1!a!0000")]
    item = api.item_doc("$docs$u1!a")
    assert vector == {
        "item": "$docs$u1!a",
        "namespace_path": "$docs$u1!",
        "field": "text",
        "version": item["vector_version"],
        "embedding": Vector(LetterEmbeddings().embed_query("aaab")),
    }
    assert item["vector_count"] == 1
    untexted = api.item_doc("$docs$u1!untexted")
    assert untexted["vector_count"] == 0 and "vector_version" not in untexted


def test_each_indexed_text_gets_a_vector_and_the_best_one_scores_the_item(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store(index=letter_index(["title", "chunks[*]"]))
    api.put(("d",), "doc", {"title": "aaa", "chunks": ["bbb", "ccc"]})
    api.put(("d",), "other", {"title": "ddd", "chunks": []})

    assert [
        api.backend.docs[(VECTORS, vector_id)]["field"]
        for vector_id in api.vector_ids()
    ] == ["title", "chunks[*].0", "chunks[*].1", "title"]
    for query in ("aaa", "bbb", "ccc"):
        results = api.search(("d",), query=query)
        assert [(item.key, item.score) for item in results] == [
            ("doc", pytest.approx(1.0)),
            ("other", pytest.approx(0.0)),
        ]

    # `index` on a put replaces the store's fields for that item.
    api.put(("d",), "custom", {"title": "eee", "body": "fff"}, index=["body"])
    assert api.search(("d",), query="fff")[0].key == "custom"
    by_title = {item.key: item.score for item in api.search(("d",), query="eee")}
    assert by_title["custom"] == pytest.approx(0.0)

    # `index=False` stores the item without vectors: a query never returns it.
    api.put(("d",), "hidden", {"title": "ggg"}, index=False)
    assert "hidden" not in _keys(api.search(("d",), query="ggg"))
    assert "hidden" in _keys(api.search(("d",)))
    assert api.get(("d",), "hidden") is not None


def test_overwrite_and_delete_leave_no_stale_vectors(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store(index=letter_index(["chunks[*]"]))
    api.put(("d",), "doc", {"chunks": ["aaa", "bbb", "ccc"]})
    assert len(api.vector_ids()) == 3

    api.put(("d",), "doc", {"chunks": ["ddd"]})
    assert api.vector_ids() == ["$d!doc!0000"]
    assert api.search(("d",), query="bbb")[0].score == pytest.approx(0.0)

    # A vector that an interrupted or concurrent write left behind names an
    # older version of its item, or an item that is gone. Neither is matched.
    current = api.backend.docs[(VECTORS, "$d!doc!0000")]
    leftover = {
        **current,
        "version": "older",
        "embedding": Vector([0.0, 1.0] + [0.0] * 6),
    }
    api.backend.docs[(VECTORS, "$d!doc!0001")] = leftover
    api.backend.docs[(VECTORS, "$d!gone!0000")] = {**leftover, "item": "$d!gone"}
    results = api.search(("d",), query="bbb")
    assert [(item.key, item.score) for item in results] == [("doc", pytest.approx(0.0))]

    # The next write of the item removes what was left of it.
    api.put(("d",), "doc", {"chunks": ["eee"]})
    assert api.vector_ids() == ["$d!doc!0000", "$d!gone!0000"]
    api.put(("d",), "doc", {"chunks": ["eee", "fff"]}, index=False)
    assert api.vector_ids() == ["$d!gone!0000"]
    api.put(("d",), "doc", {"chunks": ["eee", "fff"]})
    api.delete(("d",), "doc")
    assert api.vector_ids() == ["$d!gone!0000"]
    assert api.item_ids() == []


def test_semantic_search_with_a_filter_looks_past_the_nearest_items(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store(index=letter_index())
    puts = [
        PutOp(("n",), f"skip{i:02d}", {"text": "aaaa", "kind": "skip"})
        for i in range(50)
    ]
    puts += [
        PutOp(("n",), f"keep{i:02d}", {"text": "aaab", "kind": "keep"})
        for i in range(10)
    ]
    api.batch(puts)

    # The 50 nearest items all fail the filter. The first query asks for 20
    # neighbours and finds none that pass; the second asks for 80.
    results = api.search(("n",), query="aaaa", filter={"kind": "keep"}, limit=5)
    assert len(results) == 5
    assert {item.value["kind"] for item in results} == {"keep"}
    assert api.backend.nearest_limits == [20, 80]

    # A page that reaches past what is stored comes back short, without ever
    # asking Firestore for more neighbours than it allows.
    assert (
        api.search(("n",), query="aaaa", limit=MAX_NEAREST_NEIGHBORS, offset=100) == []
    )
    assert len(api.search(("n",), query="aaaa", limit=MAX_NEAREST_NEIGHBORS)) == 60


def test_an_item_with_many_vectors_counts_once(new_store: Callable[..., _Api]) -> None:
    api = new_store(index=letter_index(["chunks[*]"]))
    api.put(("n",), "long", {"chunks": ["a" * i + "b" for i in range(1, 26)]})

    # The first 20 neighbours are all vectors of the one item, so the search
    # asks for more before it concludes that there is no second item.
    results = api.search(("n",), query="a", limit=2)
    assert _keys(results) == ["long"]
    assert results[0].score == pytest.approx(cosine("a" * 25 + "b", "a"))
    assert api.backend.nearest_limits == [20, 80]

    api.put(("n",), "short", {"chunks": ["b"]})
    assert _keys(api.search(("n",), query="a", limit=2)) == ["long", "short"]


def test_semantic_search_pages_add_up_to_the_full_ranking(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store(index=letter_index())
    for i in range(11):
        api.put(("n",), f"k{i:02d}", {"text": "a" * i + "b" * (10 - i)})
    ranking = [f"k{i:02d}" for i in range(10, -1, -1)]

    assert _keys(api.search(("n",), query="a", limit=20)) == ranking
    paged: List[str] = []
    for offset in range(0, 11, 4):
        paged += _keys(api.search(("n",), query="a", limit=4, offset=offset))
    assert paged == ranking


def test_embedding_dimensions_are_checked(new_store: Callable[..., _Api]) -> None:
    with pytest.raises(ValueError, match="1 to 2048 dimensions"):
        new_store(index={"dims": 3072, "embed": LetterEmbeddings()})
    with pytest.raises(ValueError, match="1 to 2048 dimensions"):
        new_store(index={"dims": 0, "embed": LetterEmbeddings()})

    api = new_store(index={"dims": 4, "embed": LetterEmbeddings(), "fields": ["text"]})
    with pytest.raises(ValueError, match="vector of 8 dimensions"):
        api.put(("n",), "k", {"text": "aaa"})
    with pytest.raises(ValueError, match="vector of 8 dimensions"):
        api.search(("n",), query="aaa")
    assert not api.backend.docs


def test_a_batch_embeds_each_distinct_text_once(new_store: Callable[..., _Api]) -> None:
    index = letter_index()
    api = new_store(index=index)
    api.batch(
        [
            PutOp(("n",), "a", {"text": "aaa"}),
            PutOp(("n",), "b", {"text": "aaa"}),
            PutOp(("n",), "c", {"text": "bbb"}),
            PutOp(("n",), "d", {"text": "ccc"}, index=False),
            PutOp(("n",), "e", None),
        ]
    )
    assert index["embed"].document_calls == [["aaa", "bbb"]]
    assert len(api.vector_ids()) == 3


# ---------------------------------------------------------------------------
# list_namespaces
# ---------------------------------------------------------------------------

_NAMESPACES: List[Tuple[str, ...]] = [
    ("a", "b", "c"),
    ("a", "b", "d", "e"),
    ("a", "b", "d", "i"),
    ("a", "b", "f"),
    ("a", "c", "f"),
    ("b", "a", "f"),
    ("users", "123"),
    ("users", "456", "settings"),
    ("admin", "users", "789"),
]


def test_list_namespaces_conditions(new_store: Callable[..., _Api]) -> None:
    api = new_store()
    for namespace in _NAMESPACES:
        api.put(namespace, "one", {})
        api.put(namespace, "two", {})
    everything = sorted(_NAMESPACES)

    assert api.list_namespaces() == everything
    assert api.list_namespaces(prefix=("a", "b")) == [
        ("a", "b", "c"),
        ("a", "b", "d", "e"),
        ("a", "b", "d", "i"),
        ("a", "b", "f"),
    ]
    assert api.list_namespaces(suffix=("f",)) == [
        ("a", "b", "f"),
        ("a", "c", "f"),
        ("b", "a", "f"),
    ]
    assert api.list_namespaces(prefix=("a",), suffix=("f",)) == [
        ("a", "b", "f"),
        ("a", "c", "f"),
    ]
    assert api.list_namespaces(prefix=("a", "*", "f")) == [
        ("a", "b", "f"),
        ("a", "c", "f"),
    ]
    assert api.list_namespaces(prefix=("*", "users")) == [("admin", "users", "789")]
    assert api.list_namespaces(suffix=("users", "*")) == [
        ("admin", "users", "789"),
        ("users", "123"),
    ]
    assert api.list_namespaces(prefix=("a", "b", "c", "d")) == []
    assert api.list_namespaces(prefix=("us",)) == []
    assert api.list_namespaces(prefix=("*", "*", "*", "*", "*")) == []

    # `max_depth` shortens the namespaces after the conditions are applied.
    assert api.list_namespaces(max_depth=1) == [("a",), ("admin",), ("b",), ("users",)]
    assert api.list_namespaces(max_depth=2) == sorted({ns[:2] for ns in _NAMESPACES})
    assert api.list_namespaces(prefix=("a", "b"), max_depth=3) == [
        ("a", "b", "c"),
        ("a", "b", "d"),
        ("a", "b", "f"),
    ]
    assert api.list_namespaces(suffix=("f",), max_depth=1) == [("a",), ("b",)]
    assert api.list_namespaces(max_depth=0) == [()]

    paged: List[Tuple[str, ...]] = []
    for offset in range(0, len(everything), 2):
        paged += api.list_namespaces(limit=2, offset=offset)
    assert paged == everything
    assert (
        api.list_namespaces(limit=3, offset=1, max_depth=2)
        == sorted({ns[:2] for ns in _NAMESPACES})[1:4]
    )

    unknown = MatchCondition("infix", ("a",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported match type"):
        api.batch([ListNamespacesOp(match_conditions=(unknown,))])


def test_list_namespaces_only_lists_namespaces_that_hold_items(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    assert api.list_namespaces() == []
    api.put(("a",), "k", {})
    api.put(("b",), "k", {})
    api.delete(("a",), "k")
    api.get(("c",), "never stored")
    assert api.list_namespaces() == [("b",)]


def test_list_namespaces_reads_one_page_per_namespace(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    per_namespace = 4 * NAMESPACE_PAGE_SIZE
    for name in ("a", "b", "c"):
        api.batch([PutOp((name,), f"k{i:04d}", {}) for i in range(per_namespace)])
    api.batch([PutOp(("wide", f"x{i:04d}"), "k", {}) for i in range(300)])

    # Three namespaces of 200 items: a page each shows the namespace, and the
    # scan then jumps to the next one.
    api.backend.reset_counters()
    assert api.list_namespaces(prefix=("*",), max_depth=1, limit=3) == [
        ("a",),
        ("b",),
        ("c",),
    ]
    assert api.backend.rpcs == 3

    # 300 namespaces that all shorten to ("wide",): the first page shows it,
    # and nothing else below it can add a namespace.
    api.backend.reset_counters()
    assert api.list_namespaces(prefix=("wide",), max_depth=1) == [("wide",)]
    assert api.backend.rpcs == 1
    api.backend.reset_counters()
    assert api.list_namespaces(max_depth=1) == [("a",), ("b",), ("c",), ("wide",)]
    assert api.backend.rpcs == 5

    assert len(api.list_namespaces(prefix=("wide",), limit=1000)) == 300


# ---------------------------------------------------------------------------
# batch
# ---------------------------------------------------------------------------


def test_batch_reads_see_the_store_as_it_was_before_the_batch(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    namespace = ("n",)
    api.put(namespace, "k", {"v": "old"})

    results = api.batch(
        [
            PutOp(namespace, "k", {"v": "new"}),
            GetOp(namespace, "k"),
            SearchOp(namespace),
            ListNamespacesOp(),
            PutOp(namespace, "k", {"v": "newest"}),
            GetOp(namespace, "missing"),
            PutOp(namespace, "gone", {"v": 1}),
            PutOp(namespace, "gone", None),
        ]
    )
    assert results[0] is None and results[4] is None and results[5] is None
    assert results[1].value == {"v": "old"}
    assert [item.value for item in results[2]] == [{"v": "old"}]
    assert results[3] == [namespace]
    stored = api.get(namespace, "k")
    assert stored is not None and stored.value == {"v": "newest"}
    assert api.get(namespace, "gone") is None

    # The gets of a batch are one round trip, and so are its puts.
    api.backend.reset_counters()
    results = api.batch(
        [GetOp(namespace, f"k{i}") for i in range(20)] + [GetOp(namespace, "k")] * 2
    )
    assert api.backend.rpcs == 1
    assert [result is not None for result in results] == [False] * 20 + [True] * 2
    api.backend.reset_counters()
    api.batch([PutOp(namespace, f"p{i}", {"i": i}) for i in range(100)])
    assert api.backend.rpcs == api.backend.commits == 1
    # Firestore takes 500 writes in one commit.
    api.backend.reset_counters()
    api.batch([PutOp(namespace, f"q{i:04d}", {"i": i}) for i in range(1100)])
    assert api.backend.commits == 3
    assert len(api.search(namespace, limit=2000)) == 1 + 100 + 1100


def test_batch_checks_every_op_before_running_any(
    new_store: Callable[..., _Api],
) -> None:
    api = new_store()
    with pytest.raises(InvalidNamespaceError, match="cannot contain periods"):
        api.batch([PutOp(("ok",), "k", {"v": 1}), GetOp(("bad.label",), "k")])
    with pytest.raises(InvalidNamespaceError, match="cannot be empty"):
        api.batch([PutOp(("ok",), "k", {"v": 1}), PutOp((), "k", {})])
    for bad in (("",), ("a\x00",), (1,)):
        with pytest.raises(InvalidNamespaceError):
            api.batch([PutOp(("ok",), "k", {"v": 1}), SearchOp(bad)])  # type: ignore[arg-type]
    condition = MatchCondition("prefix", ("a.b",))
    with pytest.raises(InvalidNamespaceError):
        api.batch([ListNamespacesOp(match_conditions=(condition,))])
    with pytest.raises(ValueError, match="Unknown operation type"):
        api.batch([PutOp(("ok",), "k", {"v": 1}), "not an op"])
    assert api.backend.rpcs == 0

    # The public methods apply the stricter rules of `BaseStore.put`.
    with pytest.raises(InvalidNamespaceError):
        api.put(("langgraph",), "k", {})
    with pytest.raises(InvalidNamespaceError):
        api.put((), "k", {})
    # A wildcard and the empty prefix are fine.
    assert api.batch(
        [
            SearchOp(()),
            ListNamespacesOp(match_conditions=(MatchCondition("prefix", ("*",)),)),
        ]
    ) == [[], []]


# ---------------------------------------------------------------------------
# TTL
# ---------------------------------------------------------------------------


def _expiry(api: _Api, item_id: str) -> Optional[datetime]:
    return api.item_doc(item_id).get("expires_at")


def test_ttl_is_stored_as_an_expiry_time(
    new_store: Callable[..., _Api], clock: _Clock
) -> None:
    api = new_store(index=letter_index(), ttl={"default_ttl": 60})
    assert api.store.supports_ttl
    api.put(("n",), "default", {"text": "aaa"})
    api.put(("n",), "short", {"text": "bbb"}, ttl=5)
    api.put(("n",), "forever", {"text": "ccc"}, ttl=None)

    default = api.item_doc("$n!default")
    assert default["ttl_minutes"] == 60.0
    assert default["expires_at"] == clock.now + timedelta(minutes=60)
    assert (
        api.backend.docs[(VECTORS, "$n!default!0000")]["expires_at"]
        == default["expires_at"]
    )
    assert api.item_doc("$n!short")["ttl_minutes"] == 5.0
    assert _expiry(api, "$n!short") == clock.now + timedelta(minutes=5)
    assert "ttl_minutes" not in api.item_doc("$n!forever")
    assert _expiry(api, "$n!forever") is None
    assert "expires_at" not in api.backend.docs[(VECTORS, "$n!forever!0000")]

    # A put replaces the expiry: one without a TTL clears it.
    api.put(("n",), "short", {"text": "bbb"}, ttl=None)
    assert _expiry(api, "$n!short") is None
    assert "expires_at" not in api.backend.docs[(VECTORS, "$n!short!0000")]


@pytest.mark.parametrize("omit_expired", [False, True])
def test_expired_items_are_returned_unless_the_store_omits_them(
    new_store: Callable[..., _Api], clock: _Clock, omit_expired: bool
) -> None:
    ttl = {"omit_expired": omit_expired, "refresh_on_read": False}
    api = new_store(index=letter_index(), ttl=ttl)
    api.put(("n", "old"), "a", {"text": "aaa"}, ttl=1)
    api.put(("n", "old"), "a2", {"text": "aab"}, ttl=1)
    api.put(("n", "new"), "b", {"text": "aac"}, ttl=10)
    api.put(("n", "new"), "c", {"text": "aad"})
    clock.advance(minutes=2)

    live = ["b", "c"]
    everything = live + ["a", "a2"]
    expected = live if omit_expired else everything
    assert (api.get(("n", "old"), "a") is None) == omit_expired
    assert api.get(("n", "new"), "b") is not None
    assert _keys(api.search(("n",))) == expected
    assert _keys(api.search(("n",), filter={"text": {"$gt": "a"}})) == expected
    assert sorted(_keys(api.search(("n",), query="aaa"))) == sorted(expected)
    assert _keys(api.search(("n",), limit=1, offset=1)) == ["c"]
    assert api.list_namespaces() == (
        [("n", "new")] if omit_expired else [("n", "new"), ("n", "old")]
    )
    # Nothing was deleted: omitting an item only hides it.
    assert len(api.item_ids()) == 4


def test_list_namespaces_skips_expired_items_but_not_their_live_neighbours(
    new_store: Callable[..., _Api], clock: _Clock
) -> None:
    api = new_store(ttl={"omit_expired": True})
    # More expired items than fit in a page, then one live item, in one
    # namespace; and a namespace whose items have all expired.
    api.batch(
        [
            PutOp(("mixed",), f"k{i:04d}", {}, ttl=1)
            for i in range(NAMESPACE_PAGE_SIZE + 5)
        ]
    )
    api.put(("mixed",), "zz-live", {})
    api.put(("stale",), "k", {}, ttl=1)
    api.put(("z",), "k", {})
    clock.advance(minutes=2)
    assert api.list_namespaces() == [("mixed",), ("z",)]


def test_reading_an_item_pushes_back_its_expiry(
    new_store: Callable[..., _Api], clock: _Clock
) -> None:
    api = new_store(index=letter_index())
    start = clock.now
    api.put(("n",), "a", {"text": "aaa"}, ttl=10)
    api.put(("n",), "b", {"text": "bbb"}, ttl=10)
    api.put(("n",), "c", {"text": "ccc"})

    def expires_in(key: str) -> float:
        item, vector = (
            _expiry(api, f"$n!{key}"),
            api.backend.docs[(VECTORS, f"$n!{key}!0000")]["expires_at"],
        )
        assert item == vector
        assert item is not None
        return (item - start).total_seconds() / 60

    clock.advance(minutes=4)
    assert api.get(("n",), "a") is not None
    assert (expires_in("a"), expires_in("b")) == (14, 10)

    clock.advance(minutes=1)
    assert _keys(api.search(("n",), query="bbb", limit=1)) == ["b"]
    assert (expires_in("a"), expires_in("b")) == (14, 15)

    clock.advance(minutes=1)
    api.get(("n",), "a", refresh_ttl=False)
    api.search(("n",), refresh_ttl=False)
    assert (expires_in("a"), expires_in("b")) == (14, 15)
    api.search(("n",))
    assert (expires_in("a"), expires_in("b")) == (16, 16)

    # A read does not change `updated_at`, and an item without a TTL never
    # gets an expiry.
    item = api.get(("n",), "a")
    assert item is not None and item.updated_at == item.created_at
    assert _expiry(api, "$n!c") is None

    # An expired item that is read again lives on.
    clock.advance(minutes=60)
    assert api.get(("n",), "a") is not None
    assert expires_in("a") == 76


def test_refresh_on_read_can_be_turned_off_for_the_store(
    new_store: Callable[..., _Api], clock: _Clock
) -> None:
    api = new_store(ttl={"refresh_on_read": False})
    api.put(("n",), "a", {}, ttl=10)
    before = _expiry(api, "$n!a")
    clock.advance(minutes=5)
    api.get(("n",), "a")
    api.search(("n",))
    assert _expiry(api, "$n!a") == before
    api.get(("n",), "a", refresh_ttl=True)
    assert _expiry(api, "$n!a") == clock.now + timedelta(minutes=10)


@pytest.mark.parametrize("shape", [None, "status_mismatch", "resource_exhausted"])
def test_refreshing_survives_an_item_deleted_since_it_was_read(
    new_store: Callable[..., _Api], clock: _Clock, shape: Optional[str]
) -> None:
    api = new_store()
    api.put(("n",), "a", {}, ttl=10)
    api.put(("n",), "b", {}, ttl=10)
    clock.advance(minutes=5)
    # A real database does not always report a rejected update as NotFound.
    api.backend.precondition_error_shape = shape

    def delete_a() -> None:
        del api.backend.docs[(DEFAULT_COLLECTION, "$n!a")]

    api.backend.after_query_hook = delete_a
    assert _keys(api.search(("n",))) == ["a", "b"]
    assert api.item_ids() == ["$n!b"]
    assert _expiry(api, "$n!b") == clock.now + timedelta(minutes=10)


def test_sweep_ttl_deletes_expired_items_and_their_vectors(
    new_store: Callable[..., _Api], clock: _Clock
) -> None:
    api = new_store(index=letter_index())
    api.put(("n",), "a", {"text": "aaa"}, ttl=1)
    api.put(("n",), "b", {"text": "bbb"}, ttl=10)
    api.put(("n",), "c", {"text": "ccc"})
    assert api.sweep_ttl() == 0

    clock.advance(minutes=2)
    assert api.sweep_ttl() == 1
    assert api.item_ids() == ["$n!b", "$n!c"]
    assert api.vector_ids() == ["$n!b!0000", "$n!c!0000"]

    clock.advance(minutes=20)
    assert api.sweep_ttl() == 1
    assert api.sweep_ttl() == 0
    assert api.item_ids() == ["$n!c"]
    assert api.vector_ids() == ["$n!c!0000"]


# ---------------------------------------------------------------------------
# Clients and exports
# ---------------------------------------------------------------------------


def test_async_only_store_rejects_sync_calls() -> None:
    store = FirestoreStore(async_client=FakeAsyncClient())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="Pass `client=`"):
        store.get(("n",), "k")
    with pytest.raises(RuntimeError, match="Pass `client=`"):
        store.sweep_ttl()


def test_sync_only_store_runs_async_calls_on_the_sync_client() -> None:
    backend = FakeFirestore()
    store = FirestoreStore(client=FakeClient(backend))  # type: ignore[arg-type]

    async def run() -> Optional[Item]:
        await store.aput(("n",), "k", {"v": 1}, ttl=1)
        assert await store.asweep_ttl() == 0
        return await store.aget(("n",), "k")

    item = asyncio.run(run())
    assert item is not None and item.value == {"v": 1}
    with pytest.raises(RuntimeError, match="Pass `async_client=`"):
        store.async_client


def test_both_clients_read_the_same_data() -> None:
    backend = FakeFirestore()
    store = FirestoreStore(
        "Custom/tenant/Store",
        client=FakeClient(backend),  # type: ignore[arg-type]
        async_client=FakeAsyncClient(backend),  # type: ignore[arg-type]
        index=letter_index(),
    )
    store.put(("n",), "k", {"text": "aaa"})
    found = asyncio.run(store.asearch(("n",), query="aaa"))
    assert _keys(found) == ["k"]
    assert sorted(backend.docs) == [
        ("Custom", "tenant", "Store", "$n!k"),
        ("Custom", "tenant", "StoreVectors", "$n!k!0000"),
    ]
    # LangGraph picks a store with `other.store or self.store`.
    assert store


def test_default_clients_are_created_on_first_use() -> None:
    store = FirestoreStore()
    sync_client, async_client = FakeClient(), FakeAsyncClient()
    module = "langchain_google_firestore.langgraph_store"
    with patch(f"{module}.client_with_user_agent", return_value=sync_client) as sync:
        assert store.client is sync_client
        assert store.client is sync_client
        sync.assert_called_once_with(USER_AGENT, None)
    with patch(
        f"{module}.async_client_with_user_agent", return_value=async_client
    ) as aio:
        assert store.async_client is async_client
        assert store.async_client is async_client
        aio.assert_called_once_with(USER_AGENT, None)


def test_store_is_importable_from_the_package() -> None:
    assert langchain_google_firestore.FirestoreStore is FirestoreStore
    assert "FirestoreStore" not in langchain_google_firestore.__all__


def test_package_still_works_without_the_langgraph_extra() -> None:
    module = "langchain_google_firestore.langgraph_store"
    with patch.dict(sys.modules, {module: None}):
        namespace: Dict[str, Any] = {}
        exec("from langchain_google_firestore import *", namespace)
        assert "FirestoreVectorStore" in namespace
        assert "FirestoreStore" not in namespace
        with pytest.raises(
            ImportError,
            match=r"FirestoreStore requires .*langchain-google-firestore\[langgraph\]",
        ):
            langchain_google_firestore.__getattr__("FirestoreStore")
