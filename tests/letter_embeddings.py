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

"""A tiny embedding model whose similarities can be worked out by hand."""

from __future__ import annotations

import math
from typing import Any, List, Optional

from langchain_core.embeddings import Embeddings

LETTERS = "abcdefgh"


class LetterEmbeddings(Embeddings):
    """Embeds a text as how often each of the letters a to h occurs in it."""

    dims = len(LETTERS)

    def __init__(self) -> None:
        self.document_calls: List[List[str]] = []

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self.document_calls.append(list(texts))
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return [float(text.count(letter)) for letter in LETTERS]


def cosine(left: str, right: str) -> float:
    """Cosine similarity of the embeddings of two texts."""
    model = LetterEmbeddings()
    a, b = model.embed_query(left), model.embed_query(right)
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norms


def letter_index(fields: Optional[List[str]] = None) -> Any:
    """An `IndexConfig` that embeds the `text` field, or the given fields."""
    return {
        "dims": LetterEmbeddings.dims,
        "embed": LetterEmbeddings(),
        "fields": fields or ["text"],
    }
