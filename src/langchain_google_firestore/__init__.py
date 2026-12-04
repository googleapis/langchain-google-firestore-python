# Copyright 2024 Google LLC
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

from typing import TYPE_CHECKING, Any

from .chat_message_history import FirestoreChatMessageHistory
from .document_loader import FirestoreLoader, FirestoreSaver
from .vectorstores import FirestoreVectorStore
from .version import __version__

if TYPE_CHECKING:
    from .langgraph_checkpoint import (
        FirestoreCheckpointSaver as FirestoreCheckpointSaver,
    )

# `FirestoreCheckpointSaver` needs the optional `langgraph` extra, so it is
# loaded on first access and left out of `__all__`: a star import must keep
# working for installations without the extra.
__all__ = [
    "FirestoreChatMessageHistory",
    "FirestoreLoader",
    "FirestoreSaver",
    "FirestoreVectorStore",
    "__version__",
]


def __getattr__(name: str) -> Any:
    if name == "FirestoreCheckpointSaver":
        try:
            from .langgraph_checkpoint import FirestoreCheckpointSaver
        except ImportError as exc:
            raise ImportError(
                "FirestoreCheckpointSaver requires the `langgraph` extra. "
                "Install it with: `pip install langchain-google-firestore[langgraph]`"
            ) from exc
        return FirestoreCheckpointSaver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
