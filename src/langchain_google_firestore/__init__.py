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

import importlib
from typing import TYPE_CHECKING, Any, List

from .chat_message_history import FirestoreChatMessageHistory
from .document_loader import FirestoreLoader, FirestoreSaver
from .vectorstores import FirestoreVectorStore
from .version import __version__

if TYPE_CHECKING:
    from .langgraph_checkpoint import (
        FirestoreCheckpointSaver as FirestoreCheckpointSaver,
    )
    from .langgraph_store import FirestoreStore as FirestoreStore

# `FirestoreCheckpointSaver` and `FirestoreStore` need the optional `langgraph`
# extra, so they are loaded on first access and left out of `__all__`: a star
# import must keep working for installations without the extra.
__all__ = [
    "FirestoreChatMessageHistory",
    "FirestoreLoader",
    "FirestoreSaver",
    "FirestoreVectorStore",
    "__version__",
]


# The module of each class that is loaded on first access.
_LANGGRAPH_EXPORTS = {
    "FirestoreCheckpointSaver": "langgraph_checkpoint",
    "FirestoreStore": "langgraph_store",
}


def __getattr__(name: str) -> Any:
    module = _LANGGRAPH_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(importlib.import_module(f".{module}", __name__), name)
    except ModuleNotFoundError as exc:
        # Only a missing LangGraph package means that the extra is not
        # installed. Any other import error is raised as it is.
        if (exc.name or "").split(".")[0] != "langgraph":
            raise
        raise ImportError(
            f"{name} requires the `langgraph` extra. "
            "Install it with: `pip install langchain-google-firestore[langgraph]`"
        ) from exc
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted({*globals(), *_LANGGRAPH_EXPORTS})
