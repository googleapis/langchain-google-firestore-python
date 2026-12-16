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

"""Record real FakeFirestore execution traces and replay them in TLC."""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast
from unittest.mock import patch

SPECS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SPECS_DIR.parent
for _extra in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from fake_firestore import (  # type: ignore[import-not-found]  # noqa: E402
    FakeClient,
    FakeFirestore,
)
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata  # noqa: E402
from langgraph.checkpoint.serde.types import ERROR  # noqa: E402
from letter_embeddings import (  # type: ignore[import-not-found]  # noqa: E402
    letter_index,
)

from langchain_google_firestore import (  # noqa: E402
    FirestoreCheckpointSaver,
    FirestoreStore,
    langgraph_checkpoint,
    langgraph_checkpoint_utils,
    langgraph_store,
    langgraph_store_utils,
)
from langchain_google_firestore.langgraph_checkpoint_utils import (  # noqa: E402
    CHECKPOINTS_COLLECTION,
    CHUNKS_COLLECTION,
    NAMESPACES_COLLECTION,
    WRITES_COLLECTION,
    _encode_doc_id,
    _encode_write_id,
)
from langchain_google_firestore.langgraph_store_utils import (  # noqa: E402
    _KEY_MARK,
    _item_id,
    _vector_id,
)

Path = Tuple[str, ...]
STATES_RE = re.compile(r"(\d+) states generated, (\d+) distinct states found")
BASE_TIME = datetime(2026, 1, 1, tzinfo=timezone.utc)
CP_COL = langgraph_checkpoint.DEFAULT_COLLECTION
STORE_COL = langgraph_store.DEFAULT_COLLECTION
VEC_COL = STORE_COL + "Vectors"


class TlaRaw:
    """Pre-formatted TLA+ literal emitted verbatim."""

    def __init__(self, text: str) -> None:
        self.text = text


def to_tla(value: Any) -> str:
    """Serialize a Python value into a TLA+ expression."""
    if isinstance(value, TlaRaw):
        return value.text
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "<<" + ", ".join(to_tla(item) for item in value) + ">>"
    if isinstance(value, (set, frozenset)):
        items = sorted(to_tla(item) for item in value)
        return "{" + ", ".join(items) + "}"
    if isinstance(value, dict):
        parts = [f"{k} |-> {to_tla(v)}" for k, v in value.items()]
        return "[" + ", ".join(parts) + "]"
    raise TypeError(f"Unsupported TLA+ value: {type(value).__name__}")


def _make_cp(cp_id: str, values: Optional[Dict[str, Any]] = None) -> Checkpoint:
    return {
        "v": 4,
        "id": cp_id,
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": values or {},
        "channel_versions": {},
        "versions_seen": {},
        "updated_channels": None,
    }


def _cp_config(
    thread_id: str,
    cp_id: Optional[str] = None,
    cp_ns: str = "",
) -> RunnableConfig:
    cfg: Dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": cp_ns}
    if cp_id is not None:
        cfg["checkpoint_id"] = cp_id
    return {"configurable": cfg}


class TracingFirestore(FakeFirestore):
    """FakeFirestore that invokes callbacks around each RPC."""

    def __init__(self) -> None:
        super().__init__()
        self._in_get_all = False
        self.on_get: Optional[Callable[[Path, Optional[Dict[str, Any]]], None]] = None
        self.on_get_all: Optional[Callable[[Sequence[Path], Sequence[Any]], None]] = (
            None
        )
        self.on_list_ids: Optional[Callable[[Path, List[str]], None]] = None
        self.on_query: Optional[
            Callable[
                [Path, Sequence[Any], Optional[List[str]], bool, List[Any]],
                None,
            ]
        ] = None
        self.on_before_commit: Optional[Callable[[Sequence[Any]], None]] = None
        self.on_after_commit: Optional[
            Callable[[Sequence[Any], Optional[Exception]], None]
        ] = None

    def get(self, path: Path) -> Optional[Dict[str, Any]]:
        data = super().get(path)
        if not self._in_get_all and self.on_get is not None:
            self.on_get(path, data)
        return data

    def get_all(
        self, paths: Sequence[Path]
    ) -> List[Tuple[Optional[Dict[str, Any]], Any]]:
        self._in_get_all = True
        try:
            found = super().get_all(paths)
        finally:
            self._in_get_all = False
        if self.on_get_all is not None:
            self.on_get_all(paths, found)
        return found

    def list_ids(self, col_path: Path) -> List[str]:
        ids = super().list_ids(col_path)
        if self.on_list_ids is not None:
            self.on_list_ids(col_path, ids)
        return ids

    def query(
        self,
        col_path: Path,
        filters: Sequence[Any],
        orders: Sequence[Tuple[str, str]],
        limit: Optional[int],
        projection: Optional[List[str]],
        group: bool = False,
        offset: int = 0,
        start_after: Optional[Tuple[Any, ...]] = None,
    ) -> List[Any]:
        hook, self.after_query_hook = self.after_query_hook, None
        rows = super().query(
            col_path, filters, orders, limit, projection, group, offset, start_after
        )
        if self.on_query is not None:
            self.on_query(col_path, filters, projection, group, rows)
        if hook is not None:
            hook()
        return rows

    def commit(
        self,
        ops: Sequence[Any],
        unchanged_since: Optional[Dict[Path, Optional[datetime]]] = None,
    ) -> None:
        if self.on_before_commit is not None:
            self.on_before_commit(ops)
        err: Optional[Exception] = None
        try:
            super().commit(ops, unchanged_since)
        except Exception as exc:
            err = exc
            raise
        finally:
            if self.on_after_commit is not None:
                self.on_after_commit(ops, err)


class IdAllocator:
    """Maps concrete runtime IDs/timestamps to dense 1-based integers."""

    def __init__(self) -> None:
        self._ids: Dict[Any, int] = {}

    def get(self, raw: Any) -> int:
        if raw not in self._ids:
            self._ids[raw] = len(self._ids) + 1
        return self._ids[raw]


class TraceCase:
    """One recorded trace and the TLC configuration used to replay it."""

    def __init__(
        self,
        name: str,
        spec_dir: str,
        base_spec: str,
        trace_spec: str,
        constants: Dict[str, str],
        invariants: Sequence[str],
        events: List[Dict[str, Any]],
        uses_none: bool = True,
        expect_pass: bool = True,
    ) -> None:
        self.name = name
        self.spec_dir = spec_dir
        self.base_spec = base_spec
        self.trace_spec = trace_spec
        self.constants = constants
        self.invariants = list(invariants)
        self.events = events
        self.uses_none = uses_none
        self.expect_pass = expect_pass


# ---------------------------------------------------------------------------
# 1. CheckpointReadWrite traces
# ---------------------------------------------------------------------------


def _rw_snapshot_thread(
    backend: FakeFirestore,
    saver: FirestoreCheckpointSaver,
    thread_id: str,
    cp_id: str,
    sha_to_val: Dict[str, str],
    write_id_to_key: Dict[str, str],
    write_val_override: Dict[Tuple[str, str], str],
    pending_cp_val: str,
) -> Dict[str, Any]:
    base = (
        CP_COL,
        _encode_doc_id(thread_id),
        NAMESPACES_COLLECTION,
        _encode_doc_id(""),
        CHECKPOINTS_COLLECTION,
        _encode_doc_id(cp_id),
    )
    cp_data = backend.docs.get(base)
    cp_doc: Any = None
    if cp_data is not None:
        meta = saver.serde.loads_typed(
            (cp_data["metadata_type"], cp_data["metadata_data"])
        )
        tag = str(meta["tag"])
        chunked = cp_data.get("chunk_count", 0) > 0
        if chunked:
            sha_to_val[cp_data["chunk_sha256"]] = tag
        cp_doc = {"val": tag, "meta": tag, "chunked": chunked, "sha": tag}

    writes: Dict[str, Any] = {"w1": None, "w2": None, "ws": None}
    writes_prefix = base + (WRITES_COLLECTION,)
    for path, data in backend.docs.items():
        if (
            len(path) == len(writes_prefix) + 1
            and path[: len(writes_prefix)] == writes_prefix
        ):
            wid = path[-1]
            key = "ws" if data["channel"] == ERROR else str(data["channel"])
            write_id_to_key[wid] = key
            chunked = data.get("chunk_count", 0) > 0
            if chunked:
                sha = data["chunk_sha256"]
                val = sha_to_val.get(sha, write_val_override[(thread_id, key)])
                sha_to_val[sha] = val
            else:
                val = str(
                    saver.serde.loads_typed((data["value_type"], data["value_data"]))
                )
            writes[key] = {
                "val": val,
                "chunked": chunked,
                "sha": val,
                "writeOnce": data["idx"] >= 0,
            }

    chunks = []
    chunks_prefix = base + (CHUNKS_COLLECTION,)
    for path in backend.docs:
        if (
            len(path) == len(chunks_prefix) + 1
            and path[: len(chunks_prefix)] == chunks_prefix
        ):
            cid = path[-1]
            owner_prefix, sha, idx_str = cid.rsplit("_", 2)
            owner = "cp" if owner_prefix == "cp" else write_id_to_key[owner_prefix]
            val = sha_to_val.setdefault(sha, pending_cp_val)
            chunks.append({"owner": owner, "sha": val, "idx": int(idx_str)})
    return {"cpDoc": cp_doc, "writes": writes, "chunks": TlaRaw(to_tla_set(chunks))}


def to_tla_set(items: Sequence[Any]) -> str:
    return "{" + ", ".join(sorted(to_tla(item) for item in items)) + "}"


def _record_rw_core() -> TraceCase:
    backend = TracingFirestore()
    saver = FirestoreCheckpointSaver(client=FakeClient(backend))
    events: List[Dict[str, Any]] = []
    sha_to_val: Dict[str, str] = {}
    write_id_to_key = {
        _encode_write_id("t1", 0): "w1",
        _encode_write_id("t1", 1): "w1",
    }
    write_val_override: Dict[Tuple[str, str], str] = {}
    actor_stack: List[Tuple[str, str]] = []
    list_get_event_idx: Optional[int] = None

    def cur() -> Tuple[str, str]:
        return actor_stack[-1]

    def snap_db() -> Dict[str, Any]:
        _, pending_val = cur()
        return {
            "src": _rw_snapshot_thread(
                backend,
                saver,
                "src",
                "cp1",
                sha_to_val,
                write_id_to_key,
                write_val_override,
                pending_val,
            ),
            "dst": _rw_snapshot_thread(
                backend,
                saver,
                "dst",
                "cp1",
                sha_to_val,
                write_id_to_key,
                write_val_override,
                pending_val,
            ),
        }

    def on_get(path: Path, data: Optional[Dict[str, Any]]) -> None:
        role, _ = cur()
        if role == "reader" and path[-2] == CHECKPOINTS_COLLECTION:
            db = snap_db()
            events.append({"event": "reader_read_cp", "snap": db["src"]["cpDoc"]})

    def on_get_all(paths: Sequence[Path], found: Sequence[Any]) -> None:
        nonlocal list_get_event_idx
        role, _ = cur()
        if role.startswith("pw"):
            ev = (
                "pw_recheck"
                if any(
                    e["event"] == "pw_flush" and e.get("actor") == role for e in events
                )
                else "pw_precheck"
            )
            events.append({"event": ev, "actor": role})
        elif role == "reader":
            first_col = paths[0][-2]
            assert first_col == CHUNKS_COLLECTION
            is_cp = paths[0][-1].startswith("cp_")
            events.append(
                {
                    "event": (
                        "reader_fetch_cp_chunks"
                        if is_cp
                        else "reader_fetch_write_chunks"
                    ),
                    "readError": None,
                }
            )
        elif role == "list":
            list_get_event_idx = len(events)
            events.append({"event": "list_batch_get", "listYielded": None})

    def on_query(
        col_path: Path,
        filters: Sequence[Any],
        projection: Optional[List[str]],
        group: bool,
        rows: List[Any],
    ) -> None:
        role, _ = cur()
        col = col_path[-1]
        if role == "reader" and col == WRITES_COLLECTION:
            events.append({"event": "reader_stream_writes"})
        elif role == "list" and col == CHECKPOINTS_COLLECTION:
            events.append({"event": "list_scan_meta", "wantedMeta": "v1"})
        elif role == "copy":
            if col == CHECKPOINTS_COLLECTION:
                events.append({"event": "copy_read_cp"})
            elif col == WRITES_COLLECTION:
                events.append({"event": "copy_read_writes"})
            elif col == CHUNKS_COLLECTION:
                events.append({"event": "copy_read_chunks"})

    def on_after_commit(ops: Sequence[Any], err: Optional[Exception]) -> None:
        role, _ = cur()
        if role.startswith("pw"):
            events.append(
                {
                    "event": "pw_flush",
                    "actor": role,
                    "db": snap_db(),
                    "rejected": err is not None,
                }
            )
        elif role.startswith("p"):
            events.append({"event": "put_flush", "actor": role, "db": snap_db()})
        elif role == "copy":
            events.append({"event": "copy_flush", "db": snap_db()})

    backend.on_get = on_get
    backend.on_get_all = on_get_all
    backend.on_query = on_query
    backend.on_after_commit = on_after_commit

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(langgraph_checkpoint_utils, "_MAX_INLINE_BYTES", 500)
        )
        stack.enter_context(
            patch.object(langgraph_checkpoint_utils, "_CHUNK_BYTES", 350)
        )
        stack.enter_context(
            patch.object(langgraph_checkpoint_utils, "_MAX_BATCH_BYTES", 800)
        )

        # p1 writes a 2-chunk checkpoint split across multiple commits.
        actor_stack.append(("p1", "v1"))
        events.append({"event": "put_start", "actor": "p1", "chunked": True})
        saver.put(
            _cp_config("src"),
            _make_cp("cp1", {"x": "a" * 400}),
            CheckpointMetadata(tag="v1"),  # type: ignore[typeddict-unknown-key]
            {},
        )
        actor_stack.pop()
        assert sum(1 for e in events if e["event"] == "put_flush") >= 2

        # pw1 writes special before regular; saver reorders to regular + special.
        actor_stack.append(("pw1", "v1"))
        events.append(
            {
                "event": "pw_start",
                "actor": "pw1",
                "entryLen": 2,
                "firstKey": "ws",
                "lastKey": "w1",
                "chunkedOnce": False,
            }
        )
        saver.put_writes(_cp_config("src", "cp1"), [(ERROR, "v1"), ("w1", "v1")], "t1")
        actor_stack.pop()

        # pw2 collides on w1, rechecks via get_all, and updates only ws.
        actor_stack.append(("pw2", "v2"))
        events.append(
            {
                "event": "pw_start",
                "actor": "pw2",
                "entryLen": 2,
                "firstKey": "ws",
                "lastKey": "w1",
                "chunkedOnce": False,
            }
        )
        saver.put_writes(_cp_config("src", "cp1"), [(ERROR, "v2"), ("w1", "v2")], "t1")
        actor_stack.pop()

        # reader reads chunked checkpoint and writes.
        actor_stack.append(("reader", "v1"))
        got = saver.get_tuple(_cp_config("src", "cp1"))
        actor_stack.pop()
        assert got is not None

        # list(filter=...) scans meta="v1"; p2 overwrites to "v2" before batch get.
        def overwrite_mid_list() -> None:
            actor_stack.append(("p2", "v2"))
            events.append({"event": "put_start", "actor": "p2", "chunked": False})
            with patch.object(langgraph_checkpoint_utils, "_MAX_INLINE_BYTES", 10_000):
                saver.put(
                    _cp_config("src"),
                    _make_cp("cp1", {"x": "b"}),
                    CheckpointMetadata(tag="v2"),  # type: ignore[typeddict-unknown-key]
                    {},
                )
            actor_stack.pop()

        backend.after_query_hook = overwrite_mid_list
        actor_stack.append(("list", "v1"))
        listed = list(saver.list(_cp_config("src"), filter={"tag": "v1"}))
        actor_stack.pop()
        assert list_get_event_idx is not None
        if listed:
            tag = str(listed[0].metadata["tag"])  # type: ignore[typeddict-item]
            events[list_get_event_idx]["listYielded"] = {
                "wanted": "v1",
                "val": tag,
                "meta": tag,
            }

        # copy_thread reads writes before chunks and writes chunks before cpDoc.
        actor_stack.append(("copy", "v2"))
        with patch.object(langgraph_checkpoint_utils, "_MAX_BATCH_BYTES", 100_000):
            saver.copy_thread("src", "dst")
        actor_stack.pop()

    return TraceCase(
        name="rw_core_copy_list",
        spec_dir="checkpoint",
        base_spec="CheckpointReadWrite.tla",
        trace_spec="TraceCheckpointReadWrite.tla",
        constants={
            "NONE": "NONE",
            "MaxCrashes": "0",
            "EnablePut": "TRUE",
            "EnablePutWrites": "TRUE",
            "EnableReader": "TRUE",
            "EnableListFilter": "TRUE",
            "EnableCopyThread": "TRUE",
            "EnableDelete": "FALSE",
            "AllowConcurrentDelete": "FALSE",
            "DeleteFitsOneBatch": "TRUE",
            "Values": '{"v1", "v2"}',
        },
        invariants=[
            "SourceCpChunksComplete",
            "SourceWriteChunksComplete",
            "WriteOnceImmutable",
            "NoReadError",
            "NoListMetaPayloadMismatch",
            "NoUnexpectedPutWritesError",
            "NoStaleSpecialOverwrite",
            "CopiedDocsChunksComplete",
        ],
        events=events,
    )


def _record_rw_chunked_write_delete() -> TraceCase:
    backend = TracingFirestore()
    saver = FirestoreCheckpointSaver(client=FakeClient(backend))
    events: List[Dict[str, Any]] = []
    sha_to_val: Dict[str, str] = {}
    write_id_to_key = {_encode_write_id("t1", 0): "w1"}
    write_val_override = {("src", "w1"): "v1"}
    actor = "p1"

    def snap_db() -> Dict[str, Any]:
        return {
            "src": _rw_snapshot_thread(
                backend,
                saver,
                "src",
                "cp1",
                sha_to_val,
                write_id_to_key,
                write_val_override,
                "v1",
            ),
            "dst": _rw_snapshot_thread(
                backend,
                saver,
                "dst",
                "cp1",
                sha_to_val,
                write_id_to_key,
                write_val_override,
                "v1",
            ),
        }

    def on_get_all(paths: Sequence[Path], found: Sequence[Any]) -> None:
        if actor == "pw1":
            events.append({"event": "pw_precheck", "actor": "pw1"})

    def on_query(
        col_path: Path,
        filters: Sequence[Any],
        projection: Optional[List[str]],
        group: bool,
        rows: List[Any],
    ) -> None:
        if actor == "delete":
            if col_path[-1] == CHUNKS_COLLECTION:
                events.append({"event": "delete_list_chunks"})
            elif col_path[-1] == WRITES_COLLECTION:
                events.append({"event": "delete_list_writes"})

    def on_after_commit(ops: Sequence[Any], err: Optional[Exception]) -> None:
        if actor == "p1":
            events.append({"event": "put_flush", "actor": "p1", "db": snap_db()})
        elif actor == "pw1":
            events.append(
                {
                    "event": "pw_flush",
                    "actor": "pw1",
                    "db": snap_db(),
                    "rejected": err is not None,
                }
            )
        elif actor == "delete":
            events.append({"event": "delete_flush", "db": snap_db()})

    backend.on_get_all = on_get_all
    backend.on_query = on_query
    backend.on_after_commit = on_after_commit

    events.append({"event": "put_start", "actor": "p1", "chunked": False})
    saver.put(
        _cp_config("src"),
        _make_cp("cp1", {"x": "ok"}),
        CheckpointMetadata(tag="v1"),  # type: ignore[typeddict-unknown-key]
        {},
    )

    actor = "pw1"
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(langgraph_checkpoint_utils, "_MAX_INLINE_BYTES", 500)
        )
        stack.enter_context(
            patch.object(langgraph_checkpoint_utils, "_CHUNK_BYTES", 300)
        )
        events.append(
            {
                "event": "pw_start",
                "actor": "pw1",
                "entryLen": 1,
                "firstKey": "w1",
                "lastKey": "w1",
                "chunkedOnce": True,
            }
        )
        saver.put_writes(_cp_config("src", "cp1"), [("w1", "z" * 400)], "t1")

    actor = "delete"
    saver.delete_thread("src")
    assert sum(1 for e in events if e["event"] == "delete_flush") == 1

    return TraceCase(
        name="rw_chunked_write_delete",
        spec_dir="checkpoint",
        base_spec="CheckpointReadWrite.tla",
        trace_spec="TraceCheckpointReadWrite.tla",
        constants={
            "NONE": "NONE",
            "MaxCrashes": "0",
            "EnablePut": "TRUE",
            "EnablePutWrites": "TRUE",
            "EnableReader": "FALSE",
            "EnableListFilter": "FALSE",
            "EnableCopyThread": "FALSE",
            "EnableDelete": "TRUE",
            "AllowConcurrentDelete": "FALSE",
            "DeleteFitsOneBatch": "TRUE",
            "Values": '{"v1", "v2"}',
        },
        invariants=["SourceCpChunksComplete", "SourceWriteChunksComplete"],
        events=events,
    )


# ---------------------------------------------------------------------------
# 2. LifecycleOps trace
# ---------------------------------------------------------------------------


def _record_lc_lifecycle() -> TraceCase:
    backend = TracingFirestore()
    saver = FirestoreCheckpointSaver(client=FakeClient(backend))
    events: List[Dict[str, Any]] = []
    ns_map = {"": "root", "node:task1": "sub_call"}
    id_map = {"cp1": 1, "cp2": 2, "cp3": 3, "sc1": 1}
    enc_ns_map = {_encode_doc_id(k): v for k, v in ns_map.items()}
    mode = "put"
    prune_rem_ns: set[str] = set()
    prune_plan_started = False
    prune_seen_heads: Dict[str, Dict[str, Any]] = {}
    dt_rem_ns: set[str] = set()
    dfr_doomed_seen: Dict[str, set[int]] = {
        "root": set(),
        "sub_persist": set(),
        "sub_call": set(),
    }
    dfr_later_queries_left = 0

    def snap_cp_phantom() -> Tuple[Dict[str, List[Any]], Dict[str, List[bool]]]:
        cp: Dict[str, List[Any]] = {
            "root": [None, None, None],
            "sub_persist": [None, None, None],
            "sub_call": [None, None, None],
        }
        phantom: Dict[str, List[bool]] = {
            "root": [False, False, False],
            "sub_persist": [False, False, False],
            "sub_call": [False, False, False],
        }
        for path, data in backend.docs.items():
            if len(path) == 6 and path[4] == CHECKPOINTS_COLLECTION:
                ns = enc_ns_map[path[3]]
                cid = id_map[data["checkpoint_id"]]
                par_raw = data.get("parent_checkpoint_id")
                meta = saver.serde.loads_typed(
                    (data["metadata_type"], data["metadata_data"])
                )
                parents = meta.get("parents") or {}  # type: ignore[typeddict-item]
                rpar_raw = parents.get("")
                cp[ns][cid - 1] = {
                    "parent": id_map[par_raw] if par_raw else 0,
                    "rootParent": id_map[rpar_raw] if rpar_raw else 0,
                    "runId": str(data["run_id"]),
                    "deltaSnap": False,
                    "deltaRebuild": False,
                    "chunksPresent": True,
                }
        return cp, phantom

    def on_list_ids(col_path: Path, ids: List[str]) -> None:
        nonlocal prune_rem_ns, dt_rem_ns
        if mode == "prune" and col_path[-1] == NAMESPACES_COLLECTION:
            prune_rem_ns = {enc_ns_map[i] for i in ids}
            events.append({"event": "prune_start", "nsList": set(prune_rem_ns)})
        elif mode == "prune" and col_path[-1] == CHECKPOINTS_COLLECTION:
            events.append({"event": "prune_call_p2"})
        elif mode == "dt" and col_path[-1] == NAMESPACES_COLLECTION:
            dt_rem_ns = {enc_ns_map[i] for i in ids}
            events.append({"event": "dt_start", "nsList": set(dt_rem_ns)})
        elif mode == "dt" and col_path[-1] == CHECKPOINTS_COLLECTION:
            events.append({"event": "dt_scan_p2"})

    def on_query(
        col_path: Path,
        filters: Sequence[Any],
        projection: Optional[List[str]],
        group: bool,
        rows: List[Any],
    ) -> None:
        nonlocal prune_plan_started, dfr_later_queries_left
        if mode == "dfr" and group:
            for path, data, _ in rows:
                dfr_doomed_seen[enc_ns_map[path[3]]].add(id_map[data["checkpoint_id"]])
            dfr_later_queries_left = sum(1 for s in dfr_doomed_seen.values() if s)
            events.append(
                {
                    "event": "dfr_query_runs",
                    "doomed": {k: set(v) for k, v in dfr_doomed_seen.items()},
                }
            )
        elif mode == "dfr" and col_path[-1] == CHECKPOINTS_COLLECTION:
            events.append({"event": "dfr_query_later"})
            dfr_later_queries_left -= 1
            if dfr_later_queries_left == 0:
                events.append({"event": "dfr_query_later"})
                events.append({"event": "dfr_check_delta", "pc": "flush"})
        elif mode == "prune" and col_path[-1] == CHECKPOINTS_COLLECTION:
            ns = enc_ns_map[col_path[3]]
            if not prune_plan_started and ns in prune_rem_ns and projection is None:
                prune_rem_ns.remove(ns)
                if rows:
                    _, data, _ = rows[0]
                    meta = saver.serde.loads_typed(
                        (data["metadata_type"], data["metadata_data"])
                    )
                    parents = meta.get("parents") or {}  # type: ignore[typeddict-item]
                    prune_seen_heads[ns] = {
                        "id": id_map[data["checkpoint_id"]],
                        "rootParent": id_map[parents[""]] if parents.get("") else 0,
                    }
                events.append({"event": "prune_read_head", "nsList": set(prune_rem_ns)})
                if not prune_rem_ns:
                    events.append({"event": "prune_read_head", "nsList": set()})
                    root_id = prune_seen_heads.get("root", {}).get("id", 0)
                    calls = {
                        k
                        for k, h in prune_seen_heads.items()
                        if k == "sub_call" and root_id and h["rootParent"] < root_id
                    }
                    events.append({"event": "prune_check_delta", "calls": calls})
                    prune_plan_started = True
            elif projection is not None:
                root_id = prune_seen_heads.get("root", {}).get("id", 0)
                is_call = (
                    ns == "sub_call"
                    and root_id > 0
                    and prune_seen_heads[ns]["rootParent"] < root_id
                )
                pc = "flush_call_p1" if (is_call and rows) else "plan_next"
                if is_call and not rows:
                    pc = "call_p2"
                events.append({"event": "prune_plan_next", "pc": pc})
        elif mode == "dt" and col_path[-1] == CHECKPOINTS_COLLECTION:
            ns = enc_ns_map[col_path[3]]
            dt_rem_ns.discard(ns)
            events.append({"event": "dt_pick_ns", "pc": "flush_p1"})

    def on_after_commit(ops: Sequence[Any], err: Optional[Exception]) -> None:
        cp, phantom = snap_cp_phantom()
        if mode == "dfr":
            events.append({"event": "dfr_flush", "cp": cp, "phantom": phantom})
        elif mode == "prune":
            ev = (
                "prune_flush_call_p1"
                if events[-1]["event"]
                in (
                    "prune_plan_next",
                    "prune_flush_call_p1",
                )
                else "prune_flush_final"
            )
            events.append({"event": ev, "cp": cp, "phantom": phantom})
        elif mode == "dt":
            ev = (
                "dt_flush_p1"
                if events[-1]["event"]
                in (
                    "dt_pick_ns",
                    "dt_flush_p1",
                )
                else "dt_flush_final"
            )
            events.append({"event": ev, "cp": cp, "phantom": phantom})

    backend.on_list_ids = on_list_ids
    backend.on_query = on_query
    backend.on_after_commit = on_after_commit

    def put_cp(
        ns: str,
        cp_id: str,
        run_id: str,
        parent: Optional[str] = None,
        root_parent: Optional[str] = None,
    ) -> None:
        meta: Dict[str, Any] = {"run_id": run_id}
        if root_parent is not None:
            meta["parents"] = {"": root_parent}
        saver.put(
            _cp_config("t1", parent, ns),
            _make_cp(cp_id),
            cast(CheckpointMetadata, meta),
            {},
        )
        cp, _ = snap_cp_phantom()
        events.append({"event": "put", "ns": ns_map[ns], "cp": cp})

    put_cp("", "cp1", "r1")
    put_cp("node:task1", "sc1", "r2", root_parent="cp1")
    put_cp("", "cp2", "r1", parent="cp1")
    put_cp("", "cp3", "r2", parent="cp2")

    # Force 1 write per batch so delete_for_runs's newest-first commit order is
    # directly checked by TLC.
    with patch.object(langgraph_checkpoint_utils, "WRITE_BATCH_SIZE", 1):
        mode = "dfr"
        events.append({"event": "dfr_start", "targetRuns": {"r1"}})
        saver.delete_for_runs(["r1"])
        assert sum(1 for e in events if e["event"] == "dfr_flush") == 3

        mode = "prune"
        saver.prune(["t1"], strategy="keep_latest")
        events.append({"event": "prune_plan_next", "pc": "idle"})

        mode = "dt"
        saver.delete_thread("t1")
        events.append({"event": "dt_pick_ns", "pc": "idle"})

    assert not backend.docs
    return TraceCase(
        name="lc_dfr_prune_dt",
        spec_dir="checkpoint",
        base_spec="LifecycleOps.tla",
        trace_spec="TraceLifecycleOps.tla",
        constants={
            "NONE": "NONE",
            "MaxCpId": "3",
            "MaxCrashes": "0",
            "MaxOpsPerActor": "1",
            "AllowConcurrentPut": "FALSE",
            "AllowConcurrentMaint": "FALSE",
            "AllowForkOrOutOfOrder": "FALSE",
            "SplitRunQueries": "FALSE",
            "EnableDelta": "FALSE",
            "EnableSubgraph": "TRUE",
            "EnablePhantom": "FALSE",
            "EnableDeleteThread": "TRUE",
            "DeleteFitsOneBatch": "TRUE",
            "LexNsOrder": "TRUE",
            "AllowSecondSubAfterRoot": "FALSE",
        },
        invariants=[
            "NoDanglingParentClean",
            "NoMissingChunks",
            "NoFinishedSubgraphCallAfterPrune",
            "NoSurvivingTargetRunAfterDfr",
            "NeverPruneNewerThanHead",
            "PruneNeverHitsIncompleteHead",
            "NoMaintNotFound",
            "ThreadEmptyAfterDt",
        ],
        events=events,
    )


# ---------------------------------------------------------------------------
# 3. FirestoreStoreVectors trace
# ---------------------------------------------------------------------------


def _vec_snap(
    backend: FakeFirestore, vers: IdAllocator, item_id: str, max_vecs: int
) -> Tuple[Dict[str, Any], TlaRaw]:
    it_data = backend.docs.get((STORE_COL, item_id))
    if it_data is None:
        item_doc: Dict[str, Any] = {"present": False, "vecCount": 0, "vecVer": 0}
    else:
        raw_ver = it_data.get("vector_version")
        item_doc = {
            "present": True,
            "vecCount": int(it_data.get("vector_count", 0)),
            "vecVer": vers.get(raw_ver) if raw_ver else 0,
        }
    vecs: Dict[int, Dict[str, Any]] = {}
    for i in range(max_vecs):
        v_data = backend.docs.get((VEC_COL, _vector_id(item_id, i)))
        if v_data is None:
            vecs[i] = {"present": False, "ver": 0}
        else:
            vecs[i] = {"present": True, "ver": vers.get(v_data["version"])}
    vec_expr = (
        f"[i \\in 0..{max_vecs - 1} |-> "
        + "".join(
            f"IF i = {i} THEN {to_tla(vecs[i])} ELSE " for i in range(max_vecs - 1)
        )
        + f"{to_tla(vecs[max_vecs - 1])}]"
    )
    return item_doc, TlaRaw(vec_expr)


def _record_vec_put_search_delete() -> TraceCase:
    backend = TracingFirestore()
    store = FirestoreStore(client=FakeClient(backend), index=letter_index(["a", "b"]))
    vers = IdAllocator()
    item_id = _item_id(("ns",), "k1")
    events: List[Dict[str, Any]] = []
    actor_stack: List[str] = []
    hits_seen: List[Dict[str, int]] = []
    cached_snap_ver = 0
    inject_done = False

    def cur() -> str:
        return actor_stack[-1]

    orig_hit = langgraph_store_utils._hit

    def traced_hit(snapshot: Any) -> Any:
        hit = orig_hit(snapshot)
        idx = int(snapshot.id.rsplit(_KEY_MARK, 1)[1])
        hits_seen.append({"idx": idx, "ver": vers.get(hit.version)})
        return hit

    orig_rank = langgraph_store_utils._rank

    def traced_rank(hits: Any, snapshots: Any, op: Any, now: Any, omit: bool) -> Any:
        ranked = orig_rank(hits, snapshots, op, now, omit)
        k_val = backend.nearest_limits[-1]
        matched_ver = 0
        if ranked:
            matched_ver = vers.get((ranked[0][0].to_dict() or {})["vector_version"])
        stop = len(ranked) >= 1 or len(hits) < k_val or k_val >= 2
        events.append(
            {
                "event": "search_rank",
                "actor": "r1",
                "pc": "done" if stop else "query",
                "resultVer": matched_ver if stop else 0,
            }
        )
        return ranked

    orig_nearest = langgraph_store._items_to_read

    def traced_items_to_read(hits: Any, snapshots: Any) -> Any:
        nonlocal inject_done
        unread = orig_nearest(hits, snapshots)
        events.append(
            {
                "event": "search_query",
                "actor": "r1",
                "hits": list(hits_seen),
                "pc": "get_item" if unread else "rank",
            }
        )
        hits_seen.clear()
        if unread and not inject_done:
            inject_done = True
            actor_stack.append("w2")
            events.append(
                {
                    "event": "start_put",
                    "actor": "w2",
                    "vc": 2,
                    "initFill": 0,
                    "indexed": True,
                }
            )
            store.put(("ns",), "k1", {"a": "aaa", "b": "b"})
            actor_stack.pop()
        return unread

    def on_query(
        col_path: Path,
        filters: Sequence[Any],
        projection: Optional[List[str]],
        group: bool,
        rows: List[Any],
    ) -> None:
        if cur().startswith("w") and col_path[-1] == VEC_COL:
            events.append({"event": "query_leftover", "actor": cur()})

    def on_get_all(paths: Sequence[Path], found: Sequence[Any]) -> None:
        nonlocal cached_snap_ver
        if cur() == "r1":
            it_doc, _ = _vec_snap(backend, vers, item_id, 2)
            cached_snap_ver = it_doc["vecVer"]
            events.append({"event": "search_get_item", "actor": "r1", "snap": it_doc})

    def on_after_commit(ops: Sequence[Any], err: Optional[Exception]) -> None:
        assert err is None
        it_doc, v_docs = _vec_snap(backend, vers, item_id, 2)
        events.append(
            {
                "event": "final_flush",
                "actor": cur(),
                "itemDoc": it_doc,
                "vecDocs": v_docs,
            }
        )

    backend.on_query = on_query
    backend.on_get_all = on_get_all
    backend.on_after_commit = on_after_commit

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(langgraph_store, "_neighbor_count", lambda _: 1)
        )
        stack.enter_context(patch.object(langgraph_store, "MAX_NEAREST_NEIGHBORS", 2))
        stack.enter_context(patch.object(langgraph_store, "_hit", traced_hit))
        stack.enter_context(patch.object(langgraph_store, "_rank", traced_rank))
        stack.enter_context(
            patch.object(langgraph_store, "_items_to_read", traced_items_to_read)
        )

        # Put with 2 vectors, then overwrite with 1 vector (deletes leftover vec 1).
        actor_stack.append("w1")
        events.append(
            {
                "event": "start_put",
                "actor": "w1",
                "vc": 2,
                "initFill": 0,
                "indexed": True,
            }
        )
        store.put(("ns",), "k1", {"a": "aa", "b": "bb"})
        events.append(
            {
                "event": "start_put",
                "actor": "w1",
                "vc": 1,
                "initFill": 0,
                "indexed": True,
            }
        )
        store.put(("ns",), "k1", {"a": "aa"})
        actor_stack.pop()

        # Search hits ver 2; w2 writes ver 3 before get_all; search widens and matches ver 3.
        actor_stack.append("r1")
        events.append({"event": "start_search", "actor": "r1"})
        res = store.search(("ns",), query="aa", limit=1)
        actor_stack.pop()
        assert len(res) == 1 and res[0].key == "k1" and cached_snap_ver == 3

        # Delete item and both vectors in a single commit.
        actor_stack.append("w1")
        events.append(
            {"event": "start_delete", "actor": "w1", "initFill": 0, "indexed": True}
        )
        store.delete(("ns",), "k1")
        actor_stack.pop()

    assert not backend.docs
    return TraceCase(
        name="vec_put_search_delete",
        spec_dir="store",
        base_spec="FirestoreStoreVectors.tla",
        trace_spec="TraceFirestoreStoreVectors.tla",
        constants={
            "Writers": '{"w1", "w2"}',
            "Readers": '{"r1"}',
            "MAX_VECS": "2",
            "MAX_VER": "3",
            "BATCH_CAP": "4",
            "MAX_INIT_FILL": "0",
            "K_INIT": "1",
            "K_MAX": "2",
            "AllowCrash": "FALSE",
            "AllowUnindexed": "FALSE",
        },
        invariants=[
            "InvTypeOK",
            "InvQuiescentVectorCompleteness",
            "InvCrashSafeVectorCompleteness",
            "InvSearchVersionIntegrity",
            "InvSearchNoFalseMiss",
        ],
        events=events,
        uses_none=False,
    )


# ---------------------------------------------------------------------------
# 4. FirestoreStoreTTL traces
# ---------------------------------------------------------------------------


def _ttl_snap(
    backend: FakeFirestore,
    vers: IdAllocator,
    uts: IdAllocator,
    item_ids: Sequence[str],
    max_vecs: int,
) -> Tuple[List[Dict[str, Any]], List[TlaRaw]]:
    items: List[Dict[str, Any]] = []
    vecs_all: List[TlaRaw] = []
    for iid in item_ids:
        path = (STORE_COL, iid)
        data = backend.docs.get(path)
        if data is None:
            items.append(
                {
                    "present": False,
                    "vecCount": 0,
                    "vecVer": 0,
                    "hasTtlMin": False,
                    "ttlMin": 0,
                    "hasExp": False,
                    "exp": 0,
                    "ut": 0,
                }
            )
        else:
            ttl_raw = data.get("ttl_minutes")
            exp_raw = data.get("expires_at")
            raw_ver = data.get("vector_version")
            items.append(
                {
                    "present": True,
                    "vecCount": int(data.get("vector_count", 0)),
                    "vecVer": vers.get(raw_ver) if raw_ver else 0,
                    "hasTtlMin": ttl_raw is not None,
                    "ttlMin": int(ttl_raw) if ttl_raw is not None else 0,
                    "hasExp": exp_raw is not None,
                    "exp": (
                        int((exp_raw - BASE_TIME).total_seconds() // 60)
                        if exp_raw is not None
                        else 0
                    ),
                    "ut": uts.get(backend.times_of(path)[1]),
                }
            )
        if max_vecs == 0:
            vecs_all.append(TlaRaw("[i \\in {} |-> 0]"))
        else:
            v_map: Dict[int, Dict[str, Any]] = {}
            for i in range(max_vecs):
                vpath = (VEC_COL, _vector_id(iid, i))
                vdata = backend.docs.get(vpath)
                if vdata is None:
                    v_map[i] = {
                        "present": False,
                        "ver": 0,
                        "hasExp": False,
                        "exp": 0,
                        "ut": 0,
                    }
                else:
                    exp_raw = vdata.get("expires_at")
                    v_map[i] = {
                        "present": True,
                        "ver": vers.get(vdata["version"]),
                        "hasExp": exp_raw is not None,
                        "exp": (
                            int((exp_raw - BASE_TIME).total_seconds() // 60)
                            if exp_raw is not None
                            else 0
                        ),
                        "ut": uts.get(backend.times_of(vpath)[1]),
                    }
            expr = (
                f"[i \\in 0..{max_vecs - 1} |-> "
                + "".join(
                    f"IF i = {i} THEN {to_tla(v_map[i])} ELSE "
                    for i in range(max_vecs - 1)
                )
                + f"{to_tla(v_map[max_vecs - 1])}]"
            )
            vecs_all.append(TlaRaw(expr))
    return items, vecs_all


def _record_ttl_refresh_conflict() -> TraceCase:
    backend = TracingFirestore()
    store = FirestoreStore(
        client=FakeClient(backend),
        index=letter_index(["a"]),
        ttl={"refresh_on_read": True, "default_ttl": 2},
    )
    vers, uts = IdAllocator(), IdAllocator()
    iid = _item_id(("ns",), "k1")
    events: List[Dict[str, Any]] = []
    clock = 0
    actor_stack: List[str] = []
    conflict_mode: Optional[str] = None

    def cur() -> str:
        return actor_stack[-1]

    def on_query(
        col_path: Path,
        filters: Sequence[Any],
        projection: Optional[List[str]],
        group: bool,
        rows: List[Any],
    ) -> None:
        if cur().startswith("w") and col_path[-1] == VEC_COL:
            events.append({"event": "writer_query_leftover", "actor": cur()})

    def on_get_all(paths: Sequence[Path], found: Sequence[Any]) -> None:
        if cur().startswith("r"):
            if any(
                e["event"] == "refresh_flush" and e["actor"] == cur() for e in events
            ):
                # Check if item is still present with original update_time via next step.
                return
            events.append({"event": "start_read", "actor": cur(), "k": 1})

    def on_before_commit(ops: Sequence[Any]) -> None:
        nonlocal conflict_mode
        if cur().startswith("r") and conflict_mode == "overwrite_permanent":
            conflict_mode = None
            actor_stack.append("w2")
            events.append(
                {
                    "event": "start_put",
                    "actor": "w2",
                    "k": 1,
                    "vc": 1,
                    "hasTtl": False,
                    "ttlMin": 0,
                }
            )
            store.put(("ns",), "k1", {"a": "aa"}, ttl=None)
            actor_stack.pop()
        elif cur().startswith("r") and conflict_mode == "bg_expire_vec":
            conflict_mode = None
            vpath = (VEC_COL, _vector_id(iid, 0))
            backend.docs.pop(vpath, None)
            backend.times.pop(vpath, None)
            _, vecs = _ttl_snap(backend, vers, uts, [iid], 1)
            events.append({"event": "bg_expire_vec", "k": 1, "idx": 0, "vecDocs": vecs})

    def on_after_commit(ops: Sequence[Any], err: Optional[Exception]) -> None:
        items, vecs = _ttl_snap(backend, vers, uts, [iid], 1)
        if cur().startswith("w"):
            assert err is None
            events.append(
                {
                    "event": "writer_final_flush",
                    "actor": cur(),
                    "itemDoc": items,
                    "vecDocs": vecs,
                }
            )
        elif cur().startswith("r"):
            events.append(
                {
                    "event": "refresh_flush",
                    "actor": cur(),
                    "itemDoc": items,
                    "vecDocs": vecs,
                    "pc": "refresh_lookup" if err is not None else "idle",
                }
            )

    orig_unch = langgraph_store_utils._unchanged_refreshes

    def traced_unch(refreshes: Any, update_times: Any) -> Any:
        rem = orig_unch(refreshes, update_times)
        events.append(
            {
                "event": "refresh_lookup",
                "actor": cur(),
                "pc": "idle" if not rem else "refresh_flush",
            }
        )
        return rem

    backend.on_query = on_query
    backend.on_get_all = on_get_all
    backend.on_before_commit = on_before_commit
    backend.on_after_commit = on_after_commit

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                langgraph_store,
                "_utcnow",
                side_effect=lambda: BASE_TIME + timedelta(minutes=clock),
            )
        )
        stack.enter_context(
            patch.object(langgraph_store, "_unchanged_refreshes", traced_unch)
        )

        # t=0: put k1 with ttl=2 (exp=2).
        actor_stack.append("w1")
        events.append(
            {
                "event": "start_put",
                "actor": "w1",
                "k": 1,
                "vc": 1,
                "hasTtl": True,
                "ttlMin": 2,
            }
        )
        store.put(("ns",), "k1", {"a": "aa"}, ttl=2)
        actor_stack.pop()

        # t=1: r1 reads k1; w2 overwrites as permanent before refresh commits.
        clock = 1
        events.append({"event": "tick", "clock": 1})
        conflict_mode = "overwrite_permanent"
        actor_stack.append("r1")
        assert store.get(("ns",), "k1", refresh_ttl=True) is not None
        actor_stack.pop()
        assert "expires_at" not in backend.docs[(STORE_COL, iid)]

        # t=1: put k1 with ttl=1 (exp=2).
        actor_stack.append("w1")
        events.append(
            {
                "event": "start_put",
                "actor": "w1",
                "k": 1,
                "vc": 1,
                "hasTtl": True,
                "ttlMin": 1,
            }
        )
        store.put(("ns",), "k1", {"a": "aa"}, ttl=1)
        actor_stack.pop()

        # t=2: r2 reads k1; bg TTL deletes vec 0 before refresh; r2 retries item only.
        clock = 2
        events.append({"event": "tick", "clock": 2})
        conflict_mode = "bg_expire_vec"
        actor_stack.append("r2")
        assert store.get(("ns",), "k1", refresh_ttl=True) is not None
        actor_stack.pop()

    return TraceCase(
        name="ttl_refresh_conflict",
        spec_dir="store",
        base_spec="FirestoreStoreTTL.tla",
        trace_spec="TraceFirestoreStoreTTL.tla",
        constants={
            "NONE": "NONE",
            "NUM_KEYS": "1",
            "Writers": '{"w1", "w2"}',
            "Readers": '{"r1", "r2"}',
            "Sweepers": "{}",
            "MAX_VECS": "1",
            "MAX_TIME": "2",
            "TTL_CHOICES": "{1, 2}",
            "MAX_PUTS": "3",
            "MAX_DELS": "0",
            "MAX_READS": "2",
            "MAX_SWEEPS": "0",
            "BATCH_CAP": "4",
            "SWEEP_PAGE_SIZE": "4",
            "OmitExpired": "FALSE",
            "AllowBgTTL": "TRUE",
            "AllowNoTtlPut": "TRUE",
            "ReaderIndexed": "TRUE",
        },
        invariants=[
            "InvNoReaderError",
            "InvNoTtlOnPermanentItem",
            "InvNoExpiryRegressionSameVer",
            "InvNoExpiryRegressionNewVer",
        ],
        events=events,
    )


def _record_ttl_sweep_paging() -> TraceCase:
    backend = TracingFirestore()
    store = FirestoreStore(client=FakeClient(backend), ttl={"default_ttl": 1})
    vers, uts = IdAllocator(), IdAllocator()
    iid1 = _item_id(("ns",), "k1")
    iid2 = _item_id(("ns",), "k2")
    assert iid1 < iid2
    events: List[Dict[str, Any]] = []
    clock = 0
    actor_stack: List[str] = []
    injected_overwrite = False

    def cur() -> str:
        return actor_stack[-1]

    def on_query(
        col_path: Path,
        filters: Sequence[Any],
        projection: Optional[List[str]],
        group: bool,
        rows: List[Any],
    ) -> None:
        if cur() == "s1":
            events.append(
                {
                    "event": "sweep_query",
                    "actor": "s1",
                    "pc": "sweep_commit" if rows else "idle",
                    "pageLen": len(rows),
                }
            )

    def on_before_commit(ops: Sequence[Any]) -> None:
        nonlocal injected_overwrite
        if cur() == "s1" and not injected_overwrite:
            injected_overwrite = True
            actor_stack.append("w2")
            events.append(
                {
                    "event": "start_put",
                    "actor": "w2",
                    "k": 1,
                    "vc": 0,
                    "hasTtl": True,
                    "ttlMin": 1,
                }
            )
            events.append({"event": "writer_query_leftover", "actor": "w2"})
            store.put(("ns",), "k1", {"v": 99}, ttl=1)
            actor_stack.pop()

    def on_after_commit(ops: Sequence[Any], err: Optional[Exception]) -> None:
        items, vecs = _ttl_snap(backend, vers, uts, [iid1, iid2], 0)
        if cur().startswith("w"):
            assert err is None
            events.append(
                {
                    "event": "writer_final_flush",
                    "actor": cur(),
                    "itemDoc": items,
                    "vecDocs": vecs,
                }
            )
        elif cur() == "s1":
            events.append(
                {
                    "event": "sweep_delete_commit",
                    "actor": "s1",
                    "itemDoc": items,
                    "vecDocs": vecs,
                    "pc": "sweep_lookup" if err is not None else "sweep_query",
                }
            )

    orig_unch = langgraph_store_utils._unchanged

    def traced_unch(snapshots: Any, update_times: Any) -> Any:
        rem = orig_unch(snapshots, update_times)
        events.append(
            {
                "event": "sweep_lookup",
                "actor": "s1",
                "pc": "sweep_commit" if rem else "sweep_query",
                "pageLen": len(rem),
            }
        )
        return rem

    backend.on_query = on_query
    backend.on_before_commit = on_before_commit
    backend.on_after_commit = on_after_commit

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(langgraph_store, "WRITE_BATCH_SIZE", 1))
        stack.enter_context(
            patch.object(
                langgraph_store,
                "_utcnow",
                side_effect=lambda: BASE_TIME + timedelta(minutes=clock),
            )
        )
        stack.enter_context(patch.object(langgraph_store, "_unchanged", traced_unch))

        actor_stack.append("w1")
        for k_idx, key in ((1, "k1"), (2, "k2")):
            events.append(
                {
                    "event": "start_put",
                    "actor": "w1",
                    "k": k_idx,
                    "vc": 0,
                    "hasTtl": True,
                    "ttlMin": 1,
                }
            )
            events.append({"event": "writer_query_leftover", "actor": "w1"})
            store.put(("ns",), key, {"v": k_idx}, ttl=1)
        actor_stack.pop()

        clock = 1
        events.append({"event": "tick", "clock": 1})
        actor_stack.append("s1")
        events.append({"event": "start_sweep", "actor": "s1"})
        deleted = store.sweep_ttl()
        actor_stack.pop()
        assert deleted == 1

    return TraceCase(
        name="ttl_sweep_paging",
        spec_dir="store",
        base_spec="FirestoreStoreTTL.tla",
        trace_spec="TraceFirestoreStoreTTL.tla",
        constants={
            "NONE": "NONE",
            "NUM_KEYS": "2",
            "Writers": '{"w1", "w2"}',
            "Readers": "{}",
            "Sweepers": '{"s1"}',
            "MAX_VECS": "0",
            "MAX_TIME": "1",
            "TTL_CHOICES": "{1}",
            "MAX_PUTS": "3",
            "MAX_DELS": "0",
            "MAX_READS": "0",
            "MAX_SWEEPS": "1",
            "BATCH_CAP": "1",
            "SWEEP_PAGE_SIZE": "1",
            "OmitExpired": "FALSE",
            "AllowBgTTL": "FALSE",
            "AllowNoTtlPut": "FALSE",
            "ReaderIndexed": "FALSE",
        },
        invariants=[
            "InvNoSweeperError",
            "InvSweepCompleteness",
            "InvSweepNeverDeletesLiveItem",
            "InvUnindexedSkipsVectors",
        ],
        events=events,
    )


# ---------------------------------------------------------------------------
# Negative tampered traces (prove TLC rejects real regressions)
# ---------------------------------------------------------------------------


def _tampered_cases(cases: Sequence[TraceCase]) -> List[TraceCase]:
    by_name = {c.name: c for c in cases}
    bad: List[TraceCase] = []

    # 1. Swap copy_read_writes and copy_read_chunks.
    rw = copy.deepcopy(by_name["rw_core_copy_list"])
    rw.name = "neg_rw_copy_order"
    rw.expect_pass = False
    i_w = next(i for i, e in enumerate(rw.events) if e["event"] == "copy_read_writes")
    i_c = next(i for i, e in enumerate(rw.events) if e["event"] == "copy_read_chunks")
    rw.events[i_w], rw.events[i_c] = rw.events[i_c], rw.events[i_w]
    bad.append(rw)

    # 2. Reverse delete_for_runs deletion commits (oldest-first instead of newest-first).
    lc = copy.deepcopy(by_name["lc_dfr_prune_dt"])
    lc.name = "neg_lc_dfr_order"
    lc.expect_pass = False
    flushes = [i for i, e in enumerate(lc.events) if e["event"] == "dfr_flush"]
    lc.events[flushes[1]], lc.events[flushes[2]] = (
        lc.events[flushes[2]],
        lc.events[flushes[1]],
    )
    bad.append(lc)

    # 3. Corrupt itemDoc.vecVer on first vector commit.
    vec = copy.deepcopy(by_name["vec_put_search_delete"])
    vec.name = "neg_vec_corrupt_ver"
    vec.expect_pass = False
    first_flush = next(e for e in vec.events if e["event"] == "final_flush")
    first_flush["itemDoc"]["vecVer"] = 2
    bad.append(vec)

    # 4. Drop page-2 sweep_delete_commit (simulating stopping after empty unchanged page).
    ttl = copy.deepcopy(by_name["ttl_sweep_paging"])
    ttl.name = "neg_ttl_drop_page2"
    ttl.expect_pass = False
    del_idx = next(
        i
        for i, e in enumerate(ttl.events)
        if e["event"] == "sweep_delete_commit" and e["pc"] == "sweep_query"
    )
    ttl.events.pop(del_idx)
    bad.append(ttl)

    return bad


def run_trace_case(jar: pathlib.Path, case: TraceCase) -> Tuple[bool, str]:
    """Emit TraceData.tla and replay `case` with single-worker TLC."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"tlc_trace_{case.name}_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        meta_dir = tmp_dir / "meta"
        meta_dir.mkdir()
        src_dir = SPECS_DIR / case.spec_dir
        shutil.copy2(src_dir / case.base_spec, tmp_dir / case.base_spec)
        shutil.copy2(src_dir / case.trace_spec, tmp_dir / case.trace_spec)

        header = "RawTrace(nil)" if case.uses_none else "Trace"
        body = ",\n    ".join(to_tla(ev) for ev in case.events)
        trace_data = (
            "--------------------------- MODULE TraceData ---------------------------\n"
            "EXTENDS Naturals\n"
            f"{header} == <<\n    {body}\n>>\n"
            "========================================================================\n"
        )
        (tmp_dir / "TraceData.tla").write_text(trace_data, encoding="utf-8")

        cfg_lines = ["SPECIFICATION TraceSpec", "CONSTANTS"]
        for k, v in case.constants.items():
            cfg_lines.append(f"    {k} = {v}")
        if case.invariants:
            cfg_lines.append("INVARIANTS")
            for inv in case.invariants:
                cfg_lines.append(f"    {inv}")
        cfg_lines.extend(["PROPERTIES", "    TraceMatched"])
        (tmp_dir / "Trace.cfg").write_text(
            "\n".join(cfg_lines) + "\n", encoding="utf-8"
        )

        command = [
            "java",
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-cleanup",
            "-nowarning",
            "-noGenerateSpecTE",
            "-workers",
            "1",
            "-metadir",
            str(meta_dir),
            "-config",
            "Trace.cfg",
            case.trace_spec,
        ]
        try:
            result = subprocess.run(
                command,
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT after 120s"

    elapsed = time.monotonic() - start
    output = result.stdout + "\n" + result.stderr
    match = STATES_RE.search(output)
    states = f"{match.group(2)} distinct" if match else "?"
    ok_tlc = result.returncode == 0 and "Error:" not in output
    if case.expect_pass:
        if ok_tlc:
            return (
                True,
                f"PASS  {elapsed:4.1f}s  {len(case.events):2d} events  ({states})",
            )
        lines = output.strip().splitlines()
        errors = [line for line in lines if line.startswith("Error:")][:5]
        tail = "\n".join(lines[-20:])
        return (
            False,
            f"FAIL (rc={result.returncode})  {elapsed:4.1f}s\n"
            + "\n".join(errors)
            + f"\n...\n{tail}",
        )
    if not ok_tlc:
        return (
            True,
            f"REJ   {elapsed:4.1f}s  rc={result.returncode} (tampered trace rejected)",
        )
    return False, f"FAIL  {elapsed:4.1f}s  tampered trace unexpectedly passed!"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jar",
        default=os.environ.get("TLC_JAR", ""),
        help="Path to tla2tools.jar (or set TLC_JAR).",
    )
    args = parser.parse_args(argv)
    if not args.jar:
        print("Pass --jar /path/to/tla2tools.jar or set TLC_JAR.", file=sys.stderr)
        return 2
    jar = pathlib.Path(args.jar).resolve()
    if not jar.is_file():
        print(f"TLC jar not found: {jar}", file=sys.stderr)
        return 2

    positive = [
        _record_rw_core(),
        _record_rw_chunked_write_delete(),
        _record_lc_lifecycle(),
        _record_vec_put_search_delete(),
        _record_ttl_refresh_conflict(),
        _record_ttl_sweep_paging(),
    ]
    cases = [*positive, *_tampered_cases(positive)]

    failed = 0
    for case in cases:
        ok, summary = run_trace_case(jar, case)
        print(f"{case.name:28s} {summary}", flush=True)
        if not ok:
            failed += 1
    print(f"\n{len(cases) - failed}/{len(cases)} trace checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
