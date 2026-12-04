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

"""LangGraph checkpointer backed by Google Cloud Firestore."""

from __future__ import annotations

import asyncio
import hashlib
import random
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, cast
from urllib.parse import quote

from google.api_core.exceptions import AlreadyExists
from google.cloud import firestore  # type: ignore
from google.cloud.firestore_v1.base_query import FieldFilter  # type: ignore
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

from .common import async_client_with_user_agent, client_with_user_agent
from .version import __version__

if TYPE_CHECKING:
    from google.cloud.firestore import AsyncClient, Client  # type: ignore

USER_AGENT = "langchain-google-firestore-python:checkpoint/" + __version__
DEFAULT_COLLECTION = "LangGraphCheckpoints"
NAMESPACES_COLLECTION = "langgraph_namespaces"
CHECKPOINTS_COLLECTION = "langgraph_checkpoints"
WRITES_COLLECTION = "langgraph_writes"
CHUNKS_COLLECTION = "langgraph_chunks"

WRITE_BATCH_SIZE = 500
LIST_PAGE_SIZE = 20
FILTER_SCAN_PAGE_SIZE = 100

# Firestore rejects documents over 1 MiB and API requests over 10 MiB. The
# limits below leave room for document names and the small bookkeeping fields.
_MAX_INLINE_BYTES = 900_000
_CHUNK_BYTES = 900_000
_MAX_BATCH_BYTES = 8_000_000
_MAX_ENCODED_DOC_ID_BYTES = 1000

_METADATA_FIELDS = ["checkpoint_id", "metadata_type", "metadata_data"]
_DOCUMENT_ID_FIELD = "__name__"

# (kind, document reference, document data); kind is "set", "create" or "delete".
_Op = Tuple[str, Any, Optional[Dict[str, Any]]]
# (write once, write reference, write document, [(chunk reference, chunk document)])
_WriteEntry = Tuple[bool, Any, Dict[str, Any], List[Tuple[Any, Dict[str, Any]]]]


def _encode_doc_id(raw: str) -> str:
    """Encode an arbitrary string into a valid, non-reserved Firestore doc ID."""
    encoded = "id_" + quote(raw, safe="")
    if len(encoded.encode("utf-8")) > _MAX_ENCODED_DOC_ID_BYTES:
        return "sha256_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return encoded


def _encode_write_id(task_id: str, idx: int) -> str:
    """Build a collision-free Firestore doc ID for a (task_id, idx) write."""
    return _encode_doc_id(f"{quote(task_id, safe='')}:{idx}")


def _split_chunks(data: bytes) -> List[bytes]:
    """Split a serialized value into pieces that each fit in one document."""
    return [data[i : i + _CHUNK_BYTES] for i in range(0, len(data), _CHUNK_BYTES)]


def _checkpoint_chunk_refs(cp_ref: Any, count: int) -> List[Any]:
    """References of the chunk documents holding a checkpoint's payload."""
    chunks = cp_ref.collection(CHUNKS_COLLECTION)
    return [chunks.document(f"cp_{index:06d}") for index in range(count)]


def _write_chunk_refs(cp_ref: Any, write_doc_id: str, count: int) -> List[Any]:
    """References of the chunk documents holding one pending write's value."""
    chunks = cp_ref.collection(CHUNKS_COLLECTION)
    return [chunks.document(f"{write_doc_id}_{index:06d}") for index in range(count)]


def _join_chunks(refs: Sequence[Any], chunk_data: Dict[str, bytes], what: str) -> bytes:
    """Reassemble a chunked value, failing loudly if any piece is missing."""
    parts: List[bytes] = []
    for ref in refs:
        if ref.id not in chunk_data:
            raise RuntimeError(
                f"{what} is incomplete: chunk document '{ref.id}' is missing. "
                "The value was only partially written or partially deleted."
            )
        parts.append(chunk_data[ref.id])
    return b"".join(parts)


def _op_bytes(data: Optional[Dict[str, Any]]) -> int:
    """Rough request size of one write, used to keep batches under the limit."""
    size = 512
    if data:
        for value in data.values():
            if isinstance(value, (bytes, str)):
                size += len(value)
    return size


def _apply_ops(batch: Any, ops: Sequence[_Op]) -> None:
    for kind, ref, data in ops:
        if kind == "delete":
            batch.delete(ref)
        elif kind == "create":
            batch.create(ref, data)
        else:
            batch.set(ref, data)


def _keys_only(collection: Any) -> Any:
    """Query the documents of a collection without fetching their fields.

    Listing documents can return their contents, and a page of chunk documents
    is larger than some clients accept in one response.
    """
    return collection.select([_DOCUMENT_ID_FIELD])


class _BatchWriter:
    """Commits buffered writes in order, in batches that fit the API limits."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._ops: List[_Op] = []
        self._bytes = 0

    def add(self, kind: str, ref: Any, data: Optional[Dict[str, Any]] = None) -> None:
        size = _op_bytes(data)
        if self._ops and (
            len(self._ops) >= WRITE_BATCH_SIZE or self._bytes + size > _MAX_BATCH_BYTES
        ):
            self.flush()
        self._ops.append((kind, ref, data))
        self._bytes += size

    def flush(self) -> None:
        if not self._ops:
            return
        batch = self._client.batch()
        _apply_ops(batch, self._ops)
        self._ops = []
        self._bytes = 0
        batch.commit()


class _AsyncBatchWriter:
    """Async counterpart of `_BatchWriter`."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._ops: List[_Op] = []
        self._bytes = 0

    async def add(
        self, kind: str, ref: Any, data: Optional[Dict[str, Any]] = None
    ) -> None:
        size = _op_bytes(data)
        if self._ops and (
            len(self._ops) >= WRITE_BATCH_SIZE or self._bytes + size > _MAX_BATCH_BYTES
        ):
            await self.flush()
        self._ops.append((kind, ref, data))
        self._bytes += size

    async def flush(self) -> None:
        if not self._ops:
            return
        batch = self._client.batch()
        _apply_ops(batch, self._ops)
        self._ops = []
        self._bytes = 0
        await batch.commit()


def _matches_metadata_filter(
    metadata: CheckpointMetadata,
    filter_criteria: Optional[Dict[str, Any]],
) -> bool:
    """Return True if metadata satisfies every exact-match filter criterion."""
    if not filter_criteria:
        return True
    return all(
        cast(Dict[str, Any], metadata).get(key) == value
        for key, value in filter_criteria.items()
    )


def _accept(
    serde: SerializerProtocol,
    data: Dict[str, Any],
    before_id: Optional[str],
    filter_criteria: Optional[Dict[str, Any]],
) -> Optional[CheckpointMetadata]:
    """Return a listed checkpoint's metadata, or None if it is filtered out."""
    if before_id is not None and data["checkpoint_id"] >= before_id:
        return None
    metadata: CheckpointMetadata = serde.loads_typed(
        (data["metadata_type"], data["metadata_data"])
    )
    if not _matches_metadata_filter(metadata, filter_criteria):
        return None
    return metadata


def _list_bounds(
    config: Optional[RunnableConfig], before: Optional[RunnableConfig]
) -> Tuple[Optional[str], Optional[str]]:
    """Extract the exact checkpoint ID and the `before` cursor of a listing."""
    target_id = (config or {}).get("configurable", {}).get("checkpoint_id")
    before_id = (before or {}).get("configurable", {}).get("checkpoint_id")
    return target_id, before_id


def _page_size(
    filter_criteria: Optional[Dict[str, Any]], remaining: Optional[int]
) -> int:
    if filter_criteria:
        return FILTER_SCAN_PAGE_SIZE
    if remaining is None:
        return LIST_PAGE_SIZE
    return min(LIST_PAGE_SIZE, remaining)


def _checkpoint_page_query(
    checkpoints: Any, cursor: Optional[str], page_size: int, metadata_only: bool
) -> Any:
    """Query one page of checkpoints, newest first, older than `cursor`."""
    query = checkpoints.order_by("checkpoint_id", direction=firestore.Query.DESCENDING)
    if cursor is not None:
        query = query.where(filter=FieldFilter("checkpoint_id", "<", cursor))
    if metadata_only:
        query = query.select(_METADATA_FIELDS)
    return query.limit(page_size)


def _pending_chunk_refs(
    cp_ref: Any, rows: Sequence[Tuple[str, Dict[str, Any]]]
) -> List[Any]:
    """References of every chunk document needed by a checkpoint's writes."""
    refs: List[Any] = []
    for doc_id, data in rows:
        refs.extend(_write_chunk_refs(cp_ref, doc_id, data.get("chunk_count", 0)))
    return refs


def _decode_pending_writes(
    serde: SerializerProtocol,
    cp_ref: Any,
    rows: Sequence[Tuple[str, Dict[str, Any]]],
    chunk_data: Dict[str, bytes],
) -> List[PendingWrite]:
    """Order pending writes by (task_path, task_id, idx) and decode them."""
    ordered = sorted(
        rows,
        key=lambda row: (row[1].get("task_path", ""), row[1]["task_id"], row[1]["idx"]),
    )
    pending: List[PendingWrite] = []
    for doc_id, data in ordered:
        count = data.get("chunk_count", 0)
        if count:
            value = _join_chunks(
                _write_chunk_refs(cp_ref, doc_id, count),
                chunk_data,
                f"Pending write '{doc_id}'",
            )
        else:
            value = data["value_data"]
        pending.append(
            (
                data["task_id"],
                data["channel"],
                serde.loads_typed((data["value_type"], value)),
            )
        )
    return pending


def _build_checkpoint_tuple(
    serde: SerializerProtocol,
    data: Dict[str, Any],
    payload: bytes,
    pending_writes: List[PendingWrite],
    metadata: Optional[CheckpointMetadata] = None,
) -> CheckpointTuple:
    """Assemble a CheckpointTuple from a checkpoint document and its parts."""
    thread_id: str = data["thread_id"]
    checkpoint_ns: str = data["checkpoint_ns"]
    parent_checkpoint_id: Optional[str] = data.get("parent_checkpoint_id")

    checkpoint = cast(Checkpoint, serde.loads_typed((data["checkpoint_type"], payload)))
    resolved_metadata: CheckpointMetadata = (
        metadata
        if metadata is not None
        else serde.loads_typed((data["metadata_type"], data["metadata_data"]))
    )
    parent_config: Optional[RunnableConfig] = (
        {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": parent_checkpoint_id,
            }
        }
        if parent_checkpoint_id
        else None
    )
    return CheckpointTuple(
        config={
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": data["checkpoint_id"],
            }
        },
        checkpoint=checkpoint,
        metadata=resolved_metadata,
        parent_config=parent_config,
        pending_writes=pending_writes,
    )


class FirestoreCheckpointSaver(BaseCheckpointSaver[str]):
    """LangGraph checkpointer backed by Google Cloud Firestore (Native mode).

    Every checkpoint is self-contained: one document holds the whole serialized
    checkpoint, including its channel values, and nothing is shared between
    checkpoints. Pending writes live in a subcollection of their checkpoint::

        {collection}/{thread}/langgraph_namespaces/{checkpoint_ns}/
          langgraph_checkpoints/{checkpoint_id}
            langgraph_writes/{task_id and index}
            langgraph_chunks/{chunk}

    A value that would not fit in a single Firestore document (1 MiB) is split
    across `langgraph_chunks` documents and reassembled on read. The checkpoint
    document is always written last, so a checkpoint is never visible before
    all of its chunks are stored.

    No documents are written for threads or namespaces; they exist only as
    path segments.

    `put`, `put_writes`, `get_tuple`, `list`, `delete_thread` and
    `copy_thread` are implemented. `prune` and `delete_for_runs` are not.

    Args:
        collection: Top-level Firestore collection that holds the checkpoints.
        client: Synchronous Firestore client. When only this client is given,
            the asynchronous methods run on it in a worker thread.
        async_client: Asynchronous Firestore client. When only this client is
            given, the synchronous methods raise `RuntimeError`.
        serde: Serializer for checkpoints and values. Defaults to LangGraph's
            `JsonPlusSerializer`.

    If neither client is given, default clients are created on first use.
    """

    def __init__(
        self,
        collection: str = DEFAULT_COLLECTION,
        client: Optional[Client] = None,
        async_client: Optional[AsyncClient] = None,
        serde: Optional[SerializerProtocol] = None,
    ) -> None:
        super().__init__(serde=serde)
        self.collection_name = collection
        self._has_sync_client = client is not None
        self._has_async_client = async_client is not None
        self._client: Optional[Client] = (
            client_with_user_agent(USER_AGENT, client) if client is not None else None
        )
        self._async_client: Optional[AsyncClient] = (
            async_client_with_user_agent(USER_AGENT, async_client)
            if async_client is not None
            else None
        )

    @property
    def client(self) -> Client:
        """The synchronous Firestore client."""
        if self._client is None:
            if self._has_async_client:
                raise RuntimeError(
                    "This FirestoreCheckpointSaver was created with only "
                    "`async_client`, so its synchronous methods are unavailable. "
                    "Pass `client=` as well to use them."
                )
            self._client = client_with_user_agent(USER_AGENT, None)
        return self._client

    @property
    def async_client(self) -> AsyncClient:
        """The asynchronous Firestore client."""
        if self._async_client is None:
            if self._has_sync_client:
                raise RuntimeError(
                    "This FirestoreCheckpointSaver was created with only "
                    "`client`; its asynchronous methods run on that client in a "
                    "worker thread. Pass `async_client=` to use an async client."
                )
            self._async_client = async_client_with_user_agent(USER_AGENT, None)
        return self._async_client

    def _use_sync_in_thread(self) -> bool:
        """Whether async methods should delegate to the sync client."""
        return self._has_sync_client and not self._has_async_client

    def _thread_ref(self, firestore_client: Any, thread_id: str) -> Any:
        return firestore_client.collection(self.collection_name).document(
            _encode_doc_id(thread_id)
        )

    def _namespace_ref(
        self, firestore_client: Any, thread_id: str, checkpoint_ns: str
    ) -> Any:
        return (
            self._thread_ref(firestore_client, thread_id)
            .collection(NAMESPACES_COLLECTION)
            .document(_encode_doc_id(checkpoint_ns))
        )

    def _checkpoints(
        self, firestore_client: Any, thread_id: str, checkpoint_ns: str
    ) -> Any:
        return self._namespace_ref(
            firestore_client, thread_id, checkpoint_ns
        ).collection(CHECKPOINTS_COLLECTION)

    def _checkpoint_ops(
        self,
        firestore_client: Any,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
    ) -> Tuple[RunnableConfig, List[_Op]]:
        """Build the writes that store one checkpoint; its document comes last."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id: Optional[str] = config["configurable"].get(
            "checkpoint_id"
        )
        checkpoint_id: str = checkpoint["id"]

        checkpoint_type, payload = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_data = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )
        if len(metadata_data) > _MAX_INLINE_BYTES:
            raise ValueError(
                f"Checkpoint metadata is {len(metadata_data)} bytes, which does "
                f"not fit in a Firestore document (limit {_MAX_INLINE_BYTES})."
            )

        cp_ref = self._checkpoints(firestore_client, thread_id, checkpoint_ns).document(
            _encode_doc_id(checkpoint_id)
        )
        document: Dict[str, Any] = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": parent_checkpoint_id,
            "checkpoint_type": checkpoint_type,
            "checkpoint_size": len(payload),
            "metadata_type": metadata_type,
            "metadata_data": metadata_data,
        }
        ops: List[_Op] = []
        if len(payload) + len(metadata_data) <= _MAX_INLINE_BYTES:
            document["checkpoint_data"] = payload
            document["chunk_count"] = 0
        else:
            chunks = _split_chunks(payload)
            document["chunk_count"] = len(chunks)
            for ref, chunk in zip(_checkpoint_chunk_refs(cp_ref, len(chunks)), chunks):
                ops.append(("set", ref, {"data": chunk}))
        ops.append(("set", cp_ref, document))

        stored_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        return stored_config, ops

    def _write_entries(
        self,
        firestore_client: Any,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> List[_WriteEntry]:
        """Build the documents that store one task's pending writes."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id: str = config["configurable"]["checkpoint_id"]
        cp_ref = self._checkpoints(firestore_client, thread_id, checkpoint_ns).document(
            _encode_doc_id(checkpoint_id)
        )
        writes_col = cp_ref.collection(WRITES_COLLECTION)

        entries: List[_WriteEntry] = []
        for idx, (channel, value) in enumerate(writes):
            write_idx = WRITES_IDX_MAP.get(channel, idx)
            value_type, value_data = self.serde.dumps_typed(value)
            write_doc_id = _encode_write_id(task_id, write_idx)
            document: Dict[str, Any] = {
                "task_id": task_id,
                "idx": write_idx,
                "channel": channel,
                "task_path": task_path,
                "value_type": value_type,
                "value_size": len(value_data),
            }
            chunk_docs: List[Tuple[Any, Dict[str, Any]]] = []
            if len(value_data) <= _MAX_INLINE_BYTES:
                document["value_data"] = value_data
                document["chunk_count"] = 0
            else:
                chunks = _split_chunks(value_data)
                document["chunk_count"] = len(chunks)
                refs = _write_chunk_refs(cp_ref, write_doc_id, len(chunks))
                chunk_docs = [
                    (ref, {"data": chunk}) for ref, chunk in zip(refs, chunks)
                ]
            entries.append(
                (
                    write_idx >= 0,
                    writes_col.document(write_doc_id),
                    document,
                    chunk_docs,
                )
            )
        return entries

    def get_next_version(self, current: Optional[str], channel: None) -> str:
        """Generate the next monotonically increasing version string."""
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    # ------------------------------------------------------------------
    # Synchronous helpers
    # ------------------------------------------------------------------

    def _fetch_chunks_sync(self, refs: Sequence[Any]) -> Dict[str, bytes]:
        if not refs:
            return {}
        return {
            snap.id: (snap.to_dict() or {})["data"]
            for snap in self.client.get_all(refs)
            if snap.exists
        }

    def _load_tuple_sync(
        self, snapshot: Any, metadata: Optional[CheckpointMetadata] = None
    ) -> CheckpointTuple:
        data = snapshot.to_dict() or {}
        cp_ref = snapshot.reference
        count = data.get("chunk_count", 0)
        if count:
            refs = _checkpoint_chunk_refs(cp_ref, count)
            payload = _join_chunks(
                refs,
                self._fetch_chunks_sync(refs),
                f"Checkpoint '{data['checkpoint_id']}'",
            )
        else:
            payload = data["checkpoint_data"]

        rows = [
            (snap.id, snap.to_dict() or {})
            for snap in cp_ref.collection(WRITES_COLLECTION).stream()
        ]
        chunk_data = self._fetch_chunks_sync(_pending_chunk_refs(cp_ref, rows))
        pending_writes = _decode_pending_writes(self.serde, cp_ref, rows, chunk_data)
        return _build_checkpoint_tuple(
            self.serde, data, payload, pending_writes, metadata
        )

    def _namespace_refs_sync(self, config: Optional[RunnableConfig]) -> List[Any]:
        configurable = (config or {}).get("configurable", {})
        thread_id = configurable.get("thread_id")
        if thread_id is None:
            refs: List[Any] = []
            threads = self.client.collection(self.collection_name)
            for thread_ref in threads.list_documents():
                refs.extend(
                    thread_ref.collection(NAMESPACES_COLLECTION).list_documents()
                )
            return refs

        checkpoint_ns = configurable.get("checkpoint_ns")
        if checkpoint_ns is not None:
            return [self._namespace_ref(self.client, str(thread_id), checkpoint_ns)]
        thread_ref = self._thread_ref(self.client, str(thread_id))
        return list(thread_ref.collection(NAMESPACES_COLLECTION).list_documents())

    def _iter_checkpoints_sync(self, checkpoints: Any) -> Iterator[Any]:
        """Yield every checkpoint snapshot of a namespace, one page at a time."""
        cursor: Optional[str] = None
        while True:
            query = _checkpoint_page_query(checkpoints, cursor, LIST_PAGE_SIZE, False)
            page = list(query.stream())
            yield from page
            if len(page) < LIST_PAGE_SIZE:
                return
            cursor = (page[-1].to_dict() or {})["checkpoint_id"]

    # ------------------------------------------------------------------
    # Synchronous BaseCheckpointSaver methods
    # ------------------------------------------------------------------

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Fetch a checkpoint, or the newest one when no ID is given."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        checkpoints = self._checkpoints(self.client, thread_id, checkpoint_ns)

        if checkpoint_id:
            snapshot = checkpoints.document(_encode_doc_id(checkpoint_id)).get()
            if not snapshot.exists:
                return None
            return self._load_tuple_sync(snapshot)

        newest = list(_checkpoint_page_query(checkpoints, None, 1, False).stream())
        if not newest:
            return None
        return self._load_tuple_sync(newest[0])

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints, newest first within each namespace.

        `filter` is matched against checkpoint metadata on the client: every
        checkpoint of the namespace is scanned (metadata only) and the full
        checkpoint is fetched for matches.
        """
        if limit is not None and limit <= 0:
            return
        remaining = limit
        target_id, before_id = _list_bounds(config, before)

        for ns_ref in self._namespace_refs_sync(config):
            checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            cursor = before_id
            while True:
                page_size = _page_size(filter, remaining)
                if target_id is not None:
                    snapshot = checkpoints.document(_encode_doc_id(target_id)).get()
                    page = [snapshot] if snapshot.exists else []
                else:
                    query = _checkpoint_page_query(
                        checkpoints, cursor, page_size, bool(filter)
                    )
                    page = list(query.stream())

                for snapshot in page:
                    data = snapshot.to_dict() or {}
                    metadata = _accept(self.serde, data, before_id, filter)
                    if metadata is None:
                        continue
                    if filter and target_id is None:
                        snapshot = snapshot.reference.get()
                        if not snapshot.exists:
                            continue
                    yield self._load_tuple_sync(snapshot, metadata)
                    if remaining is not None:
                        remaining -= 1
                        if remaining <= 0:
                            return

                if target_id is not None or len(page) < page_size:
                    break
                cursor = (page[-1].to_dict() or {})["checkpoint_id"]

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store a checkpoint together with its channel values."""
        stored_config, ops = self._checkpoint_ops(
            self.client, config, checkpoint, metadata
        )
        writer = _BatchWriter(self.client)
        for kind, ref, data in ops:
            writer.add(kind, ref, data)
        writer.flush()
        return stored_config

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store a task's pending writes.

        A regular write is stored once: storing it again keeps the first value.
        Writes to the special channels (errors, interrupts, ...) are replaced.
        """
        if not writes:
            return
        entries = self._write_entries(self.client, config, writes, task_id, task_path)

        writer = _BatchWriter(self.client)
        try:
            for write_once, write_ref, document, chunk_docs in entries:
                kind = "create" if write_once else "set"
                for chunk_ref, chunk in chunk_docs:
                    writer.add(kind, chunk_ref, chunk)
                writer.add(kind, write_ref, document)
            writer.flush()
            return
        except AlreadyExists:
            pass

        # Some of these writes were stored before. Keep those and store the rest.
        once_refs = [ref for write_once, ref, _, _ in entries if write_once]
        stored = {snap.id for snap in self.client.get_all(once_refs) if snap.exists}
        writer = _BatchWriter(self.client)
        for write_once, write_ref, document, chunk_docs in entries:
            if write_once and write_ref.id in stored:
                continue
            for chunk_ref, chunk in chunk_docs:
                writer.add("set", chunk_ref, chunk)
            writer.add("set", write_ref, document)
        writer.flush()

    def _delete_checkpoint_sync(self, writer: _BatchWriter, cp_ref: Any) -> None:
        """Queue the deletion of a checkpoint's parts, then of its document."""
        for name in (CHUNKS_COLLECTION, WRITES_COLLECTION):
            for part in list(_keys_only(cp_ref.collection(name)).stream()):
                writer.add("delete", part.reference)
        writer.add("delete", cp_ref)

    def delete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and pending write of a thread."""
        thread_ref = self._thread_ref(self.client, str(thread_id))
        writer = _BatchWriter(self.client)
        for ns_ref in list(
            thread_ref.collection(NAMESPACES_COLLECTION).list_documents()
        ):
            checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            for snapshot in list(_keys_only(checkpoints).stream()):
                self._delete_checkpoint_sync(writer, snapshot.reference)
            writer.flush()
            # Anything still listed belongs to a checkpoint that was never
            # committed: chunks or writes without a checkpoint document.
            for cp_ref in list(checkpoints.list_documents()):
                self._delete_checkpoint_sync(writer, cp_ref)
        writer.flush()

    def copy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Copy every checkpoint and pending write of a thread to another."""
        source, target = str(source_thread_id), str(target_thread_id)
        if source == target:
            return
        source_ref = self._thread_ref(self.client, source)
        target_ref = self._thread_ref(self.client, target)
        writer = _BatchWriter(self.client)
        for ns_ref in list(
            source_ref.collection(NAMESPACES_COLLECTION).list_documents()
        ):
            target_checkpoints = (
                target_ref.collection(NAMESPACES_COLLECTION)
                .document(ns_ref.id)
                .collection(CHECKPOINTS_COLLECTION)
            )
            source_checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            for snapshot in self._iter_checkpoints_sync(source_checkpoints):
                target_cp = target_checkpoints.document(snapshot.id)
                for name in (CHUNKS_COLLECTION, WRITES_COLLECTION):
                    for part in snapshot.reference.collection(name).stream():
                        writer.add(
                            "set",
                            target_cp.collection(name).document(part.id),
                            dict(part.to_dict() or {}),
                        )
                document = dict(snapshot.to_dict() or {})
                document["thread_id"] = target
                writer.add("set", target_cp, document)
        writer.flush()

    # ------------------------------------------------------------------
    # Asynchronous helpers
    # ------------------------------------------------------------------

    async def _fetch_chunks_async(self, refs: Sequence[Any]) -> Dict[str, bytes]:
        if not refs:
            return {}
        chunk_data: Dict[str, bytes] = {}
        async for snap in self.async_client.get_all(refs):
            if snap.exists:
                chunk_data[snap.id] = (snap.to_dict() or {})["data"]
        return chunk_data

    async def _load_tuple_async(
        self, snapshot: Any, metadata: Optional[CheckpointMetadata] = None
    ) -> CheckpointTuple:
        data = snapshot.to_dict() or {}
        cp_ref = snapshot.reference
        count = data.get("chunk_count", 0)
        if count:
            refs = _checkpoint_chunk_refs(cp_ref, count)
            payload = _join_chunks(
                refs,
                await self._fetch_chunks_async(refs),
                f"Checkpoint '{data['checkpoint_id']}'",
            )
        else:
            payload = data["checkpoint_data"]

        rows = [
            (snap.id, snap.to_dict() or {})
            async for snap in cp_ref.collection(WRITES_COLLECTION).stream()
        ]
        chunk_data = await self._fetch_chunks_async(_pending_chunk_refs(cp_ref, rows))
        pending_writes = _decode_pending_writes(self.serde, cp_ref, rows, chunk_data)
        return _build_checkpoint_tuple(
            self.serde, data, payload, pending_writes, metadata
        )

    async def _namespace_refs_async(
        self, config: Optional[RunnableConfig]
    ) -> List[Any]:
        configurable = (config or {}).get("configurable", {})
        thread_id = configurable.get("thread_id")
        if thread_id is None:
            refs: List[Any] = []
            threads = self.async_client.collection(self.collection_name)
            async for thread_ref in threads.list_documents():
                namespaces = thread_ref.collection(NAMESPACES_COLLECTION)
                async for ns_ref in namespaces.list_documents():
                    refs.append(ns_ref)
            return refs

        checkpoint_ns = configurable.get("checkpoint_ns")
        if checkpoint_ns is not None:
            return [
                self._namespace_ref(self.async_client, str(thread_id), checkpoint_ns)
            ]
        thread_ref = self._thread_ref(self.async_client, str(thread_id))
        return [
            ns_ref
            async for ns_ref in thread_ref.collection(
                NAMESPACES_COLLECTION
            ).list_documents()
        ]

    async def _iter_checkpoints_async(self, checkpoints: Any) -> AsyncIterator[Any]:
        """Yield every checkpoint snapshot of a namespace, one page at a time."""
        cursor: Optional[str] = None
        while True:
            query = _checkpoint_page_query(checkpoints, cursor, LIST_PAGE_SIZE, False)
            page = [snapshot async for snapshot in query.stream()]
            for snapshot in page:
                yield snapshot
            if len(page) < LIST_PAGE_SIZE:
                return
            cursor = (page[-1].to_dict() or {})["checkpoint_id"]

    # ------------------------------------------------------------------
    # Asynchronous BaseCheckpointSaver methods
    # ------------------------------------------------------------------

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Fetch a checkpoint, or the newest one when no ID is given."""
        if self._use_sync_in_thread():
            return await asyncio.to_thread(self.get_tuple, config)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        checkpoints = self._checkpoints(self.async_client, thread_id, checkpoint_ns)

        if checkpoint_id:
            snapshot = await checkpoints.document(_encode_doc_id(checkpoint_id)).get()
            if not snapshot.exists:
                return None
            return await self._load_tuple_async(snapshot)

        query = _checkpoint_page_query(checkpoints, None, 1, False)
        newest = [snapshot async for snapshot in query.stream()]
        if not newest:
            return None
        return await self._load_tuple_async(newest[0])

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List checkpoints, newest first within each namespace."""
        if self._use_sync_in_thread():
            items = await asyncio.to_thread(
                lambda: list(
                    self.list(config, filter=filter, before=before, limit=limit)
                )
            )
            for item in items:
                yield item
            return

        if limit is not None and limit <= 0:
            return
        remaining = limit
        target_id, before_id = _list_bounds(config, before)

        for ns_ref in await self._namespace_refs_async(config):
            checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            cursor = before_id
            while True:
                page_size = _page_size(filter, remaining)
                if target_id is not None:
                    snapshot = await checkpoints.document(
                        _encode_doc_id(target_id)
                    ).get()
                    page = [snapshot] if snapshot.exists else []
                else:
                    query = _checkpoint_page_query(
                        checkpoints, cursor, page_size, bool(filter)
                    )
                    page = [snapshot async for snapshot in query.stream()]

                for snapshot in page:
                    data = snapshot.to_dict() or {}
                    metadata = _accept(self.serde, data, before_id, filter)
                    if metadata is None:
                        continue
                    if filter and target_id is None:
                        snapshot = await snapshot.reference.get()
                        if not snapshot.exists:
                            continue
                    yield await self._load_tuple_async(snapshot, metadata)
                    if remaining is not None:
                        remaining -= 1
                        if remaining <= 0:
                            return

                if target_id is not None or len(page) < page_size:
                    break
                cursor = (page[-1].to_dict() or {})["checkpoint_id"]

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store a checkpoint together with its channel values."""
        if self._use_sync_in_thread():
            return await asyncio.to_thread(
                self.put, config, checkpoint, metadata, new_versions
            )

        stored_config, ops = self._checkpoint_ops(
            self.async_client, config, checkpoint, metadata
        )
        writer = _AsyncBatchWriter(self.async_client)
        for kind, ref, data in ops:
            await writer.add(kind, ref, data)
        await writer.flush()
        return stored_config

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store a task's pending writes; see `put_writes`."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)
            return

        if not writes:
            return
        entries = self._write_entries(
            self.async_client, config, writes, task_id, task_path
        )

        writer = _AsyncBatchWriter(self.async_client)
        try:
            for write_once, write_ref, document, chunk_docs in entries:
                kind = "create" if write_once else "set"
                for chunk_ref, chunk in chunk_docs:
                    await writer.add(kind, chunk_ref, chunk)
                await writer.add(kind, write_ref, document)
            await writer.flush()
            return
        except AlreadyExists:
            pass

        once_refs = [ref for write_once, ref, _, _ in entries if write_once]
        stored = set()
        async for snap in self.async_client.get_all(once_refs):
            if snap.exists:
                stored.add(snap.id)
        writer = _AsyncBatchWriter(self.async_client)
        for write_once, write_ref, document, chunk_docs in entries:
            if write_once and write_ref.id in stored:
                continue
            for chunk_ref, chunk in chunk_docs:
                await writer.add("set", chunk_ref, chunk)
            await writer.add("set", write_ref, document)
        await writer.flush()

    async def _delete_checkpoint_async(
        self, writer: _AsyncBatchWriter, cp_ref: Any
    ) -> None:
        """Queue the deletion of a checkpoint's parts, then of its document."""
        for name in (CHUNKS_COLLECTION, WRITES_COLLECTION):
            parts = _keys_only(cp_ref.collection(name))
            for part in [part async for part in parts.stream()]:
                await writer.add("delete", part.reference)
        await writer.add("delete", cp_ref)

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and pending write of a thread."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.delete_thread, thread_id)
            return

        thread_ref = self._thread_ref(self.async_client, str(thread_id))
        writer = _AsyncBatchWriter(self.async_client)
        namespaces = thread_ref.collection(NAMESPACES_COLLECTION)
        for ns_ref in [ref async for ref in namespaces.list_documents()]:
            checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            stored = [snap async for snap in _keys_only(checkpoints).stream()]
            for snapshot in stored:
                await self._delete_checkpoint_async(writer, snapshot.reference)
            await writer.flush()
            # Anything still listed belongs to a checkpoint that was never
            # committed: chunks or writes without a checkpoint document.
            for cp_ref in [ref async for ref in checkpoints.list_documents()]:
                await self._delete_checkpoint_async(writer, cp_ref)
        await writer.flush()

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Copy every checkpoint and pending write of a thread to another."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(
                self.copy_thread, source_thread_id, target_thread_id
            )
            return

        source, target = str(source_thread_id), str(target_thread_id)
        if source == target:
            return
        source_ref = self._thread_ref(self.async_client, source)
        target_ref = self._thread_ref(self.async_client, target)
        writer = _AsyncBatchWriter(self.async_client)
        namespaces = source_ref.collection(NAMESPACES_COLLECTION)
        for ns_ref in [ref async for ref in namespaces.list_documents()]:
            target_checkpoints = (
                target_ref.collection(NAMESPACES_COLLECTION)
                .document(ns_ref.id)
                .collection(CHECKPOINTS_COLLECTION)
            )
            source_checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            async for snapshot in self._iter_checkpoints_async(source_checkpoints):
                target_cp = target_checkpoints.document(snapshot.id)
                for name in (CHUNKS_COLLECTION, WRITES_COLLECTION):
                    async for part in snapshot.reference.collection(name).stream():
                        await writer.add(
                            "set",
                            target_cp.collection(name).document(part.id),
                            dict(part.to_dict() or {}),
                        )
                document = dict(snapshot.to_dict() or {})
                document["thread_id"] = target
                await writer.add("set", target_cp, document)
        await writer.flush()
