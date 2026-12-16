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
import random
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

from .common import async_client_with_user_agent, client_with_user_agent
from .langgraph_checkpoint_utils import (
    _CHECKPOINT_CHUNKS,
    _CREATE_REJECTED,
    CHECKPOINTS_COLLECTION,
    CHUNKS_COLLECTION,
    LIST_PAGE_SIZE,
    NAMESPACES_COLLECTION,
    WRITES_COLLECTION,
    _accepted,
    _add_run_checkpoint,
    _AsyncBatchWriter,
    _BatchWriter,
    _build_checkpoint_tuple,
    _checkpoint_page_query,
    _copy_of,
    _decode_pending_writes,
    _encode_doc_id,
    _encode_write_id,
    _existing_in_order,
    _finished_subgraph_calls,
    _grpc_transport,
    _Head,
    _head,
    _inline_or_chunks,
    _join_chunks,
    _keys_only,
    _later_checkpoints_query,
    _list_bounds,
    _older_checkpoints_query,
    _Op,
    _page_size,
    _pending_chunk_refs,
    _pending_write_ops,
    _prune_thread_ids,
    _refuse_blocked_run_deletions,
    _refuse_delta_threads,
    _refuse_oversized,
    _run_id_list,
    _run_queries,
    _RunDeletion,
    _stored_chunk_refs,
    _write_once_refs,
    _WriteEntry,
)
from .version import __version__

if TYPE_CHECKING:
    from google.cloud.firestore import AsyncClient, Client  # type: ignore

USER_AGENT = "langchain-google-firestore-python:checkpoint/" + __version__
DEFAULT_COLLECTION = "LangGraphCheckpoints"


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
    all of its chunks are stored. Chunk documents are named after the SHA-256
    of their value, so two writers of the same checkpoint or pending write
    cannot mix their chunks.

    No documents are written for threads or namespaces; they exist only as
    path segments.

    Every `BaseCheckpointSaver` method is implemented. `prune` with
    `"keep_latest"` refuses threads that use a `DeltaChannel`, and
    `delete_for_runs` needs a collection group index on `run_id` in a Standard
    edition database; see those methods.

    Args:
        collection: Top-level Firestore collection that holds the checkpoints.
        client: Synchronous Firestore client. When only this client is given,
            the asynchronous methods run on it in a worker thread.
        async_client: Asynchronous Firestore client. When only this client is
            given, the synchronous methods raise `RuntimeError`.
        serde: Serializer for checkpoints and values. Defaults to LangGraph's
            `JsonPlusSerializer`.

    If neither client is given, default clients are created on first use.
    `close` and `aclose` close the clients created that way, and so does
    leaving a `with` or `async with` block on the saver. A client passed to the
    constructor is never closed.

    An asynchronous client belongs to the event loop it makes its first call
    on. To use the saver in more than one `asyncio.run()`, let it create its
    client and wrap each run in `async with saver:`.
    """

    def __init__(
        self,
        collection: str = DEFAULT_COLLECTION,
        client: Optional[Client] = None,
        async_client: Optional[AsyncClient] = None,
        serde: Optional[SerializerProtocol] = None,
    ) -> None:
        super().__init__(serde=serde)
        self.collection_name = collection.strip("/")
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

    def close(self) -> None:
        """Close the synchronous client, if this saver created it.

        The saver stays usable: it creates a new client when it needs one.
        """
        if self._client is not None and not self._has_sync_client:
            client, self._client = self._client, None
            transport = _grpc_transport(client)
            if transport is not None:
                transport.close()

    async def aclose(self) -> None:
        """Close the clients that this saver created; see `close`."""
        try:
            if self._async_client is not None and not self._has_async_client:
                async_client, self._async_client = self._async_client, None
                transport = _grpc_transport(async_client)
                if transport is not None:
                    await transport.close()
        finally:
            self.close()

    def __enter__(self) -> FirestoreCheckpointSaver:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    async def __aenter__(self) -> FirestoreCheckpointSaver:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.aclose()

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
        checkpoint_metadata = get_checkpoint_metadata(config, metadata)
        metadata_type, metadata_data = self.serde.dumps_typed(checkpoint_metadata)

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
            "chunk_count": 0,
            "metadata_type": metadata_type,
            "metadata_data": metadata_data,
        }
        run_id = cast(Dict[str, Any], checkpoint_metadata).get("run_id")
        if run_id is not None:
            document["run_id"] = str(run_id)
        _refuse_oversized(cp_ref, document, "Checkpoint metadata and IDs")
        document, chunk_docs = _inline_or_chunks(
            cp_ref, cp_ref, _CHECKPOINT_CHUNKS, document, "checkpoint_data", payload
        )
        ops: List[_Op] = [("set", ref, chunk) for ref, chunk in chunk_docs]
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
            write_ref = writes_col.document(write_doc_id)
            document: Dict[str, Any] = {
                "task_id": task_id,
                "idx": write_idx,
                "channel": channel,
                "task_path": task_path,
                "value_type": value_type,
                "value_size": len(value_data),
                "chunk_count": 0,
            }
            _refuse_oversized(
                write_ref, document, f"The channel and IDs of pending write {idx}"
            )
            # A bytearray is serialized as itself, and Firestore takes bytes.
            document, chunk_docs = _inline_or_chunks(
                cp_ref,
                write_ref,
                write_doc_id,
                document,
                "value_data",
                bytes(value_data),
            )
            entries.append((write_idx >= 0, write_ref, document, chunk_docs))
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

    def _stored_ids_sync(self, refs: Sequence[Any]) -> Set[str]:
        """IDs of the documents among `refs` that exist."""
        return {snap.id for snap in self.client.get_all(refs) if snap.exists}

    def _payload_sync(self, snapshot: Any) -> bytes:
        """Read the serialized checkpoint that a checkpoint document describes."""
        data = snapshot.to_dict() or {}
        refs = _stored_chunk_refs(snapshot.reference, _CHECKPOINT_CHUNKS, data)
        if not refs:
            return data["checkpoint_data"]
        return _join_chunks(
            refs,
            self._fetch_chunks_sync(refs),
            f"Checkpoint '{data['checkpoint_id']}'",
        )

    def _load_tuple_sync(
        self, snapshot: Any, metadata: Optional[CheckpointMetadata] = None
    ) -> CheckpointTuple:
        data = snapshot.to_dict() or {}
        cp_ref = snapshot.reference
        payload = self._payload_sync(snapshot)

        rows = [
            (snap.id, snap.to_dict() or {})
            for snap in cp_ref.collection(WRITES_COLLECTION).stream()
        ]
        chunk_data = self._fetch_chunks_sync(_pending_chunk_refs(cp_ref, rows))
        pending_writes = _decode_pending_writes(self.serde, cp_ref, rows, chunk_data)
        return _build_checkpoint_tuple(
            self.serde, data, payload, pending_writes, metadata
        )

    def _namespace_refs_sync(self, config: Optional[RunnableConfig]) -> Iterator[Any]:
        """Yield the namespaces a listing covers, reading them as it goes."""
        configurable = (config or {}).get("configurable", {})
        thread_id = configurable.get("thread_id")
        if thread_id is None:
            threads = self.client.collection(self.collection_name)
            for thread_ref in threads.list_documents():
                yield from thread_ref.collection(NAMESPACES_COLLECTION).list_documents()
            return

        checkpoint_ns = configurable.get("checkpoint_ns")
        if checkpoint_ns is not None:
            yield self._namespace_ref(self.client, str(thread_id), checkpoint_ns)
            return
        thread_ref = self._thread_ref(self.client, str(thread_id))
        yield from thread_ref.collection(NAMESPACES_COLLECTION).list_documents()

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
        checkpoint of the namespace is scanned (metadata only) and the matches
        are then read in full, a batch at a time.
        """
        if limit is not None and limit <= 0:
            return
        remaining = limit
        target_id, before_id = _list_bounds(config, before)
        scanned = bool(filter) and target_id is None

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
                        checkpoints, cursor, page_size, scanned
                    )
                    page = list(query.stream())

                matches = _accepted(self.serde, page, before_id, filter)
                while matches:
                    count = _page_size(None, remaining)
                    group, matches = matches[:count], matches[count:]
                    if scanned:
                        # What is returned is as it is now: a checkpoint
                        # written again since the scan may no longer match.
                        refs = [snapshot.reference for snapshot, _ in group]
                        found = list(self.client.get_all(refs))
                        group = _accepted(
                            self.serde, _existing_in_order(refs, found), None, filter
                        )
                    for snapshot, metadata in group:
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

        A regular write is stored once: storing it again keeps the first value,
        also when two callers store it at the same moment. Writes to the
        special channels (errors, interrupts, ...) are replaced.
        """
        if not writes:
            return
        entries = self._write_entries(self.client, config, writes, task_id, task_path)
        once_refs, chunked = _write_once_refs(entries)
        # A value in chunks is large: look up whether its write is stored
        # before sending it.
        stored = self._stored_ids_sync(once_refs) if chunked else set()
        while True:
            regular, special = _pending_write_ops(entries, stored)
            writer = _BatchWriter(self.client)
            try:
                for kind, ref, data in regular + special:
                    writer.add(kind, ref, data)
                writer.flush()
                return
            except _CREATE_REJECTED:
                # With every create committed, no create was rejected.
                if writer.committed >= len(regular):
                    raise
                # Keep the writes that were stored before and store the rest.
                found = self._stored_ids_sync(once_refs)
                if found <= stored:
                    raise
                stored |= found

    def _delete_checkpoint_sync(self, writer: _BatchWriter, cp_ref: Any) -> None:
        """Queue the deletion of a checkpoint: its parts, then its document.

        They go in one commit when they fit in one, which leaves no checkpoint
        without its parts if the deletion stops there.
        """
        ops: List[_Op] = [
            ("delete", part.reference, None)
            for name in (CHUNKS_COLLECTION, WRITES_COLLECTION)
            for part in _keys_only(cp_ref.collection(name)).stream()
        ]
        writer.add_group([*ops, ("delete", cp_ref, None)])

    def _delete_namespace_sync(self, writer: _BatchWriter, checkpoints: Any) -> None:
        """Delete every checkpoint of a namespace, stored or half-stored."""
        for snapshot in list(_keys_only(checkpoints).stream()):
            self._delete_checkpoint_sync(writer, snapshot.reference)
        writer.flush()
        # Anything still listed belongs to a checkpoint that was never
        # committed: chunks or writes without a checkpoint document.
        for cp_ref in list(checkpoints.list_documents()):
            self._delete_checkpoint_sync(writer, cp_ref)

    def delete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and pending write of a thread."""
        thread_ref = self._thread_ref(self.client, str(thread_id))
        writer = _BatchWriter(self.client)
        for ns_ref in list(
            thread_ref.collection(NAMESPACES_COLLECTION).list_documents()
        ):
            self._delete_namespace_sync(
                writer, ns_ref.collection(CHECKPOINTS_COLLECTION)
            )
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
                source_cp = snapshot.reference
                # The writes are read before the chunks. A write is stored
                # after its chunks, so the chunks of every write read here
                # are there to be read next.
                writes = list(source_cp.collection(WRITES_COLLECTION).stream())
                for part in source_cp.collection(CHUNKS_COLLECTION).stream():
                    writer.add(*_copy_of(part, target_cp, CHUNKS_COLLECTION))
                for part in writes:
                    writer.add(*_copy_of(part, target_cp, WRITES_COLLECTION))
                document = dict(snapshot.to_dict() or {})
                document["thread_id"] = target
                writer.add("set", target_cp, document)
        writer.flush()

    def delete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Delete the checkpoints, and their pending writes, of the given runs.

        A checkpoint belongs to the run whose `run_id` is in its metadata.
        LangGraph puts it there when the run's config carries one, as
        `config["metadata"]["run_id"]`. A checkpoint that stays and whose parent
        is deleted is left with no parent.

        The runs are looked up in every thread at once with a collection group
        query on `run_id`. A Standard edition database needs a single-field
        index for it, on the `langgraph_checkpoints` collection group and the
        `run_id` field, with collection group scope; without one the query
        fails with `FailedPrecondition`.

        Deleting a run is refused when a later checkpoint that stays rebuilds a
        `DeltaChannel` value from older checkpoints, because some of those may
        be the ones deleted. Nothing is deleted in that case. Deleting the
        latest runs of a thread is never refused.

        The call is not a transaction, and it should not run at the same time
        as a `prune` or `delete_thread` of the same thread; see `prune`. Nor
        while a run writes to one of the threads: a checkpoint stored in the
        meantime is not looked at, so it can be left with a deleted parent, or
        without the checkpoints it rebuilds a `DeltaChannel` from.

        Args:
            run_ids: The run IDs whose checkpoints should be deleted.

        Raises:
            TypeError: If `run_ids` is a single string or bytes.
            NotImplementedError: If a checkpoint that stays may need a deleted
                one to rebuild a `DeltaChannel`.
        """
        wanted = _run_id_list(run_ids)
        found: Dict[str, Dict[str, Any]] = {}
        group = self.client.collection_group(CHECKPOINTS_COLLECTION)
        for query in _run_queries(group, wanted):
            for snapshot in query.stream():
                _add_run_checkpoint(found, self.collection_name, snapshot)

        deletions: List[_RunDeletion] = []
        for doomed in found.values():
            deletion = _RunDeletion(self.serde, doomed)
            for snapshot in _later_checkpoints_query(doomed).stream():
                deletion.add_later(snapshot)
            deletions.append(deletion)
        _refuse_blocked_run_deletions(deletions)

        writer = _BatchWriter(self.client)
        for deletion in deletions:
            for ref in deletion.orphaned:
                writer.add("update", ref, {"parent_checkpoint_id": None})
            for ref in deletion.doomed:
                self._delete_checkpoint_sync(writer, ref)
        writer.flush()

    def _heads_sync(self, thread_id: str) -> List[_Head]:
        """Read the newest checkpoint of every namespace of a thread."""
        thread_ref = self._thread_ref(self.client, thread_id)
        heads: List[_Head] = []
        for ns_ref in list(
            thread_ref.collection(NAMESPACES_COLLECTION).list_documents()
        ):
            checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            for snapshot in _checkpoint_page_query(
                checkpoints, None, 1, False
            ).stream():
                payload = self._payload_sync(snapshot)
                heads.append(_head(self.serde, checkpoints, snapshot, payload))
        return heads

    def _keep_latest_sync(self, heads: Sequence[_Head]) -> None:
        """Delete what precedes the given heads; see `prune`."""
        calls = _finished_subgraph_calls(heads)
        writer = _BatchWriter(self.client)
        for head in heads:
            if head.checkpoint_ns in calls:
                self._delete_namespace_sync(writer, head.checkpoints)
                continue
            if head.parent_checkpoint_id is not None:
                writer.add("update", head.ref, {"parent_checkpoint_id": None})
            for snapshot in list(_older_checkpoints_query(head).stream()):
                self._delete_checkpoint_sync(writer, snapshot.reference)
        writer.flush()

    def prune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        """Prune the checkpoints of the given threads.

        `"delete"` removes every checkpoint and pending write of the threads,
        like `delete_thread`.

        `"keep_latest"` keeps the latest checkpoint of each namespace, the one
        `get_tuple` loads, with its pending writes, and deletes the checkpoints
        stored before it. The kept checkpoint is left with no parent. The
        namespace of a subgraph call is deleted once the root graph has a later
        checkpoint than the one the call started from; a subgraph compiled with
        `checkpointer=True` keeps its latest checkpoint.

        Only checkpoints older than the one read as latest are deleted, so a
        run that appends to a thread while it is pruned loses nothing. Forking
        or replaying from a checkpoint while it is deleted is not safe. A prune
        that fails midway can be run again. A checkpoint is deleted in one
        commit; only one with 500 parts or more takes several, and until they
        are all done it is still listed and may fail to load.

        Run one `prune`, `delete_for_runs` or `delete_thread` on a thread at a
        time. One that finds a checkpoint deleted under it stops with
        `NotFound` and can be run again.

        `"keep_latest"` refuses threads that use a `DeltaChannel`, because
        LangGraph rebuilds such a channel from older checkpoints. If any of the
        threads uses one, nothing is pruned.

        Args:
            thread_ids: The thread IDs to prune.
            strategy: `"keep_latest"` or `"delete"`.

        Raises:
            TypeError: If `thread_ids` is a single string or bytes.
            ValueError: If `strategy` is unknown.
            NotImplementedError: If `strategy` is `"keep_latest"` and a thread
                uses a `DeltaChannel`.
        """
        threads = _prune_thread_ids(thread_ids, strategy)
        if strategy == "delete":
            for thread_id in threads:
                self.delete_thread(thread_id)
            return
        thread_heads = [
            (thread_id, self._heads_sync(thread_id)) for thread_id in threads
        ]
        _refuse_delta_threads(thread_heads)
        for _, heads in thread_heads:
            self._keep_latest_sync(heads)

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

    async def _stored_ids_async(self, refs: Sequence[Any]) -> Set[str]:
        """IDs of the documents among `refs` that exist."""
        return {
            snap.id async for snap in self.async_client.get_all(refs) if snap.exists
        }

    async def _payload_async(self, snapshot: Any) -> bytes:
        """Read the serialized checkpoint that a checkpoint document describes."""
        data = snapshot.to_dict() or {}
        refs = _stored_chunk_refs(snapshot.reference, _CHECKPOINT_CHUNKS, data)
        if not refs:
            return data["checkpoint_data"]
        return _join_chunks(
            refs,
            await self._fetch_chunks_async(refs),
            f"Checkpoint '{data['checkpoint_id']}'",
        )

    async def _load_tuple_async(
        self, snapshot: Any, metadata: Optional[CheckpointMetadata] = None
    ) -> CheckpointTuple:
        data = snapshot.to_dict() or {}
        cp_ref = snapshot.reference
        payload = await self._payload_async(snapshot)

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
    ) -> AsyncIterator[Any]:
        """Yield the namespaces a listing covers, reading them as it goes."""
        configurable = (config or {}).get("configurable", {})
        thread_id = configurable.get("thread_id")
        if thread_id is None:
            threads = self.async_client.collection(self.collection_name)
            async for thread_ref in threads.list_documents():
                namespaces = thread_ref.collection(NAMESPACES_COLLECTION)
                async for ns_ref in namespaces.list_documents():
                    yield ns_ref
            return

        checkpoint_ns = configurable.get("checkpoint_ns")
        if checkpoint_ns is not None:
            yield self._namespace_ref(self.async_client, str(thread_id), checkpoint_ns)
            return
        thread_ref = self._thread_ref(self.async_client, str(thread_id))
        async for ns_ref in thread_ref.collection(
            NAMESPACES_COLLECTION
        ).list_documents():
            yield ns_ref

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
        """List checkpoints, newest first within each namespace; see `list`."""
        if self._use_sync_in_thread():
            # Pull one checkpoint at a time, so that a caller who stops early
            # does not pay for the rest of the listing.
            listing = self.list(config, filter=filter, before=before, limit=limit)
            while True:
                item = await asyncio.to_thread(next, listing, None)
                if item is None:
                    return
                yield item

        if limit is not None and limit <= 0:
            return
        remaining = limit
        target_id, before_id = _list_bounds(config, before)
        scanned = bool(filter) and target_id is None

        async for ns_ref in self._namespace_refs_async(config):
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
                        checkpoints, cursor, page_size, scanned
                    )
                    page = [snapshot async for snapshot in query.stream()]

                matches = _accepted(self.serde, page, before_id, filter)
                while matches:
                    count = _page_size(None, remaining)
                    group, matches = matches[:count], matches[count:]
                    if scanned:
                        refs = [snapshot.reference for snapshot, _ in group]
                        found = [
                            snapshot
                            async for snapshot in self.async_client.get_all(refs)
                        ]
                        group = _accepted(
                            self.serde, _existing_in_order(refs, found), None, filter
                        )
                    for snapshot, metadata in group:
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
        once_refs, chunked = _write_once_refs(entries)
        stored = await self._stored_ids_async(once_refs) if chunked else set()
        while True:
            regular, special = _pending_write_ops(entries, stored)
            writer = _AsyncBatchWriter(self.async_client)
            try:
                for kind, ref, data in regular + special:
                    await writer.add(kind, ref, data)
                await writer.flush()
                return
            except _CREATE_REJECTED:
                if writer.committed >= len(regular):
                    raise
                found = await self._stored_ids_async(once_refs)
                if found <= stored:
                    raise
                stored |= found

    async def _delete_checkpoint_async(
        self, writer: _AsyncBatchWriter, cp_ref: Any
    ) -> None:
        """Queue the deletion of a checkpoint; see `_delete_checkpoint_sync`."""
        ops: List[_Op] = []
        for name in (CHUNKS_COLLECTION, WRITES_COLLECTION):
            parts = _keys_only(cp_ref.collection(name))
            ops.extend(
                [("delete", part.reference, None) async for part in parts.stream()]
            )
        await writer.add_group([*ops, ("delete", cp_ref, None)])

    async def _delete_namespace_async(
        self, writer: _AsyncBatchWriter, checkpoints: Any
    ) -> None:
        """Delete every checkpoint of a namespace, stored or half-stored."""
        stored = [snap async for snap in _keys_only(checkpoints).stream()]
        for snapshot in stored:
            await self._delete_checkpoint_async(writer, snapshot.reference)
        await writer.flush()
        # Anything still listed belongs to a checkpoint that was never
        # committed: chunks or writes without a checkpoint document.
        for cp_ref in [ref async for ref in checkpoints.list_documents()]:
            await self._delete_checkpoint_async(writer, cp_ref)

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and pending write of a thread."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.delete_thread, thread_id)
            return

        thread_ref = self._thread_ref(self.async_client, str(thread_id))
        writer = _AsyncBatchWriter(self.async_client)
        namespaces = thread_ref.collection(NAMESPACES_COLLECTION)
        for ns_ref in [ref async for ref in namespaces.list_documents()]:
            await self._delete_namespace_async(
                writer, ns_ref.collection(CHECKPOINTS_COLLECTION)
            )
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
                source_cp = snapshot.reference
                # Writes before chunks; see `copy_thread`.
                source_writes = source_cp.collection(WRITES_COLLECTION)
                writes = [part async for part in source_writes.stream()]
                async for part in source_cp.collection(CHUNKS_COLLECTION).stream():
                    await writer.add(*_copy_of(part, target_cp, CHUNKS_COLLECTION))
                for part in writes:
                    await writer.add(*_copy_of(part, target_cp, WRITES_COLLECTION))
                document = dict(snapshot.to_dict() or {})
                document["thread_id"] = target
                await writer.add("set", target_cp, document)
        await writer.flush()

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Delete the checkpoints of the given runs; see `delete_for_runs`."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.delete_for_runs, run_ids)
            return

        wanted = _run_id_list(run_ids)
        found: Dict[str, Dict[str, Any]] = {}
        group = self.async_client.collection_group(CHECKPOINTS_COLLECTION)
        for query in _run_queries(group, wanted):
            async for snapshot in query.stream():
                _add_run_checkpoint(found, self.collection_name, snapshot)

        deletions: List[_RunDeletion] = []
        for doomed in found.values():
            deletion = _RunDeletion(self.serde, doomed)
            async for snapshot in _later_checkpoints_query(doomed).stream():
                deletion.add_later(snapshot)
            deletions.append(deletion)
        _refuse_blocked_run_deletions(deletions)

        writer = _AsyncBatchWriter(self.async_client)
        for deletion in deletions:
            for ref in deletion.orphaned:
                await writer.add("update", ref, {"parent_checkpoint_id": None})
            for ref in deletion.doomed:
                await self._delete_checkpoint_async(writer, ref)
        await writer.flush()

    async def _heads_async(self, thread_id: str) -> List[_Head]:
        """Read the newest checkpoint of every namespace of a thread."""
        thread_ref = self._thread_ref(self.async_client, thread_id)
        namespaces = thread_ref.collection(NAMESPACES_COLLECTION)
        heads: List[_Head] = []
        for ns_ref in [ref async for ref in namespaces.list_documents()]:
            checkpoints = ns_ref.collection(CHECKPOINTS_COLLECTION)
            newest = _checkpoint_page_query(checkpoints, None, 1, False)
            for snapshot in [snap async for snap in newest.stream()]:
                payload = await self._payload_async(snapshot)
                heads.append(_head(self.serde, checkpoints, snapshot, payload))
        return heads

    async def _keep_latest_async(self, heads: Sequence[_Head]) -> None:
        """Delete what precedes the given heads; see `prune`."""
        calls = _finished_subgraph_calls(heads)
        writer = _AsyncBatchWriter(self.async_client)
        for head in heads:
            if head.checkpoint_ns in calls:
                await self._delete_namespace_async(writer, head.checkpoints)
                continue
            if head.parent_checkpoint_id is not None:
                await writer.add("update", head.ref, {"parent_checkpoint_id": None})
            query = _older_checkpoints_query(head)
            for snapshot in [snap async for snap in query.stream()]:
                await self._delete_checkpoint_async(writer, snapshot.reference)
        await writer.flush()

    async def aprune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        """Prune the checkpoints of the given threads; see `prune`."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(lambda: self.prune(thread_ids, strategy=strategy))
            return

        threads = _prune_thread_ids(thread_ids, strategy)
        if strategy == "delete":
            for thread_id in threads:
                await self.adelete_thread(thread_id)
            return
        thread_heads = [
            (thread_id, await self._heads_async(thread_id)) for thread_id in threads
        ]
        _refuse_delta_threads(thread_heads)
        for _, heads in thread_heads:
            await self._keep_latest_async(heads)
