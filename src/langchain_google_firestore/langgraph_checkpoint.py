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
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, cast
from urllib.parse import quote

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
WRITE_BATCH_SIZE = 500
IN_FILTER_CHUNK_SIZE = 30
_MAX_ENCODED_DOC_ID_BYTES = 1000
_NAMESPACES_SUBCOLLECTION = "namespaces"
_CHECKPOINTS_SUBCOLLECTION = "checkpoints"
_WRITES_SUBCOLLECTION = "writes"
_BLOBS_SUBCOLLECTION = "blobs"


def _encode_doc_id(raw: str) -> str:
    """Encode an arbitrary string into a valid, non-reserved Firestore doc ID."""
    encoded = "id_" + quote(raw, safe="")
    if len(encoded.encode("utf-8")) > _MAX_ENCODED_DOC_ID_BYTES:
        return "sha256_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return encoded


def _encode_blob_id(channel: str, version: str | int | float) -> str:
    """Build a collision-free Firestore doc ID for a (channel, version) blob."""
    return _encode_doc_id(f"{quote(channel, safe='')}:{quote(str(version), safe='')}")


def _encode_write_id(task_id: str, idx: int) -> str:
    """Build a collision-free Firestore doc ID for a (task_id, idx) write."""
    return _encode_doc_id(f"{quote(task_id, safe='')}:{idx}")


def _chunked(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    """Yield fixed-size chunks from a sequence."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _matches_metadata_filter(
    metadata: CheckpointMetadata,
    filter_criteria: Optional[dict[str, Any]],
) -> bool:
    """Return True if metadata satisfies every exact-match filter criterion."""
    if not filter_criteria:
        return True
    return all(metadata.get(key) == value for key, value in filter_criteria.items())


def _decode_pending_writes(
    serde: SerializerProtocol,
    write_dicts: Sequence[dict[str, Any]],
) -> list[PendingWrite]:
    """Sort pending writes in writes_sort_key order and deserialize values."""
    ordered = sorted(
        write_dicts,
        key=lambda item: (item.get("task_path", ""), item["task_id"], item["idx"]),
    )
    return [
        (
            item["task_id"],
            item["channel"],
            serde.loads_typed((item["value_type"], item["value_data"])),
        )
        for item in ordered
    ]


def _decode_channel_values(
    serde: SerializerProtocol,
    channel_versions: ChannelVersions,
    blob_snapshots: Sequence[Any],
) -> dict[str, Any]:
    """Reconstruct channel_values from fetched Firestore blob snapshots."""
    blobs_by_id: dict[str, dict[str, Any]] = {}
    for snapshot in blob_snapshots:
        if snapshot.exists:
            blobs_by_id[snapshot.id] = snapshot.to_dict() or {}

    channel_values: dict[str, Any] = {}
    for channel, version in channel_versions.items():
        blob = blobs_by_id.get(_encode_blob_id(channel, version))
        if blob is None or blob.get("type") == "empty":
            continue
        channel_values[channel] = serde.loads_typed((blob["type"], blob["data"]))
    return channel_values


def _referenced_blob_ids(
    serde: SerializerProtocol,
    checkpoint_dicts: Sequence[dict[str, Any]],
) -> set[str]:
    """Return the set of blob doc IDs referenced by the given checkpoint docs."""
    referenced: set[str] = set()
    for data in checkpoint_dicts:
        checkpoint_dict = serde.loads_typed(
            (data["checkpoint_type"], data["checkpoint_data"])
        )
        for channel, version in checkpoint_dict.get("channel_versions", {}).items():
            referenced.add(_encode_blob_id(channel, version))
    return referenced


def _build_checkpoint_tuple(
    serde: SerializerProtocol,
    data: dict[str, Any],
    checkpoint_dict: dict[str, Any],
    channel_values: dict[str, Any],
    pending_writes: list[PendingWrite],
    metadata: Optional[CheckpointMetadata] = None,
) -> CheckpointTuple:
    """Assemble a CheckpointTuple from decoded Firestore document data."""
    thread_id: str = data["thread_id"]
    checkpoint_ns: str = data["checkpoint_ns"]
    checkpoint_id: str = data["checkpoint_id"]
    parent_checkpoint_id: Optional[str] = data.get("parent_checkpoint_id")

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
    checkpoint_payload = cast(
        Checkpoint,
        {
            **checkpoint_dict,
            "channel_values": channel_values,
        },
    )
    return CheckpointTuple(
        config={
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        },
        checkpoint=checkpoint_payload,
        metadata=resolved_metadata,
        parent_config=parent_config,
        pending_writes=pending_writes,
    )


class FirestoreCheckpointSaver(BaseCheckpointSaver[str]):
    """LangGraph checkpointer backed by Google Cloud Firestore (Native mode).

    Checkpoints are stored hierarchically without requiring custom composite
    indexes::

        {collection}/
          {encoded_thread_id}/
            namespaces/
              {encoded_checkpoint_ns}/
                blobs/
                  {encoded_channel_version}
                checkpoints/
                  {encoded_checkpoint_id}/
                    writes/
                      {encoded_task_idx}

    Both synchronous (``client``) and native asynchronous (``async_client``)
    Firestore clients are supported. If only a synchronous ``client`` is
    supplied, async methods delegate to that client via ``asyncio.to_thread``.

    Args:
        collection: Top-level Firestore collection path for storing
            checkpoints. Defaults to ``"LangGraphCheckpoints"``.
        client: Optional synchronous ``google.cloud.firestore.Client``.
        async_client: Optional asynchronous
            ``google.cloud.firestore.AsyncClient``.
        serde: Optional serializer for encoding/decoding checkpoints and
            values. Defaults to LangGraph's ``JsonPlusSerializer``.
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
        self._sync_client_injected = client is not None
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
        """Return the synchronous Firestore client, creating one lazily."""
        if self._client is None:
            self._client = client_with_user_agent(USER_AGENT, None)
        return self._client

    @property
    def async_client(self) -> AsyncClient:
        """Return the asynchronous Firestore client, creating one lazily."""
        if self._async_client is None:
            self._async_client = async_client_with_user_agent(USER_AGENT, None)
        return self._async_client

    def _use_sync_in_thread(self) -> bool:
        """Use worker-thread delegation when only a sync client was injected."""
        return self._async_client is None and self._sync_client_injected

    def _thread_ref(self, firestore_client: Any, thread_id: str) -> Any:
        return firestore_client.collection(self.collection_name).document(
            _encode_doc_id(thread_id)
        )

    def _namespace_ref(
        self, firestore_client: Any, thread_id: str, checkpoint_ns: str
    ) -> Any:
        return (
            self._thread_ref(firestore_client, thread_id)
            .collection(_NAMESPACES_SUBCOLLECTION)
            .document(_encode_doc_id(checkpoint_ns))
        )

    def _prepare_put_ops(
        self,
        firestore_client: Any,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> Tuple[RunnableConfig, list[Tuple[Any, dict[str, Any], bool]]]:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id: Optional[str] = config["configurable"].get(
            "checkpoint_id"
        )
        checkpoint_id: str = checkpoint["id"]

        checkpoint_copy: dict[str, Any] = dict(checkpoint)
        channel_values: dict[str, Any] = checkpoint_copy.pop("channel_values", {})
        checkpoint_type, checkpoint_data = self.serde.dumps_typed(checkpoint_copy)

        full_metadata = get_checkpoint_metadata(config, metadata)
        metadata_type, metadata_data = self.serde.dumps_typed(full_metadata)
        raw_run_id = full_metadata.get("run_id")
        run_id = raw_run_id if isinstance(raw_run_id, str) else None

        thread_ref = self._thread_ref(firestore_client, thread_id)
        ns_ref = self._namespace_ref(firestore_client, thread_id, checkpoint_ns)
        blobs_col = ns_ref.collection(_BLOBS_SUBCOLLECTION)
        cp_ref = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION).document(
            _encode_doc_id(checkpoint_id)
        )

        ops: list[Tuple[Any, dict[str, Any], bool]] = [
            (thread_ref, {"thread_id": thread_id}, True),
            (
                ns_ref,
                {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns},
                True,
            ),
        ]
        for channel, version in new_versions.items():
            if channel in channel_values:
                blob_type, blob_data = self.serde.dumps_typed(channel_values[channel])
            else:
                blob_type, blob_data = "empty", b""
            blob_ref = blobs_col.document(_encode_blob_id(channel, version))
            ops.append(
                (
                    blob_ref,
                    {
                        "channel": channel,
                        "version": str(version),
                        "type": blob_type,
                        "data": blob_data,
                    },
                    False,
                )
            )

        ops.append(
            (
                cp_ref,
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                    "parent_checkpoint_id": parent_checkpoint_id,
                    "checkpoint_type": checkpoint_type,
                    "checkpoint_data": checkpoint_data,
                    "metadata_type": metadata_type,
                    "metadata_data": metadata_data,
                    "run_id": run_id,
                },
                False,
            )
        )

        stored_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        return stored_config, ops

    def _prepare_write_entries(
        self,
        firestore_client: Any,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> list[Tuple[int, Any, dict[str, Any]]]:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id: str = config["configurable"]["checkpoint_id"]

        writes_col = (
            self._namespace_ref(firestore_client, thread_id, checkpoint_ns)
            .collection(_CHECKPOINTS_SUBCOLLECTION)
            .document(_encode_doc_id(checkpoint_id))
            .collection(_WRITES_SUBCOLLECTION)
        )

        entries: list[Tuple[int, Any, dict[str, Any]]] = []
        for idx, (channel, value) in enumerate(writes):
            write_idx = WRITES_IDX_MAP.get(channel, idx)
            value_type, value_data = self.serde.dumps_typed(value)
            write_ref = writes_col.document(_encode_write_id(task_id, write_idx))
            entries.append(
                (
                    write_idx,
                    write_ref,
                    {
                        "task_id": task_id,
                        "idx": write_idx,
                        "channel": channel,
                        "task_path": task_path,
                        "value_type": value_type,
                        "value_data": value_data,
                    },
                )
            )
        return entries

    # ------------------------------------------------------------------
    # Synchronous batch & helper methods
    # ------------------------------------------------------------------

    def _commit_sets_sync(
        self, ops: Sequence[Tuple[Any, dict[str, Any], bool]]
    ) -> None:
        for chunk in _chunked(ops, WRITE_BATCH_SIZE):
            batch = self.client.batch()
            for doc_ref, data, merge in chunk:
                batch.set(doc_ref, data, merge=merge)
            batch.commit()

    def _commit_deletes_sync(self, refs: Sequence[Any]) -> None:
        for chunk in _chunked(refs, WRITE_BATCH_SIZE):
            batch = self.client.batch()
            for doc_ref in chunk:
                batch.delete(doc_ref)
            batch.commit()

    def _load_tuple_sync(
        self,
        ns_ref: Any,
        cp_snapshot: Any,
        metadata: Optional[CheckpointMetadata] = None,
    ) -> CheckpointTuple:
        data = cp_snapshot.to_dict() or {}
        checkpoint_dict = self.serde.loads_typed(
            (data["checkpoint_type"], data["checkpoint_data"])
        )
        channel_versions: ChannelVersions = checkpoint_dict.get("channel_versions", {})

        blob_snapshots: List[Any] = []
        if channel_versions:
            blobs_col = ns_ref.collection(_BLOBS_SUBCOLLECTION)
            blob_refs = [
                blobs_col.document(_encode_blob_id(channel, version))
                for channel, version in channel_versions.items()
            ]
            blob_snapshots = list(self.client.get_all(blob_refs))

        channel_values = _decode_channel_values(
            self.serde, channel_versions, blob_snapshots
        )
        write_dicts = [
            w.to_dict() or {}
            for w in cp_snapshot.reference.collection(_WRITES_SUBCOLLECTION).stream()
        ]
        pending_writes = _decode_pending_writes(self.serde, write_dicts)
        return _build_checkpoint_tuple(
            self.serde,
            data,
            checkpoint_dict,
            channel_values,
            pending_writes,
            metadata=metadata,
        )

    def _iter_namespace_refs_sync(self, config: Optional[RunnableConfig]) -> list[Any]:
        configurable = config.get("configurable", {}) if config else {}
        thread_id = configurable.get("thread_id")
        if thread_id is None:
            refs: list[Any] = []
            for thread_ref in self.client.collection(
                self.collection_name
            ).list_documents():
                refs.extend(
                    thread_ref.collection(_NAMESPACES_SUBCOLLECTION).list_documents()
                )
            return refs

        checkpoint_ns = configurable.get("checkpoint_ns")
        if checkpoint_ns is not None:
            return [self._namespace_ref(self.client, thread_id, checkpoint_ns)]

        thread_ref = self._thread_ref(self.client, thread_id)
        return list(thread_ref.collection(_NAMESPACES_SUBCOLLECTION).list_documents())

    def _prune_unreferenced_blobs_sync(
        self, ns_ref: Any, kept_checkpoint_dicts: Sequence[dict[str, Any]]
    ) -> None:
        referenced = _referenced_blob_ids(self.serde, kept_checkpoint_dicts)
        stale_blob_refs = [
            blob_ref
            for blob_ref in ns_ref.collection(_BLOBS_SUBCOLLECTION).list_documents()
            if blob_ref.id not in referenced
        ]
        self._commit_deletes_sync(stale_blob_refs)

    # ------------------------------------------------------------------
    # Synchronous BaseCheckpointSaver methods
    # ------------------------------------------------------------------

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Fetch a checkpoint tuple from Firestore."""
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        ns_ref = self._namespace_ref(self.client, thread_id, checkpoint_ns)
        checkpoints_col = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)

        if checkpoint_id:
            snapshot = checkpoints_col.document(_encode_doc_id(checkpoint_id)).get()
            if not snapshot.exists:
                return None
            return self._load_tuple_sync(ns_ref, snapshot)

        snapshots = list(
            checkpoints_col.order_by(
                "checkpoint_id", direction=firestore.Query.DESCENDING
            )
            .limit(1)
            .stream()
        )
        if not snapshots:
            return None
        return self._load_tuple_sync(ns_ref, snapshots[0])

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints matching the given criteria, newest first."""
        if limit is not None and limit <= 0:
            return

        remaining = limit
        config_checkpoint_id = (
            get_checkpoint_id(config) if config and "configurable" in config else None
        )
        before_id = (
            get_checkpoint_id(before) if before and "configurable" in before else None
        )

        for ns_ref in self._iter_namespace_refs_sync(config):
            checkpoints_col = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)
            if config_checkpoint_id is not None:
                snap = checkpoints_col.document(
                    _encode_doc_id(config_checkpoint_id)
                ).get()
                docs = [snap] if snap.exists else []
            else:
                query = checkpoints_col.order_by(
                    "checkpoint_id", direction=firestore.Query.DESCENDING
                )
                if before_id is not None:
                    query = query.where(
                        filter=FieldFilter("checkpoint_id", "<", before_id)
                    )
                if not filter and remaining is not None:
                    query = query.limit(remaining)
                docs = list(query.stream())

            for snap in docs:
                data = snap.to_dict() or {}
                if before_id is not None and data["checkpoint_id"] >= before_id:
                    continue
                metadata: CheckpointMetadata = self.serde.loads_typed(
                    (data["metadata_type"], data["metadata_data"])
                )
                if not _matches_metadata_filter(metadata, filter):
                    continue
                yield self._load_tuple_sync(ns_ref, snap, metadata=metadata)
                if remaining is not None:
                    remaining -= 1
                    if remaining <= 0:
                        return

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store a checkpoint and its updated channel blobs in Firestore."""
        stored_config, ops = self._prepare_put_ops(
            self.client, config, checkpoint, metadata, new_versions
        )
        self._commit_sets_sync(ops)
        return stored_config

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store pending writes linked to a checkpoint."""
        if not writes:
            return

        entries = self._prepare_write_entries(
            self.client, config, writes, task_id, task_path
        )
        regular_refs = [ref for write_idx, ref, _ in entries if write_idx >= 0]
        existing_ids: set[str] = set()
        if regular_refs:
            for snap in self.client.get_all(regular_refs):
                if snap.exists:
                    existing_ids.add(snap.id)

        ops: List[Tuple[Any, dict[str, Any], bool]] = []
        for write_idx, write_ref, data in entries:
            if write_idx >= 0 and write_ref.id in existing_ids:
                continue
            ops.append((write_ref, data, False))
        self._commit_sets_sync(ops)

    def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints, blobs, and writes for a thread ID."""
        thread_ref = self._thread_ref(self.client, thread_id)
        refs_to_delete: List[Any] = []
        for ns_ref in thread_ref.collection(_NAMESPACES_SUBCOLLECTION).list_documents():
            for cp_ref in ns_ref.collection(
                _CHECKPOINTS_SUBCOLLECTION
            ).list_documents():
                refs_to_delete.extend(
                    cp_ref.collection(_WRITES_SUBCOLLECTION).list_documents()
                )
                refs_to_delete.append(cp_ref)
            refs_to_delete.extend(
                ns_ref.collection(_BLOBS_SUBCOLLECTION).list_documents()
            )
            refs_to_delete.append(ns_ref)
        refs_to_delete.append(thread_ref)
        self._commit_deletes_sync(refs_to_delete)

    def delete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Delete all checkpoints and writes associated with the given run IDs."""
        if not run_ids:
            return

        unique_run_ids = list(dict.fromkeys(run_ids))
        for thread_ref in self.client.collection(self.collection_name).list_documents():
            for ns_ref in thread_ref.collection(
                _NAMESPACES_SUBCOLLECTION
            ).list_documents():
                checkpoints_col = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)
                matched_refs: dict[str, Any] = {}
                for chunk in _chunked(unique_run_ids, IN_FILTER_CHUNK_SIZE):
                    query = checkpoints_col.where(
                        filter=FieldFilter("run_id", "in", list(chunk))
                    )
                    for snap in query.stream():
                        matched_refs[snap.id] = snap.reference

                if not matched_refs:
                    continue

                refs_to_delete: List[Any] = []
                for cp_ref in matched_refs.values():
                    refs_to_delete.extend(
                        cp_ref.collection(_WRITES_SUBCOLLECTION).list_documents()
                    )
                    refs_to_delete.append(cp_ref)
                self._commit_deletes_sync(refs_to_delete)

                remaining_dicts = [
                    snap.to_dict() or {} for snap in checkpoints_col.stream()
                ]
                self._prune_unreferenced_blobs_sync(ns_ref, remaining_dicts)

    def copy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Copy all checkpoints, blobs, and writes to a target thread ID."""
        if source_thread_id == target_thread_id:
            return

        src_thread_ref = self._thread_ref(self.client, source_thread_id)
        dst_thread_ref = self._thread_ref(self.client, target_thread_id)
        src_namespaces = list(
            src_thread_ref.collection(_NAMESPACES_SUBCOLLECTION).list_documents()
        )
        if not src_namespaces:
            return

        ops: List[Tuple[Any, dict[str, Any], bool]] = [
            (dst_thread_ref, {"thread_id": target_thread_id}, True)
        ]
        for src_ns_ref in src_namespaces:
            dst_ns_ref = dst_thread_ref.collection(_NAMESPACES_SUBCOLLECTION).document(
                src_ns_ref.id
            )
            src_ns_snap = src_ns_ref.get()
            if src_ns_snap.exists:
                ns_data = dict(src_ns_snap.to_dict() or {})
                ns_data["thread_id"] = target_thread_id
                ops.append((dst_ns_ref, ns_data, True))

            for blob_snap in src_ns_ref.collection(_BLOBS_SUBCOLLECTION).stream():
                ops.append(
                    (
                        dst_ns_ref.collection(_BLOBS_SUBCOLLECTION).document(
                            blob_snap.id
                        ),
                        dict(blob_snap.to_dict() or {}),
                        False,
                    )
                )

            for cp_snap in src_ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION).stream():
                cp_data = dict(cp_snap.to_dict() or {})
                cp_data["thread_id"] = target_thread_id
                dst_cp_ref = dst_ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION).document(
                    cp_snap.id
                )
                ops.append((dst_cp_ref, cp_data, False))

                for write_snap in cp_snap.reference.collection(
                    _WRITES_SUBCOLLECTION
                ).stream():
                    ops.append(
                        (
                            dst_cp_ref.collection(_WRITES_SUBCOLLECTION).document(
                                write_snap.id
                            ),
                            dict(write_snap.to_dict() or {}),
                            False,
                        )
                    )

        self._commit_sets_sync(ops)

    def prune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        """Prune checkpoints for the given threads.

        Args:
            thread_ids: The thread IDs to prune.
            strategy: ``"keep_latest"`` retains only the most recent checkpoint
                per namespace; ``"delete"`` removes all checkpoints.
        """
        if strategy not in ("keep_latest", "delete"):
            raise ValueError(
                f"Unsupported prune strategy {strategy!r}; "
                "expected 'keep_latest' or 'delete'."
            )
        if not thread_ids:
            return

        if strategy == "delete":
            for thread_id in thread_ids:
                self.delete_thread(thread_id)
            return

        for thread_id in thread_ids:
            thread_ref = self._thread_ref(self.client, thread_id)
            for ns_ref in thread_ref.collection(
                _NAMESPACES_SUBCOLLECTION
            ).list_documents():
                checkpoints = list(
                    ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)
                    .order_by("checkpoint_id", direction=firestore.Query.DESCENDING)
                    .stream()
                )
                if len(checkpoints) <= 1:
                    continue

                latest_dict = checkpoints[0].to_dict() or {}
                refs_to_delete: List[Any] = []
                for stale_cp in checkpoints[1:]:
                    refs_to_delete.extend(
                        stale_cp.reference.collection(
                            _WRITES_SUBCOLLECTION
                        ).list_documents()
                    )
                    refs_to_delete.append(stale_cp.reference)
                self._commit_deletes_sync(refs_to_delete)
                self._prune_unreferenced_blobs_sync(ns_ref, [latest_dict])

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
    # Asynchronous batch & helper methods
    # ------------------------------------------------------------------

    async def _commit_sets_async(
        self, ops: Sequence[Tuple[Any, dict[str, Any], bool]]
    ) -> None:
        for chunk in _chunked(ops, WRITE_BATCH_SIZE):
            batch = self.async_client.batch()
            for doc_ref, data, merge in chunk:
                batch.set(doc_ref, data, merge=merge)
            await batch.commit()

    async def _commit_deletes_async(self, refs: Sequence[Any]) -> None:
        for chunk in _chunked(refs, WRITE_BATCH_SIZE):
            batch = self.async_client.batch()
            for doc_ref in chunk:
                batch.delete(doc_ref)
            await batch.commit()

    async def _load_tuple_async(
        self,
        ns_ref: Any,
        cp_snapshot: Any,
        metadata: Optional[CheckpointMetadata] = None,
    ) -> CheckpointTuple:
        data = cp_snapshot.to_dict() or {}
        checkpoint_dict = self.serde.loads_typed(
            (data["checkpoint_type"], data["checkpoint_data"])
        )
        channel_versions: ChannelVersions = checkpoint_dict.get("channel_versions", {})

        blob_snapshots: List[Any] = []
        if channel_versions:
            blobs_col = ns_ref.collection(_BLOBS_SUBCOLLECTION)
            blob_refs = [
                blobs_col.document(_encode_blob_id(channel, version))
                for channel, version in channel_versions.items()
            ]
            blob_snapshots = [
                snap async for snap in self.async_client.get_all(blob_refs)
            ]

        channel_values = _decode_channel_values(
            self.serde, channel_versions, blob_snapshots
        )
        write_dicts = [
            w.to_dict() or {}
            async for w in cp_snapshot.reference.collection(
                _WRITES_SUBCOLLECTION
            ).stream()
        ]
        pending_writes = _decode_pending_writes(self.serde, write_dicts)
        return _build_checkpoint_tuple(
            self.serde,
            data,
            checkpoint_dict,
            channel_values,
            pending_writes,
            metadata=metadata,
        )

    async def _iter_namespace_refs_async(
        self, config: Optional[RunnableConfig]
    ) -> List[Any]:
        configurable = config.get("configurable", {}) if config else {}
        thread_id = configurable.get("thread_id")
        if thread_id is None:
            refs: List[Any] = []
            async for thread_ref in self.async_client.collection(
                self.collection_name
            ).list_documents():
                async for ns_ref in thread_ref.collection(
                    _NAMESPACES_SUBCOLLECTION
                ).list_documents():
                    refs.append(ns_ref)
            return refs

        checkpoint_ns = configurable.get("checkpoint_ns")
        if checkpoint_ns is not None:
            return [self._namespace_ref(self.async_client, thread_id, checkpoint_ns)]

        thread_ref = self._thread_ref(self.async_client, thread_id)
        return [
            ns_ref
            async for ns_ref in thread_ref.collection(
                _NAMESPACES_SUBCOLLECTION
            ).list_documents()
        ]

    async def _prune_unreferenced_blobs_async(
        self, ns_ref: Any, kept_checkpoint_dicts: Sequence[dict[str, Any]]
    ) -> None:
        referenced = _referenced_blob_ids(self.serde, kept_checkpoint_dicts)
        stale_blob_refs = [
            blob_ref
            async for blob_ref in ns_ref.collection(
                _BLOBS_SUBCOLLECTION
            ).list_documents()
            if blob_ref.id not in referenced
        ]
        await self._commit_deletes_async(stale_blob_refs)

    # ------------------------------------------------------------------
    # Asynchronous BaseCheckpointSaver methods
    # ------------------------------------------------------------------

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Asynchronously fetch a checkpoint tuple from Firestore."""
        if self._use_sync_in_thread():
            return await asyncio.to_thread(self.get_tuple, config)

        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        ns_ref = self._namespace_ref(self.async_client, thread_id, checkpoint_ns)
        checkpoints_col = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)

        if checkpoint_id:
            snapshot = await checkpoints_col.document(
                _encode_doc_id(checkpoint_id)
            ).get()
            if not snapshot.exists:
                return None
            return await self._load_tuple_async(ns_ref, snapshot)

        snapshots = [
            snap
            async for snap in checkpoints_col.order_by(
                "checkpoint_id", direction=firestore.Query.DESCENDING
            )
            .limit(1)
            .stream()
        ]
        if not snapshots:
            return None
        return await self._load_tuple_async(ns_ref, snapshots[0])

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Asynchronously list checkpoints matching the criteria, newest first."""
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
        config_checkpoint_id = (
            get_checkpoint_id(config) if config and "configurable" in config else None
        )
        before_id = (
            get_checkpoint_id(before) if before and "configurable" in before else None
        )

        for ns_ref in await self._iter_namespace_refs_async(config):
            checkpoints_col = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)
            if config_checkpoint_id is not None:
                snap = await checkpoints_col.document(
                    _encode_doc_id(config_checkpoint_id)
                ).get()
                docs = [snap] if snap.exists else []
            else:
                query = checkpoints_col.order_by(
                    "checkpoint_id", direction=firestore.Query.DESCENDING
                )
                if before_id is not None:
                    query = query.where(
                        filter=FieldFilter("checkpoint_id", "<", before_id)
                    )
                if not filter and remaining is not None:
                    query = query.limit(remaining)
                docs = [snap async for snap in query.stream()]

            for snap in docs:
                data = snap.to_dict() or {}
                if before_id is not None and data["checkpoint_id"] >= before_id:
                    continue
                metadata: CheckpointMetadata = self.serde.loads_typed(
                    (data["metadata_type"], data["metadata_data"])
                )
                if not _matches_metadata_filter(metadata, filter):
                    continue
                yield await self._load_tuple_async(ns_ref, snap, metadata=metadata)
                if remaining is not None:
                    remaining -= 1
                    if remaining <= 0:
                        return

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Asynchronously store a checkpoint and its channel blobs."""
        if self._use_sync_in_thread():
            return await asyncio.to_thread(
                self.put, config, checkpoint, metadata, new_versions
            )

        stored_config, ops = self._prepare_put_ops(
            self.async_client, config, checkpoint, metadata, new_versions
        )
        await self._commit_sets_async(ops)
        return stored_config

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Asynchronously store pending writes linked to a checkpoint."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)
            return

        if not writes:
            return

        entries = self._prepare_write_entries(
            self.async_client, config, writes, task_id, task_path
        )
        regular_refs = [ref for write_idx, ref, _ in entries if write_idx >= 0]
        existing_ids: set[str] = set()
        if regular_refs:
            async for snap in self.async_client.get_all(regular_refs):
                if snap.exists:
                    existing_ids.add(snap.id)

        ops: List[Tuple[Any, dict[str, Any], bool]] = []
        for write_idx, write_ref, data in entries:
            if write_idx >= 0 and write_ref.id in existing_ids:
                continue
            ops.append((write_ref, data, False))
        await self._commit_sets_async(ops)

    async def adelete_thread(self, thread_id: str) -> None:
        """Asynchronously delete all checkpoints, blobs, and writes for a thread."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.delete_thread, thread_id)
            return

        thread_ref = self._thread_ref(self.async_client, thread_id)
        refs_to_delete: List[Any] = []
        async for ns_ref in thread_ref.collection(
            _NAMESPACES_SUBCOLLECTION
        ).list_documents():
            async for cp_ref in ns_ref.collection(
                _CHECKPOINTS_SUBCOLLECTION
            ).list_documents():
                async for write_ref in cp_ref.collection(
                    _WRITES_SUBCOLLECTION
                ).list_documents():
                    refs_to_delete.append(write_ref)
                refs_to_delete.append(cp_ref)
            async for blob_ref in ns_ref.collection(
                _BLOBS_SUBCOLLECTION
            ).list_documents():
                refs_to_delete.append(blob_ref)
            refs_to_delete.append(ns_ref)
        refs_to_delete.append(thread_ref)
        await self._commit_deletes_async(refs_to_delete)

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Asynchronously delete all checkpoints and writes for the given runs."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.delete_for_runs, run_ids)
            return

        if not run_ids:
            return

        unique_run_ids = list(dict.fromkeys(run_ids))
        async for thread_ref in self.async_client.collection(
            self.collection_name
        ).list_documents():
            async for ns_ref in thread_ref.collection(
                _NAMESPACES_SUBCOLLECTION
            ).list_documents():
                checkpoints_col = ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)
                matched_refs: dict[str, Any] = {}
                for chunk in _chunked(unique_run_ids, IN_FILTER_CHUNK_SIZE):
                    query = checkpoints_col.where(
                        filter=FieldFilter("run_id", "in", list(chunk))
                    )
                    async for snap in query.stream():
                        matched_refs[snap.id] = snap.reference

                if not matched_refs:
                    continue

                refs_to_delete: List[Any] = []
                for cp_ref in matched_refs.values():
                    async for write_ref in cp_ref.collection(
                        _WRITES_SUBCOLLECTION
                    ).list_documents():
                        refs_to_delete.append(write_ref)
                    refs_to_delete.append(cp_ref)
                await self._commit_deletes_async(refs_to_delete)

                remaining_dicts = [
                    snap.to_dict() or {} async for snap in checkpoints_col.stream()
                ]
                await self._prune_unreferenced_blobs_async(ns_ref, remaining_dicts)

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Asynchronously copy all checkpoints, blobs, and writes to a target thread."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(
                self.copy_thread, source_thread_id, target_thread_id
            )
            return

        if source_thread_id == target_thread_id:
            return

        src_thread_ref = self._thread_ref(self.async_client, source_thread_id)
        dst_thread_ref = self._thread_ref(self.async_client, target_thread_id)
        src_namespaces = [
            ns_ref
            async for ns_ref in src_thread_ref.collection(
                _NAMESPACES_SUBCOLLECTION
            ).list_documents()
        ]
        if not src_namespaces:
            return

        ops: List[Tuple[Any, dict[str, Any], bool]] = [
            (dst_thread_ref, {"thread_id": target_thread_id}, True)
        ]
        for src_ns_ref in src_namespaces:
            dst_ns_ref = dst_thread_ref.collection(_NAMESPACES_SUBCOLLECTION).document(
                src_ns_ref.id
            )
            src_ns_snap = await src_ns_ref.get()
            if src_ns_snap.exists:
                ns_data = dict(src_ns_snap.to_dict() or {})
                ns_data["thread_id"] = target_thread_id
                ops.append((dst_ns_ref, ns_data, True))

            async for blob_snap in src_ns_ref.collection(_BLOBS_SUBCOLLECTION).stream():
                ops.append(
                    (
                        dst_ns_ref.collection(_BLOBS_SUBCOLLECTION).document(
                            blob_snap.id
                        ),
                        dict(blob_snap.to_dict() or {}),
                        False,
                    )
                )

            async for cp_snap in src_ns_ref.collection(
                _CHECKPOINTS_SUBCOLLECTION
            ).stream():
                cp_data = dict(cp_snap.to_dict() or {})
                cp_data["thread_id"] = target_thread_id
                dst_cp_ref = dst_ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION).document(
                    cp_snap.id
                )
                ops.append((dst_cp_ref, cp_data, False))

                async for write_snap in cp_snap.reference.collection(
                    _WRITES_SUBCOLLECTION
                ).stream():
                    ops.append(
                        (
                            dst_cp_ref.collection(_WRITES_SUBCOLLECTION).document(
                                write_snap.id
                            ),
                            dict(write_snap.to_dict() or {}),
                            False,
                        )
                    )

        await self._commit_sets_async(ops)

    async def aprune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        """Asynchronously prune checkpoints for the given threads."""
        if self._use_sync_in_thread():
            await asyncio.to_thread(self.prune, thread_ids, strategy=strategy)
            return

        if strategy not in ("keep_latest", "delete"):
            raise ValueError(
                f"Unsupported prune strategy {strategy!r}; "
                "expected 'keep_latest' or 'delete'."
            )
        if not thread_ids:
            return

        if strategy == "delete":
            for thread_id in thread_ids:
                await self.adelete_thread(thread_id)
            return

        for thread_id in thread_ids:
            thread_ref = self._thread_ref(self.async_client, thread_id)
            async for ns_ref in thread_ref.collection(
                _NAMESPACES_SUBCOLLECTION
            ).list_documents():
                checkpoints = [
                    snap
                    async for snap in ns_ref.collection(_CHECKPOINTS_SUBCOLLECTION)
                    .order_by("checkpoint_id", direction=firestore.Query.DESCENDING)
                    .stream()
                ]
                if len(checkpoints) <= 1:
                    continue

                latest_dict = checkpoints[0].to_dict() or {}
                refs_to_delete: List[Any] = []
                for stale_cp in checkpoints[1:]:
                    async for write_ref in stale_cp.reference.collection(
                        _WRITES_SUBCOLLECTION
                    ).list_documents():
                        refs_to_delete.append(write_ref)
                    refs_to_delete.append(stale_cp.reference)
                await self._commit_deletes_async(refs_to_delete)
                await self._prune_unreferenced_blobs_async(ns_ref, [latest_dict])
