# LangGraph Checkpointer Resource Model in Firestore

This document explains how `FirestoreCheckpointSaver` maps LangGraph's
`BaseCheckpointSaver` concepts onto Google Cloud Firestore (Native mode)
collections, documents, fields, and queries.

## 1. Firestore Resource Hierarchy

Every checkpoint artifact lives under a single configurable top-level collection
(default: `LangGraphCheckpoints`):

```text
projects/{project}/databases/{database}/documents/
└── {collection}/                                   # Default: "LangGraphCheckpoints"
    └── {encoded_thread_id}/                        # Thread document
        └── namespaces/
            └── {encoded_checkpoint_ns}/            # Namespace document ("" -> "id_")
                ├── blobs/
                │   └── {encoded_channel_version}   # Channel state value blob
                └── checkpoints/
                    └── {encoded_checkpoint_id}/    # Checkpoint skeleton + metadata
                        └── writes/
                            └── {encoded_task_idx}  # Pending write from a task
```

### Why this 4-level hierarchy?

- **Thread isolation without cross-thread scans**: All namespaces, checkpoints,
  blobs, and writes for a thread sit under `{collection}/{encoded_thread_id}`.
  `delete_thread`, `copy_thread`, and `prune` touch only that thread's subtree
  without scanning other threads or risking `{thread_id}_{ns}` prefix
  collisions.
- **Zero manual indexes**: Every query runs within a single subcollection on a
  single field (`checkpoint_id` or `run_id`), so Firestore's automatic
  single-field indexes cover all reads out of the box.
- **Incremental channel blobs**: `channel_values` are decoupled from checkpoint
  documents into `blobs/` keyed by `(channel, version)`. Updating one channel in
  a super-step writes only that channel's blob instead of rewriting unchanged
  channels.

---

## 2. LangGraph-to-Firestore Mapping

| LangGraph Concept | Firestore Path | Stored Fields | Notes |
|---|---|---|---|
| **Thread** (`thread_id`) | `{collection}/{encoded_thread_id}` | `thread_id: str` | Materialized with `merge=True` so threads appear in console and `list_documents()`. |
| **Namespace** (`checkpoint_ns`) | `.../namespaces/{encoded_checkpoint_ns}` | `thread_id: str`<br>`checkpoint_ns: str` | Root graph uses `""` (encoded as `id_`); subgraphs use paths like `"child:1"`. |
| **Checkpoint** (`Checkpoint` + `CheckpointMetadata`) | `.../checkpoints/{encoded_checkpoint_id}` | `thread_id: str`<br>`checkpoint_ns: str`<br>`checkpoint_id: str`<br>`parent_checkpoint_id: str \| None`<br>`checkpoint_type: str`<br>`checkpoint_data: bytes`<br>`metadata_type: str`<br>`metadata_data: bytes`<br>`run_id: str \| None` | `checkpoint_data` stores the serialized checkpoint **without** `channel_values` (stored as native Firestore `Bytes`, no base64 overhead). `run_id` is promoted to a top-level field for `delete_for_runs`. |
| **Channel Blob** (`channel_values[ch]` at `channel_versions[ch]`) | `.../blobs/{encoded_channel_version}` | `channel: str`<br>`version: str`<br>`type: str`<br>`data: bytes` | Written only for channels listed in `new_versions`. Missing channel values store `type="empty", data=b""` and are omitted on read. |
| **Pending Write** (`put_writes`) | `.../checkpoints/{encoded_checkpoint_id}/writes/{encoded_task_idx}` | `task_id: str`<br>`idx: int`<br>`channel: str`<br>`task_path: str`<br>`value_type: str`<br>`value_data: bytes` | Special channels use negative indices from `WRITES_IDX_MAP` (`ERROR=-1`, `SCHEDULED=-2`, `INTERRUPT=-3`, `RESUME=-4`). On read, sorted by `(task_path, task_id, idx)` (`writes_sort_key`). |

---

## 3. Document ID Encoding

Firestore document IDs cannot be empty, cannot contain `/`, cannot be `.` or
`..`, cannot match `^__.*__$`, and cannot exceed 1,500 bytes. Because LangGraph
identifiers (`thread_id`, `checkpoint_ns`, channel names, task IDs) can contain
arbitrary strings, all dynamic document IDs are encoded deterministically:

```python
encoded = "id_" + urllib.parse.quote(raw, safe="")
if len(encoded.encode("utf-8")) > 1000:
    encoded = "sha256_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
```

Composite keys quote each component before joining with `:` so delimiters cannot
collide:

- **Blob doc ID**: `_encode_doc_id(f"{quote(channel, safe='')}:{quote(str(version), safe='')}")`
- **Write doc ID**: `_encode_doc_id(f"{quote(task_id, safe='')}:{idx}")`

| Raw Identifier | Encoded Document ID |
|---|---|
| `""` (root `checkpoint_ns`) | `id_` |
| `"thread-1"` | `id_thread-1` |
| `"child:1"` | `id_child%3A1` |
| `"org/user/../__root__"` | `id_org%2Fuser%2F..%2F__root__` |
| 1,200-byte string | `sha256_<64-char hex digest>` |

---

## 4. Operations, Firestore RPCs, and Index Usage

| Method (`sync` / `async`) | Firestore Operations | Index Used |
|---|---|---|
| `put` / `aput` | Batched `set()` for thread doc, namespace doc, changed `blobs/`, and checkpoint doc (chunked at 500 ops per `WriteBatch`). | None (direct writes) |
| `get_tuple` / `aget_tuple` (with `checkpoint_id`) | 1 `Document.get()` on checkpoint + 1 `get_all()` (`BatchGetDocuments`) for all referenced blobs + 1 `writes.stream()`. | None (point lookups + subcollection stream) |
| `get_tuple` / `aget_tuple` (latest, no `checkpoint_id`) | `checkpoints.order_by("checkpoint_id", DESCENDING).limit(1).stream()` + `get_all()` for blobs + `writes.stream()`. | Automatic single-field index on `checkpoint_id` |
| `list` / `alist` | Resolves target namespace(s), then `checkpoints.order_by("checkpoint_id", DESCENDING)` with optional `where("checkpoint_id", "<", before_id)` and `limit(n)` (when no metadata `filter` is set). Metadata `filter` is evaluated client-side on deserialized `metadata`. | Automatic single-field index on `checkpoint_id` |
| `put_writes` / `aput_writes` | 1 `get_all()` to skip already-written regular writes (`idx >= 0`, write-once idempotency), then batched `set()`. Special writes (`idx < 0`) always upsert. | None |
| `delete_thread` / `adelete_thread` | `list_documents()` over `namespaces` -> `checkpoints` -> `writes` and `blobs`, then batched `delete()` (500/batch). | None |
| `copy_thread` / `acopy_thread` | Streams all `namespaces`, `blobs`, `checkpoints` (rewriting `thread_id`), and `writes` from source thread and commits batched `set()` to target thread. | None |
| `prune` / `aprune` | `strategy="delete"` calls `delete_thread`. `strategy="keep_latest"` streams `checkpoints` descending per namespace, deletes all but the first (and their `writes`), and removes unreferenced `blobs`. | Automatic single-field index on `checkpoint_id` |
| `delete_for_runs` / `adelete_for_runs` | Walks threads and namespaces, querying `checkpoints.where("run_id", "in", chunk)` (chunks of 30), deletes matching checkpoints + `writes`, and prunes unreferenced `blobs`. | Automatic single-field index on `run_id` |

---

## 5. Limits & Operational Considerations

- **1 MiB Firestore document limit**: Each serialized checkpoint skeleton,
  channel blob, and pending write must fit within Firestore's 1 MiB single
  document limit. Splitting channel values into `blobs/` reduces document size
  across multiple channels, but a single unbounded message list channel can
  still approach 1 MiB unless pruned at the graph/reducer level.
- **Batch and filter chunking**: Multi-document writes/deletes are automatically
  split into chunks of 500 (`WRITE_BATCH_SIZE`), and `run_id in [...]` queries
  are split into chunks of 30 (`IN_FILTER_CHUNK_SIZE`).
- **`delete_for_runs` scaling**: To avoid requiring a manual Collection Group
  index on `checkpoints.run_id`, `delete_for_runs` walks thread/namespace
  subcollections. For deployments with very large thread counts that rely
  heavily on `delete_for_runs`, a Collection Group index override on `run_id`
  would be the natural future optimization.
- **Native mode required**: Firestore must be in Native mode (Datastore mode is
  not supported).
