# How `FirestoreCheckpointSaver` stores LangGraph checkpoints

`FirestoreCheckpointSaver` implements LangGraph's `BaseCheckpointSaver` on
Firestore in Native mode. This page describes the documents it writes, the
Firestore calls behind each method, and what to know before relying on it.

## Layout

```text
{collection}/                                   default: LangGraphCheckpoints
  {thread}/                                     path segment only, no document
    langgraph_namespaces/
      {checkpoint_ns}/                          path segment only, no document
        langgraph_checkpoints/
          {checkpoint_id}                       one document per checkpoint
            langgraph_writes/
              {task_id and index}               one document per pending write
            langgraph_chunks/
              {chunk}                           only for values over ~900 KB
```

Each checkpoint is self-contained. Its document holds the whole serialized
checkpoint, channel values included, and no document is shared between
checkpoints. Deleting or copying a checkpoint only touches its own subtree.

Threads and namespaces are not stored as documents. They are path segments,
and Firestore lists a parent that only has subcollections as a missing
document. A checkpoint write therefore never touches a document that other
checkpoints of the same thread also write.

## Documents

| Document | Fields |
|---|---|
| Checkpoint: `langgraph_checkpoints/{checkpoint_id}` | `thread_id`, `checkpoint_ns`, `checkpoint_id`, `parent_checkpoint_id`, `run_id` (only when the metadata has one), `checkpoint_type`, `checkpoint_data` (bytes, absent when chunked), `checkpoint_size`, `chunk_count`, `chunk_sha256` (only when chunked), `metadata_type`, `metadata_data` (bytes) |
| Pending write: `langgraph_writes/{id}` | `task_id`, `idx`, `channel`, `task_path`, `value_type`, `value_data` (bytes, absent when chunked), `value_size`, `chunk_count`, `chunk_sha256` (only when chunked) |
| Chunk: `langgraph_chunks/{id}` | `data` (bytes) |

`checkpoint_type`, `metadata_type` and `value_type` are the type tags returned
by the serializer (`JsonPlusSerializer` by default). The payloads are stored as
Firestore bytes and are opaque to queries.

`run_id` is a copy of `metadata["run_id"]`, kept as a field so that
`delete_for_runs` can query it. LangGraph sets it when the run's config has
`config["metadata"]["run_id"]`.

A pending write's `idx` is its position in the task's write list. Writes to
LangGraph's special channels use the fixed negative indexes from
`WRITES_IDX_MAP`. Pending writes are returned ordered by
`(task_path, task_id, idx)`.

## Values larger than one document

Firestore limits a document to 1 MiB. The saver counts a document the way
Firestore does: its name, its field names and every value, with strings in
UTF-8 bytes. When a checkpoint document or a pending write document would be
larger than 900,000 bytes with its payload inline, the payload is split into
`langgraph_chunks` documents of at most 900,000 bytes:

- checkpoint payload: `cp_{sha256}_000000`, `cp_{sha256}_000001`, ...
- pending write value: `{write document id}_{sha256}_000000`, ...

`{sha256}` is the SHA-256 of the whole serialized value, in hex. The owning
document stores it as `chunk_sha256` next to `chunk_count`, and a read fetches
exactly the chunks that those two fields name. A missing chunk raises
`RuntimeError` on read instead of returning partial state.

The hash is in the name so that concurrent writers cannot damage a value. Two
writers that store different values for the same checkpoint or pending write
never write the same chunk document, and two that store the same value write
the same bytes. Whichever owning document is committed names the chunks of
one value, and all of them. The chunks of a value that lost, or that was
replaced later, are named by nothing any more; they stay until their
checkpoint is deleted.

Writes are sent in batches of at most 500 documents and about 8 MB by the same
count, in order, and the checkpoint document is always the last one. A
checkpoint that needs several batches is not visible until the last batch
commits. If a `put` fails part way, the chunks already written stay behind
without a checkpoint document; `delete_thread` removes them.

Checkpoint metadata is not chunked. A checkpoint whose metadata and IDs alone
take more than 900,000 bytes is rejected with `ValueError`.

## Document IDs

Thread IDs, namespaces, checkpoint IDs and task IDs can be any string, so they
are encoded before being used as document IDs:

```python
encoded = "id_" + urllib.parse.quote(raw, safe="")
if len(encoded.encode("utf-8")) > 1000:
    encoded = "sha256_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
```

| Raw value | Document ID |
|---|---|
| `""` (root `checkpoint_ns`) | `id_` |
| `"thread-1"` | `id_thread-1` |
| `"child:1"` | `id_child%3A1` |
| `"a/b"` | `id_a%2Fb` |
| a 1,200 character string | `sha256_` followed by 64 hex characters |

The raw values are also stored as fields on the checkpoint document, so
nothing is ever decoded from a document ID. `thread_id` is converted with
`str()` first.

## Checkpoint IDs must sort by time

The saver takes the checkpoint with the greatest `checkpoint_id` in a
namespace as the latest one, and compares IDs as strings. `get_tuple` without
an ID, the order of `list` and its `before` cursor, `prune` (which deletes
what sorts before the latest checkpoint) and `delete_for_runs` (which looks at
what sorts after a deleted one) all rely on it.

LangGraph gives checkpoints UUIDv6 IDs, which sort by creation time. A
checkpoint stored with another kind of ID has to sort the same way, or these
methods pick the wrong checkpoints.

## Firestore calls per method

| Method | Calls |
|---|---|
| `put` | One commit: the chunk documents, if any, then the checkpoint document. More commits only when the payload is over about 8 MB. |
| `put_writes` | One commit. Regular writes use `create`, so a write that already exists is kept. If the commit is rejected because a write exists, one batch get finds which ones, and one more commit creates the rest; this repeats if another writer stores one of them in between. A regular write over about 900 KB costs that batch get up front, before its chunks are sent. Writes to the special channels are replaced; they are sent last, so a commit that is sent again never replaces one twice. |
| `get_tuple` with a checkpoint ID | One document get and one query on `langgraph_writes`. One batch get more for each of the checkpoint and its writes when they are chunked. |
| `get_tuple` without an ID | Same, with a query (`checkpoint_id` descending, limit 1) instead of the get. |
| `list` | Queries ordered by `checkpoint_id` descending, 20 checkpoints per page, plus one `langgraph_writes` query per checkpoint returned. `before` and `limit` are applied by the query. |
| `list` with `filter` | Metadata is opaque, so the filter runs on the client: a metadata-only scan of the namespace, 100 checkpoints per page, then batch gets of the matches, at most 20 at a time. |
| `delete_thread` | Lists the namespaces, then per namespace a key-only query for its checkpoints and, per checkpoint, key-only queries for its chunks and writes. Deletes are batched. |
| `copy_thread` | Lists the namespaces, pages through each one's checkpoints, and reads each checkpoint's writes, then its chunks. Writes are batched, each checkpoint document after its parts. A write stored in the source while it is copied may be left out. |
| `prune` with `"keep_latest"` | Lists the namespaces and reads the latest checkpoint of each. Then, per namespace it keeps, one query for the IDs of the older checkpoints and, per checkpoint deleted, key-only queries for its chunks and writes. Deletes are batched. |
| `prune` with `"delete"` | Same as `delete_thread`, once per thread. |
| `delete_for_runs` | One collection group query on `run_id` per 30 run IDs. Then, per namespace that has a match, one query for the parent and metadata of the checkpoints stored after the oldest match, and per checkpoint deleted, key-only queries for its chunks and writes. Deletes are batched. |

`list` without a thread ID walks every thread in the collection, one thread at
a time as the results are consumed. With only a synchronous client, `alist`
also fetches one checkpoint at a time, in a worker thread.

## Pruning and deleting runs

`prune(thread_ids, strategy="keep_latest")` keeps the latest checkpoint of
each namespace, with its pending writes, and deletes the checkpoints stored
before it. It follows the official Postgres checkpointer:

- The kept checkpoint is left with no parent.
- Each call of a subgraph has its own namespace (`node:task_id`). That
  namespace is deleted once the root graph has a later checkpoint than the
  one the call started from. A call that started from the latest root
  checkpoint may still be running, for example waiting on an interrupt, so it
  keeps its latest checkpoint. A subgraph compiled with `checkpointer=True`
  has no task ID in its namespace and also keeps its latest checkpoint.
- Only checkpoints older than the one read as latest are deleted, so a run
  that appends to the thread during the prune loses nothing.
- A thread that uses a `DeltaChannel` is refused with `NotImplementedError`,
  and nothing is pruned for any of the threads in the call. LangGraph rebuilds
  a `DeltaChannel` value from older checkpoints, so they cannot be dropped.

`prune(thread_ids, strategy="delete")` deletes the threads.

`delete_for_runs(run_ids)` deletes the checkpoints whose metadata has one of
the run IDs, in any thread and namespace of the saver's collection, with their
pending writes. A checkpoint that stays and whose parent is deleted is left
with no parent. The call is refused with `NotImplementedError`, and deletes
nothing, when a later checkpoint that stays rebuilds a `DeltaChannel` value
from older checkpoints. Deleting the latest runs of a thread is never refused.

Neither method is a transaction, but a checkpoint is deleted in one commit:
its chunks, its pending writes and its document together. A call that stops
part way leaves whole checkpoints behind, and can be run again to finish the
job. `delete_for_runs` deletes the newest checkpoint of a run first, so that
none is left with a deleted parent.

Only a checkpoint with 500 parts or more takes several commits. It is deleted
parts first, because the document is how a later call finds the checkpoint.
Until the job is finished it is still listed with some of its parts missing:
reading it raises `RuntimeError` when chunks are gone, and returns fewer
pending writes when only writes are gone.

Run one of `prune`, `delete_for_runs` and `delete_thread` on a thread at a
time. The first two clear `parent_checkpoint_id` with an update, and Firestore
rejects an update of a document that another call has deleted in the
meantime. The call then stops with `NotFound` and can be run again. The update
is deliberate: a merge would bring the deleted checkpoint back as a document
with that one field.

`prune` can run while a graph writes to the thread. `delete_for_runs` should
not: it reads which checkpoints come after the ones it deletes, and does not
see one that is stored after that. Such a checkpoint can be left with a
deleted parent, or without the checkpoints it rebuilds a `DeltaChannel` from.
`delete_thread` should also not run while a graph writes to the thread: if a
checkpoint spans several commits (over about 8 MB), `delete_thread` can remove
earlier chunks before the final batch writes the checkpoint document.

## Indexes

Every query except the one in `delete_for_runs` is on the `checkpoint_id`
field of one `langgraph_checkpoints` subcollection.

- Standard edition: the automatic single-field index covers it. No composite
  index is needed.
- Enterprise edition: no index is created automatically. Without an index on
  `checkpoint_id` for `langgraph_checkpoints`, finding the newest checkpoint
  scans that namespace's checkpoints.

`delete_for_runs` finds checkpoints by `run_id` across all threads with a
collection group query on `langgraph_checkpoints`.

- Standard edition: this query needs a single-field index on `run_id` with
  collection group scope, which is not created automatically. Without it the
  query fails with `FailedPrecondition`. It can be added in the console as a
  single-field index exemption, or with the Firebase CLI:

  ```json
  {
    "indexes": [],
    "fieldOverrides": [
      {
        "collectionGroup": "langgraph_checkpoints",
        "fieldPath": "run_id",
        "indexes": [
          {"order": "ASCENDING", "queryScope": "COLLECTION"},
          {"order": "ASCENDING", "queryScope": "COLLECTION_GROUP"}
        ]
      }
    ]
  }
  ```

- Enterprise edition: without an index the query scans every checkpoint in
  the database.

A collection group query reads every collection named
`langgraph_checkpoints` in the database. Checkpoints that another saver keeps
under a different `collection` are skipped on the client.

The payload fields (`checkpoint_data`, `metadata_data`, `value_data`, `data`)
are never queried. A Standard edition database still indexes each of them
twice by default, ascending and descending, on up to the first 1,500 bytes of
the value. Exempt them to save that index storage and write work:

```bash
gcloud firestore indexes fields update checkpoint_data \
    --collection-group=langgraph_checkpoints --disable-indexes
gcloud firestore indexes fields update metadata_data \
    --collection-group=langgraph_checkpoints --disable-indexes
gcloud firestore indexes fields update value_data \
    --collection-group=langgraph_writes --disable-indexes
gcloud firestore indexes fields update data \
    --collection-group=langgraph_chunks --disable-indexes
```

Add `--database=NAME` for a database other than the default one. With the
Firebase CLI, the same exemptions go next to the `run_id` entry above:

```json
{
  "indexes": [],
  "fieldOverrides": [
    {
      "collectionGroup": "langgraph_checkpoints",
      "fieldPath": "run_id",
      "indexes": [
        {"order": "ASCENDING", "queryScope": "COLLECTION"},
        {"order": "ASCENDING", "queryScope": "COLLECTION_GROUP"}
      ]
    },
    {
      "collectionGroup": "langgraph_checkpoints",
      "fieldPath": "checkpoint_data",
      "indexes": []
    },
    {
      "collectionGroup": "langgraph_checkpoints",
      "fieldPath": "metadata_data",
      "indexes": []
    },
    {
      "collectionGroup": "langgraph_writes",
      "fieldPath": "value_data",
      "indexes": []
    },
    {"collectionGroup": "langgraph_chunks", "fieldPath": "data", "indexes": []}
  ]
}
```

An Enterprise edition database indexes nothing by default, so it has nothing
to exempt.

## Clients

- `client=` only: synchronous methods use it, and asynchronous methods run on
  it in a worker thread.
- `async_client=` only: asynchronous methods use it, and synchronous methods
  raise `RuntimeError`.
- Both: each kind of method uses its own client.
- Neither: default clients are created on first use.

`close()` closes the synchronous client and `aclose()` both clients, but only
the ones the saver created itself; leaving a `with` or `async with` block on
the saver does the same. A client passed to the constructor is never closed.
A saver that has been closed creates a new client when it is used again.

An asynchronous client is tied to the event loop it makes its first call on.
A saver that creates its own client can serve several `asyncio.run()` calls
if each of them uses it inside `async with saver:`, which closes the client
when the run ends. A saver that was given an `async_client` cannot: create one
saver, with a new client, per run.

A `collection` may be a path such as `tenants/acme/checkpoints`. Slashes at
either end are ignored.

## What is not implemented

- There is no expiry. Checkpoints stay until `delete_thread`, `prune` or
  `delete_for_runs` is called.
- `prune` with `"keep_latest"` does not support threads that use a
  `DeltaChannel`.
- `prune` with `"keep_latest"` and `delete_for_runs` do not remove chunks left
  behind by a `put` that failed part way. `delete_thread` does.
- Chunks that no document names any more are not cleaned up on their own.
  They come from a pending write that lost to another writer, a value that
  was replaced, or a write that failed part way, and they go away when their
  checkpoint is deleted.

## Costs to know about

- State is stored in full at every checkpoint. A channel that keeps growing,
  such as a message list, is rewritten each step.
- `get_state_history` without `limit` reads every checkpoint of the thread,
  and one pending-writes query for each.
- A metadata `filter` scans the whole namespace.
- Loading a `DeltaChannel` walks back through ancestor checkpoints until the
  last snapshot, two calls per ancestor.
