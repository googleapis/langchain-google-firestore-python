# TLA+ Specifications for LangGraph Persistence

This directory contains bounded TLA+ models and trace-validation checks for the
multi-RPC concurrency, crash-recovery, and TTL behavior of
`FirestoreCheckpointSaver` and `FirestoreStore`. It is excluded from the
published Python wheel (`src/` package layout).

## Specifications

### `checkpoint/CheckpointReadWrite.tla`

Models a single checkpoint slot across `src` and `dst` threads for `put`,
`put_writes` (regular-before-special ordering and `writer.committed` retry
guard), `get_tuple`, filtered `list` re-filtering, `copy_thread`
(writes-before-chunks reads), and `_delete_checkpoint`.

| Config | Mode | What it checks |
|---|---|---|
| `RW_Core.cfg` | Pass | Chunk completeness, write-once immutability, no read errors, no stale filtered `list` matches, no unexpected `put_writes` errors, no stale special-write overwrites (with crashes). |
| `RW_Copy.cfg` | Pass | `copy_thread` preserves chunk completeness on `dst` while `put` and `put_writes` run concurrently (with crashes). |
| `RW_DeleteAtomic.cfg` | Pass | Single-batch `_delete_checkpoint` preserves chunk completeness when not racing an active `put`/`put_writes` on the same checkpoint. |
| `RW_WitnessSplitDelete.cfg` | Witness | Confirms a multi-batch delete (`>= 500` parts) exposes `SourceCpChunksComplete` transiently while deleting parts before the checkpoint doc. |
| `RW_WitnessConcurrentDeletePut.cfg` | Witness | Confirms deleting a checkpoint while a multi-batch `put` (`> 8 MB`) is mid-flight can drop earlier chunks before the checkpoint doc commits. |

### `checkpoint/LifecycleOps.tla`

Models `prune(strategy="keep_latest")`, `delete_for_runs` (newest-first deletion
and `DeltaChannel` refusal), and `delete_thread` (two-pass namespace cleanup),
including `root`, persistent subgraph (`sub_persist`), and subgraph-call
(`sub_call`, `node:task_id`) namespaces.

| Config | Mode | What it checks |
|---|---|---|
| `LC_SequentialRoot.cfg` | Pass | Sequential `prune` and `delete_for_runs` on `root` with `DeltaChannel` (`StrictDelta`) and phantoms: no dangling parents on clean runs or after a `delete_for_runs` crash, no dangling head during `prune`, no broken delta lineage, no `NotFound`, no surviving target runs. |
| `LC_SequentialSubgraph.cfg` | Pass | Sequential `prune` and `delete_for_runs` with `sub_call`: finished subgraph calls (`rootParent < root_head`) are removed by `prune`. |
| `LC_PruneConcurrentPut.cfg` | Pass | `prune` racing appending `put`s never deletes a checkpoint at or after its read head, never raises `NotFound`, and removes every finished `sub_call` observed when `prune` listed namespaces (calls created after listing are removed by the next `prune`). |
| `LC_DeleteThread.cfg` | Pass | Sequential `delete_thread` (with phantom chunk leftovers) leaves the thread empty on completion. |
| `LC_WitnessDfrConcurrentPut.cfg` | Witness | Confirms documented exclusion: `delete_for_runs` racing a concurrent `put` can leave a dangling parent (`NoDanglingParentClean`). |
| `LC_WitnessSplitDelete.cfg` | Witness | Confirms documented exclusion: crashing mid-delete on a `>= 500`-part checkpoint can cause a later `prune` to hit an incomplete head (`PruneNeverHitsIncompleteHead`). |
| `LC_WitnessPruneCrashOrder.cfg` | Witness | Confirms `prune` deletes older checkpoints oldest-first, so crashing between batches can leave an older checkpoint pointing to a deleted ancestor until `prune` is retried (the kept head's parent is already cleared). |

### `store/FirestoreStoreVectors.tla`

Models single-key indexed/unindexed `put` and `delete` (querying leftover
vectors before `writer.add_group`) and widening `_nearest` semantic search
(refetching stale snapshots via `_items_to_read`).

| Config | Mode | What it checks |
|---|---|---|
| `Vec_SingleCommit.cfg` | Pass | Quiescent and crash-safe vector completeness when an item's group fits in one batch, even with preceding writes buffered in `_BatchWriter`. |
| `Vec_Search.cfg` | Pass | `_nearest` never pairs a vector hit with a different item version and never misses an item that stays indexed throughout the search. |
| `Vec_WitnessSplitBatch.cfg` | Witness | Confirms a group exceeding one batch (`> 500` ops) loses crash-safe completeness on mid-group failure. |
| `Vec_WitnessOrphanVectors.cfg` | Witness | Confirms two concurrent writers to the same key can leave stale orphan vector documents behind (`InvQuiescentNoOrphanVectors`). |

### `store/FirestoreStoreTTL.tla`

Models TTL expiry, `refresh_on_read` (`last_update_time` precondition on the
item update and `_unchanged_refreshes` retry), cursor-paged `sweep_ttl`,
optional Firestore background TTL deletion, and unindexed stores.

| Config | Mode | What it checks |
|---|---|---|
| `TTL_Core.cfg` | Pass | No unhandled reader/sweeper precondition errors, no TTL written onto permanent items, no expiry regression, and `sweep_ttl` never deletes live items (with background TTL enabled). |
| `TTL_Aligned.cfg` | Pass | With background TTL disabled, quiescent item and vector expiries stay aligned and live vectors stay intact. |
| `TTL_ConcurrentReaders.cfg` | Pass | Concurrent `refresh_on_read` readers do not error, regress expiry, or leave expiries misaligned. |
| `TTL_SweepPaging.cfg` | Pass | Cursor-paged `sweep_ttl` (`SWEEP_PAGE_SIZE = 1`) continues past a page whose entries all changed and deletes every untouched expired item. |
| `TTL_Unindexed.cfg` | Pass | An unindexed store never touches vector documents during refresh or sweep. |

## Trace validation

`specs/validate_traces.py` runs `FirestoreCheckpointSaver` and `FirestoreStore`
against `tests/fake_firestore.py` (no production code changes), records the
Firestore RPC sequence and post-commit state into a temporary `TraceData.tla`
module, and replays each trace with single-worker TLC against the corresponding
`Trace*.tla` wrapper (checking both base-spec invariants and
`PROPERTIES TraceMatched`):

- `rw_core_copy_list`: multi-batch chunked `put`, reordered `put_writes` and
  `AlreadyExists` retry, `get_tuple`, filtered `list` re-filter on concurrent
  overwrite, and `copy_thread` writes-before-chunks ordering.
- `rw_chunked_write_delete`: chunked regular `put_writes` precheck and atomic
  `delete_thread`.
- `lc_dfr_prune_dt`: newest-first `delete_for_runs` (with batch size 1),
  `prune` removing a finished subgraph call, and `delete_thread`.
- `vec_put_search_delete`: indexed `put`, leftover-vector deletion, concurrent
  update during widening `_nearest` search, and `delete`.
- `ttl_refresh_conflict`: `refresh_on_read` conflicting with a concurrent
  permanent overwrite and with background vector expiry.
- `ttl_sweep_paging`: `sweep_ttl` advancing past a single-item page whose entry
  was refreshed concurrently.
- Four negative tampered-trace checks (`neg_rw_copy_order`, `neg_lc_dfr_order`,
  `neg_vec_corrupt_ver`, `neg_ttl_drop_page2`) confirming TLC rejects regressions
  in RPC ordering, post-state versions, and pagination.

## Running locally

Requires Java 11+ (CI uses Java 21) and standalone `tla2tools.jar`
(`v1.8.0`, SHA-256 `b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7`;
no `CommunityModules` required).

```bash
python specs/run_tlc.py --jar /path/to/tla2tools.jar
python specs/validate_traces.py --jar /path/to/tla2tools.jar
```
