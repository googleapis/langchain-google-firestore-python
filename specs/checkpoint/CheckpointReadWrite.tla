(*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *)
------------------------ MODULE CheckpointReadWrite ------------------------
(*
 * Model of FirestoreCheckpointSaver read, write, copy, and delete paths:
 *   - src/langchain_google_firestore/langgraph_checkpoint.py
 *   - src/langchain_google_firestore/langgraph_checkpoint_utils.py
 *
 * Models one checkpoint slot across a source and destination thread.
 * Every transition corresponds to a single Firestore RPC or atomic
 * WriteBatch.commit() boundary.
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    MaxCrashes,          \* Bound on mid-operation crashes / unrecovered errors
    EnablePut,           \* Allow concurrent put()
    EnablePutWrites,     \* Allow concurrent put_writes()
    EnableReader,        \* Allow concurrent get_tuple()
    EnableListFilter,    \* Allow concurrent list(filter=...)
    EnableCopyThread,    \* Allow concurrent copy_thread("src", "dst")
    EnableDelete,        \* Allow _delete_checkpoint() on "src"
    AllowConcurrentDelete,\* TRUE to interleave _delete_checkpoint() with active put/put_writes
    DeleteFitsOneBatch,  \* TRUE when checkpoint parts + doc < WRITE_BATCH_SIZE (500)
    Values,              \* Abstract payload/metadata/hash tags (e.g. {"v1", "v2"})
    NONE

ASSUME MaxCrashes \in Nat

THREADS == {"src", "dst"}
REG_KEYS == {"w1", "w2"}
SPEC_KEYS == {"ws"}
WRITE_KEYS == REG_KEYS \cup SPEC_KEYS

PWActors == {"pw1", "pw2"}
PutActors == {"p1", "p2"}

ActorVal(a) == IF a \in {"pw1", "p1"} THEN "v1" ELSE "v2"

(* Representative entry sequences passed to put_writes. *)
EntryShapes(v) ==
    {
        \* Single chunked regular write.
        << [key |-> "w1", writeOnce |-> TRUE, chunked |-> TRUE, val |-> v] >>,
        \* Two inline regular writes.
        << [key |-> "w1", writeOnce |-> TRUE, chunked |-> FALSE, val |-> v],
           [key |-> "w2", writeOnce |-> TRUE, chunked |-> FALSE, val |-> v] >>,
        \* Special write listed before regular write (reordered by _pending_write_ops).
        << [key |-> "ws", writeOnce |-> FALSE, chunked |-> FALSE, val |-> v],
           [key |-> "w1", writeOnce |-> TRUE, chunked |-> FALSE, val |-> v] >>,
        \* Regular write followed by a chunked special write.
        << [key |-> "w1", writeOnce |-> TRUE, chunked |-> FALSE, val |-> v],
           [key |-> "ws", writeOnce |-> FALSE, chunked |-> TRUE, val |-> v] >>
    }

EntryOps(e) ==
    LET wKind == IF e.writeOnce THEN "create_write" ELSE "set_write"
        wOp == [kind |-> wKind, key |-> e.key, val |-> e.val,
                chunked |-> e.chunked, writeOnce |-> e.writeOnce]
    IN IF e.chunked
       THEN << [kind |-> "set_chunk", owner |-> e.key, sha |-> e.val, idx |-> 0],
               [kind |-> "set_chunk", owner |-> e.key, sha |-> e.val, idx |-> 1],
               wOp >>
       ELSE << wOp >>

(*
 * _pending_write_ops(entries, stored): returns regular writes before special
 * writes, skipping regular writes already in stored.
 *)
RECURSIVE PendingWriteOpsSplit(_, _)
PendingWriteOpsSplit(entries, stored) ==
    IF entries = << >>
    THEN [regular |-> << >>, special |-> << >>]
    ELSE LET e == Head(entries)
             rest == PendingWriteOpsSplit(Tail(entries), stored)
         IN IF e.writeOnce /\ e.key \in stored
            THEN rest
            ELSE IF e.writeOnce
                 THEN [rest EXCEPT !.regular = EntryOps(e) \o @]
                 ELSE [rest EXCEPT !.special = EntryOps(e) \o @]

OnceKeys(entries) ==
    { entries[i].key : i \in { j \in 1..Len(entries) : entries[j].writeOnce } }

HasChunkedOnce(entries) ==
    \E i \in 1..Len(entries) : entries[i].writeOnce /\ entries[i].chunked

(* _checkpoint_ops: content-addressed chunks first, checkpoint doc last. *)
CheckpointOps(v, chunked) ==
    LET cpOp == [kind |-> "set_cp", val |-> v, meta |-> v, chunked |-> chunked]
    IN IF chunked
       THEN << [kind |-> "set_chunk", owner |-> "cp", sha |-> v, idx |-> 0],
               [kind |-> "set_chunk", owner |-> "cp", sha |-> v, idx |-> 1],
               cpOp >>
       ELSE << cpOp >>

ApplyOne(st, op) ==
    CASE op.kind = "set_chunk" ->
            [st EXCEPT !.chunks = @ \cup {[owner |-> op.owner, sha |-> op.sha, idx |-> op.idx]}]
      [] op.kind = "set_write" ->
            [st EXCEPT !.writes = [@ EXCEPT ![op.key] =
                [val |-> op.val, chunked |-> op.chunked, sha |-> op.val, writeOnce |-> op.writeOnce]]]
      [] op.kind = "create_write" ->
            [st EXCEPT !.writes = [@ EXCEPT ![op.key] =
                [val |-> op.val, chunked |-> op.chunked, sha |-> op.val, writeOnce |-> TRUE]]]
      [] op.kind = "set_cp" ->
            [st EXCEPT !.cpDoc =
                [val |-> op.val, meta |-> op.meta, chunked |-> op.chunked, sha |-> op.val]]
      [] op.kind = "del_chunk" ->
            [st EXCEPT !.chunks = @ \ {[owner |-> op.owner, sha |-> op.sha, idx |-> op.idx]}]
      [] op.kind = "del_write" ->
            [st EXCEPT !.writes = [@ EXCEPT ![op.key] = NONE]]
      [] op.kind = "del_cp" ->
            [st EXCEPT !.cpDoc = NONE]

RECURSIVE ApplySeq(_, _)
ApplySeq(st, ops) ==
    IF ops = << >> THEN st
    ELSE ApplySeq(ApplyOne(st, Head(ops)), Tail(ops))

BatchRejected(st, ops) ==
    \E i \in 1..Len(ops) :
        ops[i].kind = "create_write" /\ st.writes[ops[i].key] # NONE

BatchWritesSpecial(ops) ==
    \E i \in 1..Len(ops) : ops[i].kind = "set_write" /\ ops[i].key = "ws"

RECURSIVE SetToSeq(_)
SetToSeq(S) ==
    IF S = {} THEN << >>
    ELSE LET x == CHOOSE y \in S : TRUE
         IN << x >> \o SetToSeq(S \ {x})

ChunkSetFor(owner, sha) ==
    { [owner |-> owner, sha |-> sha, idx |-> 0],
      [owner |-> owner, sha |-> sha, idx |-> 1] }

EmptyWrites == [k \in WRITE_KEYS |-> NONE]

EmptyThread == [cpDoc |-> NONE, writes |-> EmptyWrites, chunks |-> {}]

VARIABLES
    db,                     \* [THREADS -> [cpDoc, writes, chunks]]
    crashes,                \* 0..MaxCrashes
    pwState,                \* [PWActors -> record]
    putState,               \* [PutActors -> record]
    rState,                 \* get_tuple reader state
    lState,                 \* list(filter=...) reader state
    cState,                 \* copy_thread("src", "dst") state
    dState,                 \* _delete_checkpoint("src") state
    \* Ghost variables for invariant checking
    firstVisibleReg,        \* [REG_KEYS -> Values \cup {NONE}]
    wsEpoch,                \* Nat, incremented on every committed set_write to "ws"
    wsLastActor,            \* PWActors \cup {NONE}
    staleSpecialOverwrite,  \* TRUE if put_writes retry replaces a newer actor's ws
    readError,              \* NONE | "missing_cp_chunk" | "missing_write_chunk"
    listYielded,            \* NONE | [wanted, val, meta] from list(filter=...)
    putWritesUnexpectedErr, \* TRUE if put_writes re-raises _CREATE_REJECTED
    copyDone                \* TRUE once copy_thread("src", "dst") completes flush()

vars == << db, crashes, pwState, putState, rState, lState, cState, dState,
           firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
           readError, listYielded, putWritesUnexpectedErr, copyDone >>

Init ==
    /\ db = [t \in THREADS |-> EmptyThread]
    /\ crashes = 0
    /\ pwState = [a \in PWActors |->
                    [pc |-> "idle", entries |-> << >>, stored |-> {},
                     ops |-> << >>, regLen |-> 0, pos |-> 1, wsCommittedEpoch |-> 0]]
    /\ putState = [a \in PutActors |->
                    [pc |-> "idle", ops |-> << >>, pos |-> 1]]
    /\ rState = [pc |-> "idle", snap |-> NONE, writesSnap |-> EmptyWrites]
    /\ lState = [pc |-> "idle", wantedMeta |-> NONE]
    /\ cState = [pc |-> "idle", cpSnap |-> NONE, writesSnap |-> EmptyWrites,
                 ops |-> << >>, pos |-> 1]
    /\ dState = [pc |-> "idle", ops |-> << >>, pos |-> 1]
    /\ firstVisibleReg = [k \in REG_KEYS |-> NONE]
    /\ wsEpoch = 0
    /\ wsLastActor = NONE
    /\ staleSpecialOverwrite = FALSE
    /\ readError = NONE
    /\ listYielded = NONE
    /\ putWritesUnexpectedErr = FALSE
    /\ copyDone = FALSE

UpdateFirstVisible(newSrcWrites) ==
    [k \in REG_KEYS |->
        IF firstVisibleReg[k] = NONE /\ newSrcWrites[k] # NONE
        THEN newSrcWrites[k].val
        ELSE firstVisibleReg[k]]

WritersIdle ==
    /\ (\A a \in PutActors : putState[a].pc \in {"idle", "done", "crashed"})
    /\ (\A a \in PWActors : pwState[a].pc \in {"idle", "done", "crashed", "error"})

(* ------------------------------------------------------------------ *)
(* put                                                                *)
(* ------------------------------------------------------------------ *)
PutStart(a) ==
    /\ EnablePut
    /\ putState[a].pc = "idle"
    /\ (AllowConcurrentDelete \/ dState.pc \in {"idle", "done"})
    /\ \E chunked \in {FALSE, TRUE} :
        putState' = [putState EXCEPT ![a] =
            [pc |-> "flush", ops |-> CheckpointOps(ActorVal(a), chunked), pos |-> 1]]
    /\ UNCHANGED << db, crashes, pwState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

PutFlushBatch(a) ==
    /\ putState[a].pc = "flush"
    /\ LET ops == putState[a].ops
           pos == putState[a].pos
       IN /\ pos <= Len(ops)
          /\ \E end \in pos..Len(ops) :
              LET slice == SubSeq(ops, pos, end)
                  newSrc == ApplySeq(db["src"], slice)
              IN /\ db' = [db EXCEPT !["src"] = newSrc]
                 /\ putState' = [putState EXCEPT ![a] =
                        [pc |-> IF end = Len(ops) THEN "done" ELSE "flush",
                         ops |-> ops, pos |-> end + 1]]
    /\ UNCHANGED << crashes, pwState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

PutCrash(a) ==
    /\ crashes < MaxCrashes
    /\ putState[a].pc = "flush"
    /\ putState[a].pos > 1
    /\ crashes' = crashes + 1
    /\ putState' = [putState EXCEPT ![a] = [pc |-> "crashed", ops |-> << >>, pos |-> 1]]
    /\ UNCHANGED << db, pwState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

(* ------------------------------------------------------------------ *)
(* put_writes                                                         *)
(* ------------------------------------------------------------------ *)
PWStart(a) ==
    /\ EnablePutWrites
    /\ pwState[a].pc = "idle"
    /\ (AllowConcurrentDelete \/ dState.pc \in {"idle", "done"})
    /\ \E entries \in EntryShapes(ActorVal(a)) :
        IF HasChunkedOnce(entries)
        THEN pwState' = [pwState EXCEPT ![a] =
                [pc |-> "precheck", entries |-> entries, stored |-> {},
                 ops |-> << >>, regLen |-> 0, pos |-> 1, wsCommittedEpoch |-> 0]]
        ELSE LET split == PendingWriteOpsSplit(entries, {})
                 allOps == split.regular \o split.special
             IN pwState' = [pwState EXCEPT ![a] =
                    [pc |-> "flush", entries |-> entries, stored |-> {},
                     ops |-> allOps, regLen |-> Len(split.regular),
                     pos |-> 1, wsCommittedEpoch |-> 0]]
    /\ UNCHANGED << db, crashes, putState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

PWPrecheck(a) ==
    /\ pwState[a].pc = "precheck"
    /\ LET entries == pwState[a].entries
           found == { k \in OnceKeys(entries) : db["src"].writes[k] # NONE }
           split == PendingWriteOpsSplit(entries, found)
           allOps == split.regular \o split.special
       IN pwState' = [pwState EXCEPT ![a] =
            [@ EXCEPT !.pc = IF allOps = << >> THEN "done" ELSE "flush",
                      !.stored = found, !.ops = allOps,
                      !.regLen = Len(split.regular), !.pos = 1]]
    /\ UNCHANGED << db, crashes, putState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

PWFlushBatch(a) ==
    /\ pwState[a].pc = "flush"
    /\ LET st == pwState[a]
           ops == st.ops
           pos == st.pos
           committed == pos - 1
       IN /\ pos <= Len(ops)
          /\ \E end \in pos..Len(ops) :
                LET slice == SubSeq(ops, pos, end)
                IN IF BatchRejected(db["src"], slice)
                   THEN IF committed >= st.regLen
                        \* Once every regular write is committed, re-raise immediately.
                        THEN /\ pwState' = [pwState EXCEPT ![a].pc = "error"]
                             /\ putWritesUnexpectedErr' = TRUE
                             /\ UNCHANGED << db, firstVisibleReg, wsEpoch, wsLastActor,
                                             staleSpecialOverwrite >>
                        ELSE /\ pwState' = [pwState EXCEPT ![a].pc = "recheck"]
                             /\ UNCHANGED << db, firstVisibleReg, wsEpoch, wsLastActor,
                                             staleSpecialOverwrite, putWritesUnexpectedErr >>
                   ELSE LET newSrc == ApplySeq(db["src"], slice)
                            wroteSpec == BatchWritesSpecial(slice)
                            newEpoch == IF wroteSpec THEN wsEpoch + 1 ELSE wsEpoch
                            clobbered == wroteSpec /\ st.wsCommittedEpoch > 0
                                         /\ wsEpoch > st.wsCommittedEpoch /\ wsLastActor # a
                        IN /\ db' = [db EXCEPT !["src"] = newSrc]
                           /\ firstVisibleReg' = UpdateFirstVisible(newSrc.writes)
                           /\ wsEpoch' = newEpoch
                           /\ wsLastActor' = IF wroteSpec THEN a ELSE wsLastActor
                           /\ staleSpecialOverwrite' = (staleSpecialOverwrite \/ clobbered)
                           /\ UNCHANGED putWritesUnexpectedErr
                           /\ pwState' = [pwState EXCEPT ![a] =
                                [@ EXCEPT !.pc = IF end = Len(ops) THEN "done" ELSE "flush",
                                          !.pos = end + 1,
                                          !.wsCommittedEpoch =
                                              IF wroteSpec /\ st.wsCommittedEpoch = 0
                                              THEN newEpoch ELSE st.wsCommittedEpoch]]
    /\ UNCHANGED << crashes, putState, rState, lState, cState, dState,
                    readError, listYielded, copyDone >>

PWRecheck(a) ==
    /\ pwState[a].pc = "recheck"
    /\ LET st == pwState[a]
           found == { k \in OnceKeys(st.entries) : db["src"].writes[k] # NONE }
       IN IF found \subseteq st.stored
          THEN /\ putWritesUnexpectedErr' = TRUE
               /\ pwState' = [pwState EXCEPT ![a].pc = "error"]
          ELSE LET newStored == st.stored \cup found
                   split == PendingWriteOpsSplit(st.entries, newStored)
                   newOps == split.regular \o split.special
               IN /\ putWritesUnexpectedErr' = putWritesUnexpectedErr
                  /\ pwState' = [pwState EXCEPT ![a] =
                        [@ EXCEPT !.pc = IF newOps = << >> THEN "done" ELSE "flush",
                                  !.stored = newStored, !.ops = newOps,
                                  !.regLen = Len(split.regular), !.pos = 1]]
    /\ UNCHANGED << db, crashes, putState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, copyDone >>

PWCrash(a) ==
    /\ crashes < MaxCrashes
    /\ pwState[a].pc = "flush"
    /\ pwState[a].pos > 1
    /\ crashes' = crashes + 1
    /\ pwState' = [pwState EXCEPT ![a] =
            [@ EXCEPT !.pc = "crashed", !.ops = << >>, !.regLen = 0, !.pos = 1]]
    /\ UNCHANGED << db, putState, rState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

(* ------------------------------------------------------------------ *)
(* get_tuple                                                          *)
(* ------------------------------------------------------------------ *)
ReaderReadCp ==
    /\ EnableReader
    /\ rState.pc = "idle"
    /\ db["src"].cpDoc # NONE
    /\ LET snap == db["src"].cpDoc
       IN rState' = [rState EXCEPT !.pc = IF snap.chunked THEN "fetch_cp_chunks" ELSE "stream_writes",
                                   !.snap = snap]
    /\ UNCHANGED << db, crashes, pwState, putState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

ReaderFetchCpChunks ==
    /\ rState.pc = "fetch_cp_chunks"
    /\ IF ChunkSetFor("cp", rState.snap.sha) \subseteq db["src"].chunks
       THEN /\ rState' = [rState EXCEPT !.pc = "stream_writes"]
            /\ readError' = readError
       ELSE /\ rState' = [rState EXCEPT !.pc = "done"]
            /\ readError' = "missing_cp_chunk"
    /\ UNCHANGED << db, crashes, pwState, putState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    listYielded, putWritesUnexpectedErr, copyDone >>

ReaderStreamWrites ==
    /\ rState.pc = "stream_writes"
    /\ LET ws == db["src"].writes
           needChunks == \E k \in WRITE_KEYS : ws[k] # NONE /\ ws[k].chunked
       IN rState' = [rState EXCEPT !.pc = IF needChunks THEN "fetch_write_chunks" ELSE "done",
                                   !.writesSnap = ws]
    /\ UNCHANGED << db, crashes, pwState, putState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

ReaderFetchWriteChunks ==
    /\ rState.pc = "fetch_write_chunks"
    /\ LET ws == rState.writesSnap
           req == UNION { IF ws[k] # NONE /\ ws[k].chunked
                          THEN ChunkSetFor(k, ws[k].sha)
                          ELSE {} : k \in WRITE_KEYS }
       IN IF req \subseteq db["src"].chunks
          THEN readError' = readError
          ELSE readError' = "missing_write_chunk"
    /\ rState' = [rState EXCEPT !.pc = "done"]
    /\ UNCHANGED << db, crashes, pwState, putState, lState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    listYielded, putWritesUnexpectedErr, copyDone >>

(* ------------------------------------------------------------------ *)
(* list(filter=...) two-phase scan with re-filtering on full snapshot *)
(* ------------------------------------------------------------------ *)
ListScanMeta ==
    /\ EnableListFilter
    /\ lState.pc = "idle"
    /\ db["src"].cpDoc # NONE
    /\ lState' = [pc |-> "batch_get", wantedMeta |-> db["src"].cpDoc.meta]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

ListBatchGet ==
    /\ lState.pc = "batch_get"
    /\ LET snap == db["src"].cpDoc
       IN IF snap # NONE /\ snap.meta = lState.wantedMeta
          THEN listYielded' = [wanted |-> lState.wantedMeta, val |-> snap.val, meta |-> snap.meta]
          ELSE listYielded' = listYielded
    /\ lState' = [pc |-> "done", wantedMeta |-> NONE]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, cState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, putWritesUnexpectedErr, copyDone >>

(* ------------------------------------------------------------------ *)
(* copy_thread("src", "dst"): reads writes before chunks              *)
(* ------------------------------------------------------------------ *)
CopyReadCp ==
    /\ EnableCopyThread
    /\ cState.pc = "idle"
    /\ db["src"].cpDoc # NONE
    /\ cState' = [pc |-> "read_writes", cpSnap |-> db["src"].cpDoc,
                  writesSnap |-> EmptyWrites, ops |-> << >>, pos |-> 1]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, lState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

CopyReadWrites ==
    /\ cState.pc = "read_writes"
    /\ cState' = [cState EXCEPT !.pc = "read_chunks", !.writesSnap = db["src"].writes]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, lState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

CopyReadChunks ==
    /\ cState.pc = "read_chunks"
    /\ LET chunkOps == SetToSeq({ [kind |-> "set_chunk", owner |-> c.owner, sha |-> c.sha, idx |-> c.idx]
                                  : c \in db["src"].chunks })
           ws == cState.writesSnap
           present == { k \in WRITE_KEYS : ws[k] # NONE }
           writeOps == SetToSeq({ [kind |-> "set_write", key |-> k, val |-> ws[k].val,
                                   chunked |-> ws[k].chunked, writeOnce |-> ws[k].writeOnce]
                                  : k \in present })
           cp == cState.cpSnap
           cpOp == << [kind |-> "set_cp", val |-> cp.val, meta |-> cp.meta, chunked |-> cp.chunked] >>
       IN cState' = [cState EXCEPT !.pc = "flush", !.ops = chunkOps \o writeOps \o cpOp, !.pos = 1]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, lState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

CopyFlushBatch ==
    /\ cState.pc = "flush"
    /\ LET ops == cState.ops
           pos == cState.pos
       IN \E end \in pos..Len(ops) :
            LET slice == SubSeq(ops, pos, end)
            IN /\ db' = [db EXCEPT !["dst"] = ApplySeq(@, slice)]
               /\ cState' = [cState EXCEPT !.pc = IF end = Len(ops) THEN "done" ELSE "flush",
                                           !.pos = end + 1]
               /\ copyDone' = (copyDone \/ end = Len(ops))
    /\ UNCHANGED << crashes, pwState, putState, rState, lState, dState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr >>

(* ------------------------------------------------------------------ *)
(* _delete_checkpoint("src"): grouped via add_group                   *)
(* ------------------------------------------------------------------ *)
DeleteListChunks ==
    /\ EnableDelete
    /\ dState.pc = "idle"
    /\ (AllowConcurrentDelete \/ WritersIdle)
    /\ (db["src"].cpDoc # NONE \/ db["src"].chunks # {} \/ \E k \in WRITE_KEYS : db["src"].writes[k] # NONE)
    /\ LET delChunks == SetToSeq({ [kind |-> "del_chunk", owner |-> c.owner, sha |-> c.sha, idx |-> c.idx]
                                   : c \in db["src"].chunks })
       IN dState' = [pc |-> "list_writes", ops |-> delChunks, pos |-> 1]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, lState, cState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

DeleteListWrites ==
    /\ dState.pc = "list_writes"
    /\ LET present == { k \in WRITE_KEYS : db["src"].writes[k] # NONE }
           delWrites == SetToSeq({ [kind |-> "del_write", key |-> k] : k \in present })
       IN dState' = [dState EXCEPT !.pc = "flush",
                                   !.ops = @ \o delWrites \o << [kind |-> "del_cp"] >>,
                                   !.pos = 1]
    /\ UNCHANGED << db, crashes, pwState, putState, rState, lState, cState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

DeleteFlushBatch ==
    /\ dState.pc = "flush"
    /\ LET ops == dState.ops
           pos == dState.pos
           ends == IF DeleteFitsOneBatch THEN {Len(ops)} ELSE pos..Len(ops)
       IN \E end \in ends :
            LET slice == SubSeq(ops, pos, end)
            IN /\ db' = [db EXCEPT !["src"] = ApplySeq(@, slice)]
               /\ dState' = [dState EXCEPT !.pc = IF end = Len(ops) THEN "done" ELSE "flush",
                                           !.pos = end + 1]
    /\ UNCHANGED << crashes, pwState, putState, rState, lState, cState,
                    firstVisibleReg, wsEpoch, wsLastActor, staleSpecialOverwrite,
                    readError, listYielded, putWritesUnexpectedErr, copyDone >>

Terminal ==
    /\ (~EnablePut \/ \A a \in PutActors : putState[a].pc \in {"done", "crashed"})
    /\ (~EnablePutWrites \/ \A a \in PWActors : pwState[a].pc \in {"done", "crashed", "error"})
    /\ (~EnableReader \/ rState.pc = "done" \/ (rState.pc = "idle" /\ db["src"].cpDoc = NONE))
    /\ (~EnableListFilter \/ lState.pc = "done" \/ (lState.pc = "idle" /\ db["src"].cpDoc = NONE))
    /\ (~EnableCopyThread \/ cState.pc = "done" \/ (cState.pc = "idle" /\ db["src"].cpDoc = NONE))
    /\ (~EnableDelete \/ dState.pc = "done"
        \/ (dState.pc = "idle" /\ db["src"].cpDoc = NONE /\ db["src"].chunks = {}
            /\ \A k \in WRITE_KEYS : db["src"].writes[k] = NONE))
    /\ UNCHANGED vars

Next ==
    \/ \E a \in PutActors : PutStart(a) \/ PutFlushBatch(a) \/ PutCrash(a)
    \/ \E a \in PWActors : PWStart(a) \/ PWPrecheck(a) \/ PWFlushBatch(a) \/ PWRecheck(a) \/ PWCrash(a)
    \/ ReaderReadCp \/ ReaderFetchCpChunks \/ ReaderStreamWrites \/ ReaderFetchWriteChunks
    \/ ListScanMeta \/ ListBatchGet
    \/ CopyReadCp \/ CopyReadWrites \/ CopyReadChunks \/ CopyFlushBatch
    \/ DeleteListChunks \/ DeleteListWrites \/ DeleteFlushBatch
    \/ Terminal

Spec == Init /\ [][Next]_vars

(* ------------------------------------------------------------------ *)
(* Invariants                                                         *)
(* ------------------------------------------------------------------ *)
SourceCpChunksComplete ==
    db["src"].cpDoc # NONE /\ db["src"].cpDoc.chunked =>
        ChunkSetFor("cp", db["src"].cpDoc.sha) \subseteq db["src"].chunks

SourceWriteChunksComplete ==
    \A k \in WRITE_KEYS :
        db["src"].writes[k] # NONE /\ db["src"].writes[k].chunked =>
            ChunkSetFor(k, db["src"].writes[k].sha) \subseteq db["src"].chunks

WriteOnceImmutable ==
    \A k \in REG_KEYS :
        firstVisibleReg[k] # NONE /\ db["src"].writes[k] # NONE =>
            db["src"].writes[k].val = firstVisibleReg[k]

NoReadError == readError = NONE

NoListMetaPayloadMismatch ==
    listYielded # NONE =>
        listYielded.meta = listYielded.wanted /\ listYielded.meta = listYielded.val

NoUnexpectedPutWritesError == ~putWritesUnexpectedErr

NoStaleSpecialOverwrite == ~staleSpecialOverwrite

CopiedDocsChunksComplete ==
    /\ (db["dst"].cpDoc # NONE /\ db["dst"].cpDoc.chunked =>
            ChunkSetFor("cp", db["dst"].cpDoc.sha) \subseteq db["dst"].chunks)
    /\ (copyDone =>
            \A k \in WRITE_KEYS :
                db["dst"].writes[k] # NONE /\ db["dst"].writes[k].chunked =>
                    ChunkSetFor(k, db["dst"].writes[k].sha) \subseteq db["dst"].chunks)

=============================================================================
