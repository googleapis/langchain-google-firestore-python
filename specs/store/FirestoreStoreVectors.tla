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
----------------------- MODULE FirestoreStoreVectors -----------------------
(*
 * Model of multi-RPC item and vector writes, deletes, and nearest-neighbor
 * semantic search in FirestoreStore:
 *   - src/langchain_google_firestore/langgraph_store.py
 *   - src/langchain_google_firestore/langgraph_store_utils.py
 *   - src/langchain_google_firestore/langgraph_checkpoint_utils.py
 *
 * Models one item key with positional vector slots 0..(MAX_VECS - 1).
 * Cross-item sharing of _BatchWriter is captured via initFill in
 * 0..MAX_INIT_FILL, representing buffered writes for earlier items in the
 * same batch().
 *)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Writers,        \* Concurrent writer actors (put / delete)
    Readers,        \* Concurrent semantic-search reader actors
    MAX_VECS,       \* Max vectors per put (indices 0..MAX_VECS-1)
    MAX_VER,        \* Bound on allocated vector versions
    BATCH_CAP,      \* Effective _BatchWriter flush threshold (500 in production)
    MAX_INIT_FILL,  \* Preceding other-item ops in _BatchWriter (0..BATCH_CAP-1)
    K_INIT,         \* Initial k in _nearest
    K_MAX,          \* Max k in _nearest
    AllowCrash,     \* TRUE to allow client crash / unrecovered commit error
    AllowUnindexed  \* TRUE to also allow a store created without index=

ASSUME MAX_VECS >= 1
ASSUME BATCH_CAP >= 1
ASSUME MAX_INIT_FILL >= 0 /\ MAX_INIT_FILL < BATCH_CAP

VecIdx == 0..(MAX_VECS - 1)
NoneItem == [present |-> FALSE, vecCount |-> 0, vecVer |-> 0]
NoneVec  == [present |-> FALSE, ver |-> 0]

VARIABLES
    itemDoc,    \* Current committed item document in {collection}
    vecDocs,    \* [VecIdx -> committed vector document in {collection}Vectors]
    nextVer,    \* Monotonic surrogate for uuid.uuid4().hex
    wState,     \* Per-writer actor state
    rState,     \* Per-reader (_nearest) actor state
    crashed     \* TRUE if any writer crashed

vars == <<itemDoc, vecDocs, nextVer, wState, rState, crashed>>

-----------------------------------------------------------------------------
(* Helper operators *)

PutWriteOps(vc, ver) ==
    [i \in 1..(vc + 1) |->
        IF i <= vc
        THEN [kind |-> "set_vec", idx |-> i - 1, ver |-> ver]
        ELSE [kind |-> "set_item", vecCount |-> vc, ver |-> ver]]

RECURSIVE SortedSeq(_)
SortedSeq(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
         IN <<m>> \o SortedSeq(S \ {m})

DeleteVecOps(idxSeq) ==
    [i \in 1..Len(idxSeq) |-> [kind |-> "del_vec", idx |-> idxSeq[i]]]

Take(seq, n) == SubSeq(seq, 1, n)
Drop(seq, n) == SubSeq(seq, n + 1, Len(seq))

ApplyBatchItem(it, ops) ==
    LET itemOps == SelectSeq(ops, LAMBDA o : o.kind \in {"set_item", "del_item"})
    IN IF Len(itemOps) = 0 THEN it
       ELSE LET last == itemOps[Len(itemOps)]
            IN IF last.kind = "del_item"
               THEN NoneItem
               ELSE [present |-> TRUE, vecCount |-> last.vecCount, vecVer |-> last.ver]

ApplyBatchVecIdx(vd, idx, ops) ==
    LET vOps == SelectSeq(ops, LAMBDA o : o.kind \in {"set_vec", "del_vec"} /\ o.idx = idx)
    IN IF Len(vOps) = 0 THEN vd
       ELSE LET last == vOps[Len(vOps)]
            IN IF last.kind = "del_vec"
               THEN NoneVec
               ELSE [present |-> TRUE, ver |-> last.ver]

ItemFullyIndexed(it, vds) ==
    /\ it.present
    /\ it.vecCount >= 1
    /\ \A i \in 0..(it.vecCount - 1) : vds[i].present /\ vds[i].ver = it.vecVer

UpdateReaderContinuity(newItem, newVecs) ==
    LET ok == ItemFullyIndexed(newItem, newVecs)
    IN rState' = [r \in Readers |->
            IF rState[r].pc \in {"query", "get_item", "rank"}
            THEN [rState[r] EXCEPT !.alwaysIndexed = @ /\ ok]
            ELSE rState[r]]

IsCurrent(hasSnap, snap, hit) ==
    hasSnap /\ snap.present /\ snap.vecCount >= 1 /\ snap.vecVer = hit.ver

RECURSIVE FirstMatchingHit(_, _, _)
FirstMatchingHit(hits, hasSnap, snap) ==
    IF Len(hits) = 0 THEN 0
    ELSE LET h == hits[1]
         IN IF IsCurrent(hasSnap, snap, h)
            THEN h.ver
            ELSE FirstMatchingHit(Tail(hits), hasSnap, snap)

AllOrders(S, m) ==
    {seq \in [1..m -> S] : \A i, j \in 1..m : i # j => seq[i] # seq[j]}

(*
 * _WriteBuffer._place(writes): if prior buffered ops exist (otherCnt > 0) and
 * the whole group does not fit beside them, flush the prior ops first. Then
 * split writes into chunks of size at most BATCH_CAP.
 *)
QueueGroup(otherCnt, writes) ==
    LET effectiveOther == IF otherCnt > 0 /\ otherCnt + Len(writes) > BATCH_CAP
                          THEN 0 ELSE otherCnt
        space == BATCH_CAP - effectiveOther
        takeN == IF Len(writes) <= space THEN Len(writes) ELSE space
    IN [otherCnt |-> effectiveOther,
        buf      |-> Take(writes, takeN),
        rem      |-> Drop(writes, takeN),
        pc       |-> IF takeN < Len(writes) THEN "mid_flush" ELSE "final_flush"]

-----------------------------------------------------------------------------
(* Initial state *)

IdleWriter ==
    [pc |-> "idle", indexed |-> TRUE, keep |-> 0,
     otherCnt |-> 0, pending |-> <<>>, buf |-> <<>>, rem |-> <<>>]

IdleReader ==
    [pc |-> "idle", k |-> K_INIT, hits |-> <<>>,
     hasSnap |-> FALSE, snap |-> NoneItem,
     alwaysIndexed |-> FALSE, resultVer |-> 0, resultSnapVer |-> 0]

Init ==
    /\ itemDoc = NoneItem
    /\ vecDocs = [i \in VecIdx |-> NoneVec]
    /\ nextVer = 1
    /\ wState  = [w \in Writers |-> IdleWriter]
    /\ rState  = [r \in Readers |-> IdleReader]
    /\ crashed = FALSE

-----------------------------------------------------------------------------
(* Writer actions: _put queries leftovers first, then calls writer.add_group *)

StartPut(w, vc, initFill, isIndexed) ==
    /\ wState[w].pc = "idle"
    /\ nextVer <= MAX_VER
    /\ (isIndexed \/ AllowUnindexed)
    /\ LET effVc == IF isIndexed THEN vc ELSE 0
           ops   == PutWriteOps(effVc, nextVer)
       IN wState' = [wState EXCEPT ![w] = [
              pc       |-> IF isIndexed THEN "query_leftover" ELSE "queue_group",
              indexed  |-> isIndexed,
              keep     |-> effVc,
              otherCnt |-> initFill,
              pending  |-> ops,
              buf      |-> <<>>,
              rem      |-> <<>>]]
    /\ nextVer' = nextVer + 1
    /\ UNCHANGED <<itemDoc, vecDocs, rState, crashed>>

StartDelete(w, initFill, isIndexed) ==
    /\ wState[w].pc = "idle"
    /\ (isIndexed \/ AllowUnindexed)
    /\ wState' = [wState EXCEPT ![w] = [
           pc       |-> IF isIndexed THEN "query_leftover" ELSE "queue_group",
           indexed  |-> isIndexed,
           keep     |-> 0,
           otherCnt |-> initFill,
           pending  |-> <<[kind |-> "del_item"]>>,
           buf      |-> <<>>,
           rem      |-> <<>>]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, rState, crashed>>

QueryLeftoverAndQueue(w) ==
    /\ wState[w].pc = "query_leftover"
    /\ LET st     == wState[w]
           found  == SortedSeq({i \in VecIdx : i >= st.keep /\ vecDocs[i].present})
           writes == st.pending \o DeleteVecOps(found)
           q      == QueueGroup(st.otherCnt, writes)
       IN wState' = [wState EXCEPT ![w] = [@ EXCEPT
              !.pc       = q.pc,
              !.otherCnt = q.otherCnt,
              !.pending  = <<>>,
              !.buf      = q.buf,
              !.rem      = q.rem]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, rState, crashed>>

QueueUnindexed(w) ==
    /\ wState[w].pc = "queue_group"
    /\ LET st == wState[w]
           q  == QueueGroup(st.otherCnt, st.pending)
       IN wState' = [wState EXCEPT ![w] = [@ EXCEPT
              !.pc       = q.pc,
              !.otherCnt = q.otherCnt,
              !.pending  = <<>>,
              !.buf      = q.buf,
              !.rem      = q.rem]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, rState, crashed>>

MidFlush(w) ==
    /\ wState[w].pc = "mid_flush"
    /\ LET st    == wState[w]
           newIt == ApplyBatchItem(itemDoc, st.buf)
           newVd == [i \in VecIdx |-> ApplyBatchVecIdx(vecDocs[i], i, st.buf)]
           takeN == IF Len(st.rem) <= BATCH_CAP THEN Len(st.rem) ELSE BATCH_CAP
       IN /\ itemDoc' = newIt
          /\ vecDocs' = newVd
          /\ UpdateReaderContinuity(newIt, newVd)
          /\ wState' = [wState EXCEPT ![w] = [@ EXCEPT
                 !.pc       = IF takeN < Len(st.rem) THEN "mid_flush" ELSE "final_flush",
                 !.otherCnt = 0,
                 !.buf      = Take(st.rem, takeN),
                 !.rem      = Drop(st.rem, takeN)]]
    /\ UNCHANGED <<nextVer, crashed>>

FinalFlush(w) ==
    /\ wState[w].pc = "final_flush"
    /\ LET st    == wState[w]
           newIt == ApplyBatchItem(itemDoc, st.buf)
           newVd == [i \in VecIdx |-> ApplyBatchVecIdx(vecDocs[i], i, st.buf)]
       IN /\ itemDoc' = newIt
          /\ vecDocs' = newVd
          /\ UpdateReaderContinuity(newIt, newVd)
          /\ wState' = [wState EXCEPT ![w] = IdleWriter]
    /\ UNCHANGED <<nextVer, crashed>>

CrashWriter(w) ==
    /\ AllowCrash
    /\ wState[w].pc \in {"query_leftover", "queue_group", "mid_flush", "final_flush"}
    /\ wState' = [wState EXCEPT ![w] = [IdleWriter EXCEPT !.pc = "crashed"]]
    /\ crashed' = TRUE
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, rState>>

-----------------------------------------------------------------------------
(* Reader actions: _nearest with _items_to_read refetching stale snapshots *)

StartSearch(r) ==
    /\ rState[r].pc \in {"idle", "done"}
    /\ rState' = [rState EXCEPT ![r] = [
           pc            |-> "query",
           k             |-> K_INIT,
           hits          |-> <<>>,
           hasSnap       |-> FALSE,
           snap          |-> NoneItem,
           alwaysIndexed |-> ItemFullyIndexed(itemDoc, vecDocs),
           resultVer     |-> 0,
           resultSnapVer |-> 0]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, wState, crashed>>

SearchVectorQuery(r) ==
    /\ rState[r].pc = "query"
    /\ LET st      == rState[r]
           present == {i \in VecIdx : vecDocs[i].present}
           m       == IF Cardinality(present) < st.k THEN Cardinality(present) ELSE st.k
       IN \E order \in AllOrders(present, m) :
            LET hitSeq  == [j \in 1..m |-> [idx |-> order[j], ver |-> vecDocs[order[j]].ver]]
                \* _items_to_read refetches whenever any hit's version differs from cached snap.
                needGet == \E j \in 1..m : ~IsCurrent(st.hasSnap, st.snap, hitSeq[j])
            IN rState' = [rState EXCEPT ![r] = [@ EXCEPT
                   !.hits = hitSeq,
                   !.pc   = IF needGet THEN "get_item" ELSE "rank"]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, wState, crashed>>

SearchGetItem(r) ==
    /\ rState[r].pc = "get_item"
    /\ rState' = [rState EXCEPT ![r] = [@ EXCEPT
           !.hasSnap = TRUE,
           !.snap    = itemDoc,
           !.pc      = "rank"]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, wState, crashed>>

SearchRank(r) ==
    /\ rState[r].pc = "rank"
    /\ LET st      == rState[r]
           matched == FirstMatchingHit(st.hits, st.hasSnap, st.snap)
           stop    == (matched # 0) \/ (Len(st.hits) < st.k) \/ (st.k >= K_MAX)
           nextK   == IF st.k * 2 > K_MAX THEN K_MAX ELSE st.k * 2
       IN rState' = [rState EXCEPT ![r] =
              IF stop
              THEN [@ EXCEPT !.pc = "done",
                             !.resultVer = matched,
                             !.resultSnapVer = IF matched # 0 THEN st.snap.vecVer ELSE 0]
              ELSE [@ EXCEPT !.pc = "query", !.k = nextK]]
    /\ UNCHANGED <<itemDoc, vecDocs, nextVer, wState, crashed>>

-----------------------------------------------------------------------------
Next ==
    \/ \E w \in Writers, vc \in 0..MAX_VECS, f \in 0..MAX_INIT_FILL, idx \in BOOLEAN :
         StartPut(w, vc, f, idx)
    \/ \E w \in Writers, f \in 0..MAX_INIT_FILL, idx \in BOOLEAN :
         StartDelete(w, f, idx)
    \/ \E w \in Writers : QueryLeftoverAndQueue(w)
    \/ \E w \in Writers : QueueUnindexed(w)
    \/ \E w \in Writers : MidFlush(w)
    \/ \E w \in Writers : FinalFlush(w)
    \/ \E w \in Writers : CrashWriter(w)
    \/ \E r \in Readers : StartSearch(r)
    \/ \E r \in Readers : SearchVectorQuery(r)
    \/ \E r \in Readers : SearchGetItem(r)
    \/ \E r \in Readers : SearchRank(r)
    \/ ((\A w \in Writers : wState[w].pc = "crashed") /\ Readers = {} /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants *)

AllWritersStopped == \A w \in Writers : wState[w].pc \in {"idle", "crashed"}
AllWritersIdle    == \A w \in Writers : wState[w].pc = "idle"

InvTypeOK ==
    /\ itemDoc.present \in BOOLEAN
    /\ itemDoc.vecCount \in 0..MAX_VECS
    /\ itemDoc.vecVer \in 0..MAX_VER
    /\ \A i \in VecIdx : vecDocs[i].present \in BOOLEAN /\ vecDocs[i].ver \in 0..MAX_VER
    /\ nextVer \in 1..(MAX_VER + 1)

InvQuiescentVectorCompleteness ==
    (AllWritersIdle /\ ~crashed /\ itemDoc.present) =>
        \A i \in 0..(itemDoc.vecCount - 1) :
            vecDocs[i].present /\ vecDocs[i].ver = itemDoc.vecVer

InvCrashSafeVectorCompleteness ==
    (AllWritersStopped /\ itemDoc.present) =>
        \A i \in 0..(itemDoc.vecCount - 1) :
            vecDocs[i].present /\ vecDocs[i].ver = itemDoc.vecVer

InvQuiescentNoOrphanVectors ==
    (AllWritersIdle /\ ~crashed) =>
        \A i \in VecIdx :
            vecDocs[i].present => (itemDoc.present /\ i < itemDoc.vecCount)

InvSearchVersionIntegrity ==
    \A r \in Readers :
        (rState[r].pc = "done" /\ rState[r].resultVer # 0) =>
            rState[r].resultVer = rState[r].resultSnapVer

InvSearchNoFalseMiss ==
    \A r \in Readers :
        (rState[r].pc = "done" /\ rState[r].alwaysIndexed) =>
            rState[r].resultVer # 0

=============================================================================
