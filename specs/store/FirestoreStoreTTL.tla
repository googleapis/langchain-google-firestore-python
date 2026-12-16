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
------------------------- MODULE FirestoreStoreTTL --------------------------
(*
 * Model of TTL expiry, refresh_on_read (_refresh), cursor-paged sweep_ttl
 * (_sweep + _delete_unchanged), concurrent put / delete (_put), optional
 * Firestore background TTL deletion, and logical clock advance:
 *   - src/langchain_google_firestore/langgraph_store.py
 *   - src/langchain_google_firestore/langgraph_store_utils.py
 *)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    NUM_KEYS,        \* Number of distinct item keys (1..NUM_KEYS)
    Writers,         \* Writer actor IDs (put / delete)
    Readers,         \* Reader actor IDs (get with refresh_ttl=TRUE)
    Sweepers,        \* Sweeper actor IDs (sweep_ttl)
    MAX_VECS,        \* Max vector count per item
    MAX_TIME,        \* Max discrete logical clock value (0..MAX_TIME)
    TTL_CHOICES,     \* Set of positive TTL durations in ticks
    MAX_PUTS,        \* Total StartPut budget
    MAX_DELS,        \* Total StartDelete budget
    MAX_READS,       \* Total StartRead budget
    MAX_SWEEPS,      \* Total StartSweep budget
    BATCH_CAP,       \* _BatchWriter / _refresh_batches size limit (500 in prod)
    SWEEP_PAGE_SIZE, \* _expired_query limit (500 in prod)
    OmitExpired,     \* FirestoreStore(ttl={"omit_expired": OmitExpired})
    AllowBgTTL,      \* TRUE to allow Firestore async TTL policy per-doc deletion
    AllowNoTtlPut,   \* TRUE to allow PutOp(..., ttl=None)
    ReaderIndexed,   \* TRUE if readers/sweepers use an indexed store (FALSE skips vectors)
    NONE

ASSUME NUM_KEYS >= 1
ASSUME MAX_VECS >= 0
ASSUME BATCH_CAP >= 1
ASSUME SWEEP_PAGE_SIZE >= 1

Keys == 1..NUM_KEYS
VecIdx == 0..(MAX_VECS - 1)

ItemRef(k)    == [kind |-> "item", k |-> k, idx |-> 0]
VecRef(k, i)  == [kind |-> "vec",  k |-> k, idx |-> i]

NoneItem == [present |-> FALSE, vecCount |-> 0, vecVer |-> 0,
             hasTtlMin |-> FALSE, ttlMin |-> 0,
             hasExp |-> FALSE, exp |-> 0, ut |-> 0]
NoneVec  == [present |-> FALSE, ver |-> 0,
             hasExp |-> FALSE, exp |-> 0, ut |-> 0]

VARIABLES
    clock,        \* Current logical UTC time (_utcnow())
    nextVer,      \* Monotonic version allocated per put
    nextUt,       \* Monotonic Firestore server update_time allocated per commit
    itemDoc,      \* [Keys -> item document record]
    vecDocs,      \* [Keys -> [VecIdx -> vector document record]]
    wState,       \* Per-writer actor state
    rState,       \* Per-reader actor state
    sState,       \* Per-sweeper actor state
    opsUsed,      \* [puts, dels, reads, sweeps] counters
    \* Ghost observation variables
    lastPutHadTtl,
    expiryRegressedSameVer,
    expiryRegressedNewVer,
    sweepDeletedLiveItem,
    sweepDeletedLiveVecOfLiveItem,
    sweepMissedUntouchedExpired,
    readerRaisedRejected,
    sweeperRaisedPrecond,
    unindexedTouchedVectors

vars == <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, sState, opsUsed,
          lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
          sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
          sweepMissedUntouchedExpired, readerRaisedRejected, sweeperRaisedPrecond,
          unindexedTouchedVectors>>

ghostVars == <<lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
               sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
               sweepMissedUntouchedExpired, readerRaisedRejected, sweeperRaisedPrecond,
               unindexedTouchedVectors>>

-----------------------------------------------------------------------------
(* Helper operators *)

Take(seq, n) == SubSeq(seq, 1, n)
Drop(seq, n) == SubSeq(seq, n + 1, Len(seq))

RECURSIVE SortedInts(_)
SortedInts(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
         IN <<m>> \o SortedInts(S \ {m})

(* Lexicographic cursor ordering matching order_by("expires_at").order_by("__name__"). *)
ItemCurLt(a, b) ==
    (a.exp < b.exp) \/ (a.exp = b.exp /\ a.k < b.k)

VecCurLt(a, b) ==
    \/ a.exp < b.exp
    \/ (a.exp = b.exp /\ a.k < b.k)
    \/ (a.exp = b.exp /\ a.k = b.k /\ a.idx < b.idx)

RECURSIVE SortedItemEntries(_)
SortedItemEntries(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x = y \/ ItemCurLt(x, y)
         IN <<m>> \o SortedItemEntries(S \ {m})

RECURSIVE SortedVecEntries(_)
SortedVecEntries(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x = y \/ VecCurLt(x, y)
         IN <<m>> \o SortedVecEntries(S \ {m})

DocExists(ref) ==
    IF ref.kind = "item"
    THEN itemDoc[ref.k].present
    ELSE vecDocs[ref.k][ref.idx].present

DocUt(ref) ==
    IF ref.kind = "item"
    THEN itemDoc[ref.k].ut
    ELSE vecDocs[ref.k][ref.idx].ut

PutWriteOps(k, vc, ver, hasTtl, ttlMin, exp) ==
    [i \in 1..(vc + 1) |->
        IF i <= vc
        THEN [kind |-> "set_vec", k |-> k, idx |-> i - 1, ver |-> ver,
              hasExp |-> hasTtl, exp |-> exp]
        ELSE [kind |-> "set_item", k |-> k, vecCount |-> vc, ver |-> ver,
              hasTtlMin |-> hasTtl, ttlMin |-> ttlMin,
              hasExp |-> hasTtl, exp |-> exp]]

DeleteVecOps(k, idxSeq) ==
    [i \in 1..Len(idxSeq) |-> [kind |-> "del_vec", k |-> k, idx |-> idxSeq[i]]]

\* _refreshes: item update carries last_update_time = snapUt; vectors carry none.
RefreshOps(k, vc, newExp, snapUt) ==
    [i \in 1..(vc + 1) |->
        IF i = 1
        THEN [ref |-> ItemRef(k), newExp |-> newExp, hasUt |-> TRUE, reqUt |-> snapUt]
        ELSE [ref |-> VecRef(k, i - 2), newExp |-> newExp, hasUt |-> FALSE, reqUt |-> 0]]

ApplyPutItem(it, k, ops, ut) ==
    LET mine == SelectSeq(ops, LAMBDA o : o.kind \in {"set_item", "del_item"} /\ o.k = k)
    IN IF Len(mine) = 0 THEN it
       ELSE LET o == mine[Len(mine)]
            IN IF o.kind = "del_item"
               THEN NoneItem
               ELSE [present |-> TRUE, vecCount |-> o.vecCount, vecVer |-> o.ver,
                     hasTtlMin |-> o.hasTtlMin, ttlMin |-> o.ttlMin,
                     hasExp |-> o.hasExp, exp |-> o.exp, ut |-> ut]

ApplyPutVec(vd, k, idx, ops, ut) ==
    LET mine == SelectSeq(ops, LAMBDA o : o.kind \in {"set_vec", "del_vec"} /\ o.k = k /\ o.idx = idx)
    IN IF Len(mine) = 0 THEN vd
       ELSE LET o == mine[Len(mine)]
            IN IF o.kind = "del_vec"
               THEN NoneVec
               ELSE [present |-> TRUE, ver |-> o.ver,
                     hasExp |-> o.hasExp, exp |-> o.exp, ut |-> ut]

ApplyLastPutHadTtl(cur, k, ops) ==
    LET mine == SelectSeq(ops, LAMBDA o : o.kind \in {"set_item", "del_item"} /\ o.k = k)
    IN IF Len(mine) = 0 THEN cur
       ELSE LET o == mine[Len(mine)]
            IN IF o.kind = "del_item" THEN FALSE ELSE o.hasTtlMin

ApplyRefreshItem(it, k, batch, ut) ==
    LET mine == SelectSeq(batch, LAMBDA o : o.ref.kind = "item" /\ o.ref.k = k)
    IN IF Len(mine) = 0 THEN it
       ELSE [it EXCEPT !.hasExp = TRUE, !.exp = mine[Len(mine)].newExp, !.ut = ut]

ApplyRefreshVec(vd, k, idx, batch, ut) ==
    LET mine == SelectSeq(batch, LAMBDA o : o.ref.kind = "vec" /\ o.ref.k = k /\ o.ref.idx = idx)
    IN IF Len(mine) = 0 THEN vd
       ELSE [vd EXCEPT !.hasExp = TRUE, !.exp = mine[Len(mine)].newExp, !.ut = ut]

\* _unchanged_refreshes: drop the whole group if the item's update_time changed
\* or it is gone; otherwise drop only missing vectors.
FilterUnchangedRefresh(group, snapUt) ==
    IF Len(group) = 0 \/ ~DocExists(group[1].ref) \/ DocUt(group[1].ref) # snapUt
    THEN <<>>
    ELSE SelectSeq(group, LAMBDA o : DocExists(o.ref))

BatchRefreshAllowed(batch) ==
    \A i \in 1..Len(batch) :
        LET o == batch[i]
        IN DocExists(o.ref) /\ (o.hasUt => DocUt(o.ref) = o.reqUt)

-----------------------------------------------------------------------------
(* Initial state *)

IdleWriter == [pc |-> "idle", k |-> 1, keep |-> 0, pending |-> <<>>, buf |-> <<>>, rem |-> <<>>]
IdleReader == [pc |-> "idle", k |-> 1, snapVer |-> 0, snapUt |-> 0, group |-> <<>>, cursor |-> 1]
IdleSweeper == [pc |-> "idle", phase |-> "items", cutoff |-> 0,
                hasCursor |-> FALSE, cursor |-> NONE, lastCursor |-> NONE,
                origLen |-> 0, page |-> <<>>, initExpired |-> [k \in Keys |-> 0]]

Init ==
    /\ clock = 0
    /\ nextVer = 1
    /\ nextUt = 1
    /\ itemDoc = [k \in Keys |-> NoneItem]
    /\ vecDocs = [k \in Keys |-> [i \in VecIdx |-> NoneVec]]
    /\ wState  = [w \in Writers |-> IdleWriter]
    /\ rState  = [r \in Readers |-> IdleReader]
    /\ sState  = [s \in Sweepers |-> IdleSweeper]
    /\ opsUsed = [puts |-> 0, dels |-> 0, reads |-> 0, sweeps |-> 0]
    /\ lastPutHadTtl = [k \in Keys |-> FALSE]
    /\ expiryRegressedSameVer = FALSE
    /\ expiryRegressedNewVer = FALSE
    /\ sweepDeletedLiveItem = FALSE
    /\ sweepDeletedLiveVecOfLiveItem = FALSE
    /\ sweepMissedUntouchedExpired = FALSE
    /\ readerRaisedRejected = FALSE
    /\ sweeperRaisedPrecond = FALSE
    /\ unindexedTouchedVectors = FALSE

-----------------------------------------------------------------------------
(* Logical clock advance *)

Tick ==
    /\ clock < MAX_TIME
    /\ clock' = clock + 1
    /\ UNCHANGED <<nextVer, nextUt, itemDoc, vecDocs, wState, rState, sState, opsUsed, ghostVars>>

-----------------------------------------------------------------------------
(* Writer actions: _put queries leftovers first, then queues via add_group *)

StartPut(w, k, vc, hasTtl, ttlMin) ==
    /\ wState[w].pc = "idle"
    /\ opsUsed.puts < MAX_PUTS
    /\ (hasTtl \/ AllowNoTtlPut)
    /\ LET effTtl == IF hasTtl THEN ttlMin ELSE 0
           exp    == IF hasTtl THEN clock + ttlMin ELSE 0
           ops    == PutWriteOps(k, vc, nextVer, hasTtl, effTtl, exp)
       IN wState' = [wState EXCEPT ![w] = [
              pc      |-> "put_query",
              k       |-> k,
              keep    |-> vc,
              pending |-> ops,
              buf     |-> <<>>,
              rem     |-> <<>>]]
    /\ nextVer' = nextVer + 1
    /\ opsUsed' = [opsUsed EXCEPT !.puts = @ + 1]
    /\ UNCHANGED <<clock, nextUt, itemDoc, vecDocs, rState, sState, ghostVars>>

StartDelete(w, k) ==
    /\ wState[w].pc = "idle"
    /\ opsUsed.dels < MAX_DELS
    /\ wState' = [wState EXCEPT ![w] = [
           pc      |-> "put_query",
           k       |-> k,
           keep    |-> 0,
           pending |-> <<[kind |-> "del_item", k |-> k]>>,
           buf     |-> <<>>,
           rem     |-> <<>>]]
    /\ opsUsed' = [opsUsed EXCEPT !.dels = @ + 1]
    /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, rState, sState, ghostVars>>

WriterQueryLeftover(w) ==
    /\ wState[w].pc = "put_query"
    /\ LET st     == wState[w]
           found  == SortedInts({i \in VecIdx : i >= st.keep /\ vecDocs[st.k][i].present})
           writes == st.pending \o DeleteVecOps(st.k, found)
           takeN  == IF Len(writes) <= BATCH_CAP THEN Len(writes) ELSE BATCH_CAP
       IN wState' = [wState EXCEPT ![w] = [@ EXCEPT
              !.pc      = IF takeN < Len(writes) THEN "mid_flush" ELSE "final_flush",
              !.pending = <<>>,
              !.buf     = Take(writes, takeN),
              !.rem     = Drop(writes, takeN)]]
    /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, rState, sState, opsUsed, ghostVars>>

WriterMidFlush(w) ==
    /\ wState[w].pc = "mid_flush"
    /\ LET st    == wState[w]
           ut    == nextUt
           takeN == IF Len(st.rem) <= BATCH_CAP THEN Len(st.rem) ELSE BATCH_CAP
       IN /\ itemDoc' = [k \in Keys |-> ApplyPutItem(itemDoc[k], k, st.buf, ut)]
          /\ vecDocs' = [k \in Keys |-> [i \in VecIdx |-> ApplyPutVec(vecDocs[k][i], k, i, st.buf, ut)]]
          /\ lastPutHadTtl' = [k \in Keys |-> ApplyLastPutHadTtl(lastPutHadTtl[k], k, st.buf)]
          /\ nextUt' = ut + 1
          /\ wState' = [wState EXCEPT ![w] = [@ EXCEPT
                 !.pc  = IF takeN < Len(st.rem) THEN "mid_flush" ELSE "final_flush",
                 !.buf = Take(st.rem, takeN),
                 !.rem = Drop(st.rem, takeN)]]
    /\ UNCHANGED <<clock, nextVer, rState, sState, opsUsed,
                   expiryRegressedSameVer, expiryRegressedNewVer,
                   sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                   sweepMissedUntouchedExpired, readerRaisedRejected,
                   sweeperRaisedPrecond, unindexedTouchedVectors>>

WriterFinalFlush(w) ==
    /\ wState[w].pc = "final_flush"
    /\ LET st == wState[w]
           ut == nextUt
       IN /\ itemDoc' = [k \in Keys |-> ApplyPutItem(itemDoc[k], k, st.buf, ut)]
          /\ vecDocs' = [k \in Keys |-> [i \in VecIdx |-> ApplyPutVec(vecDocs[k][i], k, i, st.buf, ut)]]
          /\ lastPutHadTtl' = [k \in Keys |-> ApplyLastPutHadTtl(lastPutHadTtl[k], k, st.buf)]
          /\ nextUt' = ut + 1
          /\ wState' = [wState EXCEPT ![w] = IdleWriter]
    /\ UNCHANGED <<clock, nextVer, rState, sState, opsUsed,
                   expiryRegressedSameVer, expiryRegressedNewVer,
                   sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                   sweepMissedUntouchedExpired, readerRaisedRejected,
                   sweeperRaisedPrecond, unindexedTouchedVectors>>

-----------------------------------------------------------------------------
(* Reader actions: batch([GetOp(k, refresh_ttl=TRUE)]) -> _refresh         *)

StartRead(r, k) ==
    /\ rState[r].pc = "idle"
    /\ opsUsed.reads < MAX_READS
    /\ LET snap == itemDoc[k]
           expired == snap.hasExp /\ snap.exp <= clock
           visible == snap.present /\ ~(OmitExpired /\ expired)
           vc == IF ReaderIndexed THEN snap.vecCount ELSE 0
       IN /\ visible
          /\ snap.hasTtlMin
          /\ rState' = [rState EXCEPT ![r] = [
                 pc      |-> "refresh_flush",
                 k       |-> k,
                 snapVer |-> snap.vecVer,
                 snapUt  |-> snap.ut,
                 group   |-> RefreshOps(k, vc, clock + snap.ttlMin, snap.ut),
                 cursor  |-> 1]]
    /\ opsUsed' = [opsUsed EXCEPT !.reads = @ + 1]
    /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, sState, ghostVars>>

RefreshFlush(r) ==
    /\ rState[r].pc = "refresh_flush"
    /\ LET st    == rState[r]
           endIx == IF st.cursor + BATCH_CAP - 1 <= Len(st.group)
                    THEN st.cursor + BATCH_CAP - 1
                    ELSE Len(st.group)
           batch == SubSeq(st.group, st.cursor, endIx)
           touchesVec == \E i \in 1..Len(batch) : batch[i].ref.kind = "vec"
       IN IF BatchRefreshAllowed(batch)
          THEN LET ut == nextUt
                   touchesItem == \E i \in 1..Len(batch) : batch[i].ref.kind = "item"
                   newExp == batch[1].newExp
                   curIt  == itemDoc[st.k]
                   regressed == touchesItem /\ curIt.present /\ curIt.hasExp /\ newExp < curIt.exp
               IN /\ itemDoc' = [k \in Keys |-> ApplyRefreshItem(itemDoc[k], k, batch, ut)]
                  /\ vecDocs' = [k \in Keys |-> [i \in VecIdx |-> ApplyRefreshVec(vecDocs[k][i], k, i, batch, ut)]]
                  /\ nextUt' = ut + 1
                  /\ expiryRegressedSameVer' = (expiryRegressedSameVer \/ (regressed /\ curIt.vecVer = st.snapVer))
                  /\ expiryRegressedNewVer'  = (expiryRegressedNewVer  \/ (regressed /\ curIt.vecVer # st.snapVer))
                  /\ unindexedTouchedVectors' = (unindexedTouchedVectors \/ (~ReaderIndexed /\ touchesVec))
                  /\ rState' = [rState EXCEPT ![r] =
                         IF endIx = Len(st.group)
                         THEN IdleReader
                         ELSE [@ EXCEPT !.cursor = endIx + 1]]
                  /\ UNCHANGED <<clock, nextVer, wState, sState, opsUsed,
                                 lastPutHadTtl, sweepDeletedLiveItem,
                                 sweepDeletedLiveVecOfLiveItem,
                                 sweepMissedUntouchedExpired,
                                 readerRaisedRejected, sweeperRaisedPrecond>>
          ELSE /\ unindexedTouchedVectors' = (unindexedTouchedVectors \/ (~ReaderIndexed /\ touchesVec))
               /\ rState' = [rState EXCEPT ![r] = [@ EXCEPT !.pc = "refresh_lookup"]]
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, sState, opsUsed,
                              lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
                              sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                              sweepMissedUntouchedExpired, readerRaisedRejected, sweeperRaisedPrecond>>

RefreshLookup(r) ==
    /\ rState[r].pc = "refresh_lookup"
    /\ LET st  == rState[r]
           rem == FilterUnchangedRefresh(st.group, st.snapUt)
       IN IF Len(rem) = Len(st.group)
          THEN /\ rState' = [rState EXCEPT ![r] = [IdleReader EXCEPT !.pc = "raised"]]
               /\ readerRaisedRejected' = TRUE
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, sState, opsUsed,
                              lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
                              sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                              sweepMissedUntouchedExpired, sweeperRaisedPrecond,
                              unindexedTouchedVectors>>
          ELSE IF Len(rem) = 0
          THEN /\ rState' = [rState EXCEPT ![r] = IdleReader]
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, sState, opsUsed, ghostVars>>
          ELSE /\ rState' = [rState EXCEPT ![r] = [@ EXCEPT !.pc = "refresh_flush", !.group = rem, !.cursor = 1]]
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, sState, opsUsed, ghostVars>>

-----------------------------------------------------------------------------
(* Sweeper actions: cursor-paged sweep_ttl()                               *)

StartSweep(s) ==
    /\ sState[s].pc = "idle"
    /\ opsUsed.sweeps < MAX_SWEEPS
    /\ sState' = [sState EXCEPT ![s] = [
           pc          |-> "sweep_query",
           phase       |-> "items",
           cutoff      |-> clock,
           hasCursor   |-> FALSE,
           cursor      |-> NONE,
           lastCursor  |-> NONE,
           origLen     |-> 0,
           page        |-> <<>>,
           initExpired |-> [k \in Keys |->
               IF itemDoc[k].present /\ itemDoc[k].hasExp /\ itemDoc[k].exp <= clock
               THEN itemDoc[k].ut ELSE 0]]]
    /\ opsUsed' = [opsUsed EXCEPT !.sweeps = @ + 1]
    /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, ghostVars>>

AdvanceSweepPhase(st) ==
    IF st.phase = "items" /\ ReaderIndexed
    THEN [st EXCEPT !.pc = "sweep_query", !.phase = "vectors",
                    !.hasCursor = FALSE, !.cursor = NONE, !.lastCursor = NONE,
                    !.origLen = 0, !.page = <<>>]
    ELSE IdleSweeper

NextPageOrPhase(st) ==
    IF st.origLen < SWEEP_PAGE_SIZE
    THEN AdvanceSweepPhase(st)
    ELSE [st EXCEPT !.pc = "sweep_query",
                    !.hasCursor = TRUE, !.cursor = st.lastCursor,
                    !.origLen = 0, !.page = <<>>]

MissedExpiredCheck(st) ==
    st.phase = "items" /\
    \E k \in Keys :
        st.initExpired[k] # 0 /\ itemDoc[k].present /\ itemDoc[k].ut = st.initExpired[k]

SweepQuery(s) ==
    /\ sState[s].pc = "sweep_query"
    /\ LET st == sState[s]
           raw == IF st.phase = "items"
                  THEN LET cand == { [exp |-> itemDoc[k].exp, k |-> k,
                                      ref |-> ItemRef(k), ut |-> itemDoc[k].ut]
                                     : k \in { x \in Keys :
                                                 itemDoc[x].present
                                                 /\ itemDoc[x].hasExp
                                                 /\ itemDoc[x].exp <= st.cutoff
                                                 /\ (~st.hasCursor \/ ItemCurLt(st.cursor, [exp |-> itemDoc[x].exp, k |-> x])) } }
                       IN SortedItemEntries(cand)
                  ELSE LET cand == { [exp |-> vecDocs[p[1]][p[2]].exp, k |-> p[1], idx |-> p[2],
                                      ref |-> VecRef(p[1], p[2]), ut |-> vecDocs[p[1]][p[2]].ut]
                                     : p \in { q \in Keys \X VecIdx :
                                                 vecDocs[q[1]][q[2]].present
                                                 /\ vecDocs[q[1]][q[2]].hasExp
                                                 /\ vecDocs[q[1]][q[2]].exp <= st.cutoff
                                                 /\ (~st.hasCursor \/ VecCurLt(st.cursor, [exp |-> vecDocs[q[1]][q[2]].exp, k |-> q[1], idx |-> q[2]])) } }
                       IN SortedVecEntries(cand)
           takeN == IF Len(raw) <= SWEEP_PAGE_SIZE THEN Len(raw) ELSE SWEEP_PAGE_SIZE
           pg    == Take(raw, takeN)
           touchesVec == st.phase = "vectors"
       IN /\ unindexedTouchedVectors' = (unindexedTouchedVectors \/ (~ReaderIndexed /\ touchesVec))
          /\ IF takeN = 0
             THEN /\ sweepMissedUntouchedExpired' = (sweepMissedUntouchedExpired \/ MissedExpiredCheck(st))
                  /\ sState' = [sState EXCEPT ![s] = AdvanceSweepPhase(st)]
             ELSE LET last == pg[takeN]
                      lastCur == IF st.phase = "items"
                                 THEN [exp |-> last.exp, k |-> last.k]
                                 ELSE [exp |-> last.exp, k |-> last.k, idx |-> last.idx]
                      refsAndUt == [i \in 1..takeN |-> [ref |-> pg[i].ref, ut |-> pg[i].ut]]
                  IN /\ sState' = [sState EXCEPT ![s] = [@ EXCEPT
                            !.pc = "sweep_commit", !.origLen = takeN,
                            !.lastCursor = lastCur, !.page = refsAndUt]]
                     /\ UNCHANGED sweepMissedUntouchedExpired
    /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, opsUsed,
                   lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
                   sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                   readerRaisedRejected, sweeperRaisedPrecond>>

SweepDeleteCommit(s) ==
    /\ sState[s].pc = "sweep_commit"
    /\ LET st == sState[s]
           allUnchanged == \A i \in 1..Len(st.page) :
               DocExists(st.page[i].ref) /\ DocUt(st.page[i].ref) = st.page[i].ut
           delRefs == {st.page[i].ref : i \in 1..Len(st.page)}
       IN IF allUnchanged
          THEN LET liveItemHit == \E r \in delRefs :
                       r.kind = "item" /\ itemDoc[r.k].present /\
                       (~itemDoc[r.k].hasExp \/ itemDoc[r.k].exp > clock)
                   liveVecHit == \E r \in delRefs :
                       r.kind = "vec" /\ vecDocs[r.k][r.idx].present /\
                       itemDoc[r.k].present /\
                       itemDoc[r.k].vecVer = vecDocs[r.k][r.idx].ver /\
                       r.idx < itemDoc[r.k].vecCount /\
                       (~itemDoc[r.k].hasExp \/ itemDoc[r.k].exp > clock)
                   newItems == [k \in Keys |-> IF ItemRef(k) \in delRefs THEN NoneItem ELSE itemDoc[k]]
                   newVecs  == [k \in Keys |-> [i \in VecIdx |-> IF VecRef(k, i) \in delRefs THEN NoneVec ELSE vecDocs[k][i]]]
                   phaseDone == st.origLen < SWEEP_PAGE_SIZE
                   missed == phaseDone /\ st.phase = "items" /\
                       \E k \in Keys : st.initExpired[k] # 0 /\ newItems[k].present /\ newItems[k].ut = st.initExpired[k]
               IN /\ itemDoc' = newItems
                  /\ vecDocs' = newVecs
                  /\ lastPutHadTtl' = [k \in Keys |-> IF ItemRef(k) \in delRefs THEN FALSE ELSE lastPutHadTtl[k]]
                  /\ sweepDeletedLiveItem' = (sweepDeletedLiveItem \/ liveItemHit)
                  /\ sweepDeletedLiveVecOfLiveItem' = (sweepDeletedLiveVecOfLiveItem \/ liveVecHit)
                  /\ sweepMissedUntouchedExpired' = (sweepMissedUntouchedExpired \/ missed)
                  /\ sState' = [sState EXCEPT ![s] = NextPageOrPhase(st)]
                  /\ UNCHANGED <<clock, nextVer, nextUt, wState, rState, opsUsed,
                                 expiryRegressedSameVer, expiryRegressedNewVer,
                                 readerRaisedRejected, sweeperRaisedPrecond,
                                 unindexedTouchedVectors>>
          ELSE /\ sState' = [sState EXCEPT ![s] = [@ EXCEPT !.pc = "sweep_lookup"]]
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, opsUsed, ghostVars>>

SweepLookup(s) ==
    /\ sState[s].pc = "sweep_lookup"
    /\ LET st == sState[s]
           unch == SelectSeq(st.page, LAMBDA e : DocExists(e.ref) /\ DocUt(e.ref) = e.ut)
       IN IF Len(unch) = Len(st.page)
          THEN /\ sState' = [sState EXCEPT ![s] = [IdleSweeper EXCEPT !.pc = "raised"]]
               /\ sweeperRaisedPrecond' = TRUE
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, opsUsed,
                              lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
                              sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                              sweepMissedUntouchedExpired, readerRaisedRejected,
                              unindexedTouchedVectors>>
          ELSE IF Len(unch) = 0
          THEN \* Continue to next cursor page when origLen = SWEEP_PAGE_SIZE.
               LET phaseDone == st.origLen < SWEEP_PAGE_SIZE
               IN /\ sweepMissedUntouchedExpired' = (sweepMissedUntouchedExpired \/ (phaseDone /\ MissedExpiredCheck(st)))
                  /\ sState' = [sState EXCEPT ![s] = NextPageOrPhase(st)]
                  /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, opsUsed,
                                 lastPutHadTtl, expiryRegressedSameVer, expiryRegressedNewVer,
                                 sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                                 readerRaisedRejected, sweeperRaisedPrecond,
                                 unindexedTouchedVectors>>
          ELSE /\ sState' = [sState EXCEPT ![s] = [@ EXCEPT !.pc = "sweep_commit", !.page = unch]]
               /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, vecDocs, wState, rState, opsUsed, ghostVars>>

-----------------------------------------------------------------------------
(* Firestore background async TTL policy: deletes any single expired doc   *)

BgExpireItem(k) ==
    /\ AllowBgTTL
    /\ itemDoc[k].present /\ itemDoc[k].hasExp /\ itemDoc[k].exp <= clock
    /\ itemDoc' = [itemDoc EXCEPT ![k] = NoneItem]
    /\ lastPutHadTtl' = [lastPutHadTtl EXCEPT ![k] = FALSE]
    /\ UNCHANGED <<clock, nextVer, nextUt, vecDocs, wState, rState, sState, opsUsed,
                   expiryRegressedSameVer, expiryRegressedNewVer,
                   sweepDeletedLiveItem, sweepDeletedLiveVecOfLiveItem,
                   sweepMissedUntouchedExpired, readerRaisedRejected,
                   sweeperRaisedPrecond, unindexedTouchedVectors>>

BgExpireVec(k, i) ==
    /\ AllowBgTTL
    /\ vecDocs[k][i].present /\ vecDocs[k][i].hasExp /\ vecDocs[k][i].exp <= clock
    /\ vecDocs' = [vecDocs EXCEPT ![k][i] = NoneVec]
    /\ UNCHANGED <<clock, nextVer, nextUt, itemDoc, wState, rState, sState, opsUsed, ghostVars>>

-----------------------------------------------------------------------------
AllStopped ==
    /\ \A w \in Writers  : wState[w].pc = "idle"
    /\ \A r \in Readers  : rState[r].pc \in {"idle", "raised"}
    /\ \A s \in Sweepers : sState[s].pc \in {"idle", "raised"}

Terminal ==
    /\ AllStopped
    /\ clock = MAX_TIME
    /\ (Writers = {} \/ (opsUsed.puts = MAX_PUTS /\ opsUsed.dels = MAX_DELS))
    /\ (Readers = {} \/ opsUsed.reads = MAX_READS
        \/ ~\E k \in Keys : itemDoc[k].present /\ itemDoc[k].hasTtlMin
                            /\ ~(OmitExpired /\ itemDoc[k].hasExp /\ itemDoc[k].exp <= clock))
    /\ (Sweepers = {} \/ opsUsed.sweeps = MAX_SWEEPS)
    /\ (~AllowBgTTL \/ ((~\E k \in Keys : itemDoc[k].present /\ itemDoc[k].hasExp /\ itemDoc[k].exp <= clock)
                        /\ (~\E k \in Keys, i \in VecIdx : vecDocs[k][i].present /\ vecDocs[k][i].hasExp /\ vecDocs[k][i].exp <= clock)))
    /\ UNCHANGED vars

Next ==
    \/ Tick
    \/ \E w \in Writers, k \in Keys, vc \in 0..MAX_VECS, ht \in BOOLEAN, ttl \in TTL_CHOICES :
         StartPut(w, k, vc, ht, ttl)
    \/ \E w \in Writers, k \in Keys : StartDelete(w, k)
    \/ \E w \in Writers : WriterQueryLeftover(w)
    \/ \E w \in Writers : WriterMidFlush(w)
    \/ \E w \in Writers : WriterFinalFlush(w)
    \/ \E r \in Readers, k \in Keys : StartRead(r, k)
    \/ \E r \in Readers : RefreshFlush(r)
    \/ \E r \in Readers : RefreshLookup(r)
    \/ \E s \in Sweepers : StartSweep(s)
    \/ \E s \in Sweepers : SweepQuery(s)
    \/ \E s \in Sweepers : SweepDeleteCommit(s)
    \/ \E s \in Sweepers : SweepLookup(s)
    \/ \E k \in Keys : BgExpireItem(k)
    \/ \E k \in Keys, i \in VecIdx : BgExpireVec(k, i)
    \/ Terminal

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants *)

AllIdle ==
    /\ \A w \in Writers  : wState[w].pc = "idle"
    /\ \A r \in Readers  : rState[r].pc = "idle"
    /\ \A s \in Sweepers : sState[s].pc = "idle"

InvNoReaderError  == ~readerRaisedRejected
InvNoSweeperError == ~sweeperRaisedPrecond

InvNoTtlOnPermanentItem ==
    \A k \in Keys :
        (itemDoc[k].present /\ ~lastPutHadTtl[k]) => ~itemDoc[k].hasExp

InvNoExpiryRegressionSameVer == ~expiryRegressedSameVer
InvNoExpiryRegressionNewVer  == ~expiryRegressedNewVer

InvQuiescentExpiryAligned ==
    (AllIdle /\ ~AllowBgTTL /\ ReaderIndexed) =>
        \A k \in Keys :
            itemDoc[k].present =>
                \A i \in 0..(itemDoc[k].vecCount - 1) :
                    (vecDocs[k][i].present /\ vecDocs[k][i].ver = itemDoc[k].vecVer) =>
                        (vecDocs[k][i].hasExp = itemDoc[k].hasExp /\
                         vecDocs[k][i].exp    = itemDoc[k].exp)

InvSweepNeverDeletesLiveItem == ~sweepDeletedLiveItem
InvSweepNeverDeletesLiveVec  == ~sweepDeletedLiveVecOfLiveItem
InvSweepCompleteness         == ~sweepMissedUntouchedExpired
InvUnindexedSkipsVectors     == ~unindexedTouchedVectors

InvLiveVectorsIntact ==
    (AllIdle /\ ~AllowBgTTL /\ ReaderIndexed) =>
        \A k \in Keys :
            (itemDoc[k].present /\ (~itemDoc[k].hasExp \/ itemDoc[k].exp > clock)) =>
                \A i \in 0..(itemDoc[k].vecCount - 1) :
                    vecDocs[k][i].present /\ vecDocs[k][i].ver = itemDoc[k].vecVer

=============================================================================
