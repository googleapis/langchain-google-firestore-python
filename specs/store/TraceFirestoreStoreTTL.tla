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
---------------------- MODULE TraceFirestoreStoreTTL ----------------------
(*
 * Trace-validation wrapper for FirestoreStoreTTL.tla.
 * TraceData is generated in a temporary directory by specs/validate_traces.py
 * from real FirestoreStore executions against FakeFirestore.
 *)
EXTENDS FirestoreStoreTTL, TraceData

VARIABLE l

traceVars == << l, vars >>

TraceInit == Init /\ l = 1

Step(ev) ==
    /\ RawTrace(NONE)[l].event = ev
    /\ l' = l + 1

MatchTick ==
    /\ Step("tick")
    /\ Tick
    /\ clock' = RawTrace(NONE)[l].clock

MatchStartPut ==
    /\ Step("start_put")
    /\ StartPut(RawTrace(NONE)[l].actor, RawTrace(NONE)[l].k, RawTrace(NONE)[l].vc, RawTrace(NONE)[l].hasTtl, RawTrace(NONE)[l].ttlMin)

MatchStartDelete ==
    /\ Step("start_delete")
    /\ StartDelete(RawTrace(NONE)[l].actor, RawTrace(NONE)[l].k)

MatchWriterQueryLeftover ==
    /\ Step("writer_query_leftover")
    /\ WriterQueryLeftover(RawTrace(NONE)[l].actor)

SameItem(a, b) ==
    /\ a.present = b.present
    /\ a.vecCount = b.vecCount
    /\ (a.vecCount > 0 => a.vecVer = b.vecVer)
    /\ a.hasTtlMin = b.hasTtlMin
    /\ a.ttlMin = b.ttlMin
    /\ a.hasExp = b.hasExp
    /\ a.exp = b.exp
    /\ a.ut = b.ut

SameItems(xs, ys) ==
    /\ DOMAIN xs = DOMAIN ys
    /\ \A k \in DOMAIN xs : SameItem(xs[k], ys[k])

MatchWriterMidFlush ==
    /\ Step("writer_mid_flush")
    /\ WriterMidFlush(RawTrace(NONE)[l].actor)
    /\ SameItems(itemDoc', RawTrace(NONE)[l].itemDoc)
    /\ vecDocs' = RawTrace(NONE)[l].vecDocs

MatchWriterFinalFlush ==
    /\ Step("writer_final_flush")
    /\ WriterFinalFlush(RawTrace(NONE)[l].actor)
    /\ SameItems(itemDoc', RawTrace(NONE)[l].itemDoc)
    /\ vecDocs' = RawTrace(NONE)[l].vecDocs

MatchStartRead ==
    /\ Step("start_read")
    /\ StartRead(RawTrace(NONE)[l].actor, RawTrace(NONE)[l].k)

MatchRefreshFlush ==
    /\ Step("refresh_flush")
    /\ RefreshFlush(RawTrace(NONE)[l].actor)
    /\ SameItems(itemDoc', RawTrace(NONE)[l].itemDoc)
    /\ vecDocs' = RawTrace(NONE)[l].vecDocs
    /\ rState'[RawTrace(NONE)[l].actor].pc = RawTrace(NONE)[l].pc

MatchRefreshLookup ==
    /\ Step("refresh_lookup")
    /\ RefreshLookup(RawTrace(NONE)[l].actor)
    /\ rState'[RawTrace(NONE)[l].actor].pc = RawTrace(NONE)[l].pc

MatchStartSweep ==
    /\ Step("start_sweep")
    /\ StartSweep(RawTrace(NONE)[l].actor)

MatchSweepQuery ==
    /\ Step("sweep_query")
    /\ SweepQuery(RawTrace(NONE)[l].actor)
    /\ sState'[RawTrace(NONE)[l].actor].pc = RawTrace(NONE)[l].pc
    /\ Len(sState'[RawTrace(NONE)[l].actor].page) = RawTrace(NONE)[l].pageLen

MatchSweepDeleteCommit ==
    /\ Step("sweep_delete_commit")
    /\ SweepDeleteCommit(RawTrace(NONE)[l].actor)
    /\ SameItems(itemDoc', RawTrace(NONE)[l].itemDoc)
    /\ vecDocs' = RawTrace(NONE)[l].vecDocs
    /\ sState'[RawTrace(NONE)[l].actor].pc = RawTrace(NONE)[l].pc

MatchSweepLookup ==
    /\ Step("sweep_lookup")
    /\ SweepLookup(RawTrace(NONE)[l].actor)
    /\ sState'[RawTrace(NONE)[l].actor].pc = RawTrace(NONE)[l].pc
    /\ Len(sState'[RawTrace(NONE)[l].actor].page) = RawTrace(NONE)[l].pageLen

MatchBgExpireVec ==
    /\ Step("bg_expire_vec")
    /\ BgExpireVec(RawTrace(NONE)[l].k, RawTrace(NONE)[l].idx)
    /\ vecDocs' = RawTrace(NONE)[l].vecDocs

TraceNext ==
    /\ l <= Len(RawTrace(NONE))
    /\ \/ MatchTick
       \/ MatchStartPut
       \/ MatchStartDelete
       \/ MatchWriterQueryLeftover
       \/ MatchWriterMidFlush
       \/ MatchWriterFinalFlush
       \/ MatchStartRead
       \/ MatchRefreshFlush
       \/ MatchRefreshLookup
       \/ MatchStartSweep
       \/ MatchSweepQuery
       \/ MatchSweepDeleteCommit
       \/ MatchSweepLookup
       \/ MatchBgExpireVec

TraceDone == l > Len(RawTrace(NONE)) /\ UNCHANGED traceVars

TraceSpec == TraceInit /\ [][TraceNext \/ TraceDone]_traceVars /\ WF_traceVars(TraceNext)

TraceMatched == <>(l > Len(RawTrace(NONE)))

=============================================================================
