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
------------------------ MODULE TraceLifecycleOps -------------------------
(*
 * Trace-validation wrapper for LifecycleOps.tla.
 * TraceData is generated in a temporary directory by specs/validate_traces.py
 * from real FirestoreCheckpointSaver executions against FakeFirestore.
 *)
EXTENDS LifecycleOps, TraceData

VARIABLE l

traceVars == << l, vars >>

TraceInit == Init /\ l = 1

Step(ev) ==
    /\ RawTrace(NONE)[l].event = ev
    /\ l' = l + 1

MatchPut ==
    /\ Step("put")
    /\ PutCheckpoint(RawTrace(NONE)[l].ns)
    /\ cp' = RawTrace(NONE)[l].cp

MatchPruneStart ==
    /\ Step("prune_start")
    /\ PruneStart
    /\ pState'.nsList = RawTrace(NONE)[l].nsList

MatchPruneReadHead ==
    /\ Step("prune_read_head")
    /\ PruneReadHead
    /\ pState'.nsList = RawTrace(NONE)[l].nsList

MatchPruneCheckDelta ==
    /\ Step("prune_check_delta")
    /\ PruneCheckDelta
    /\ pState'.calls = RawTrace(NONE)[l].calls

MatchPrunePlanNext ==
    /\ Step("prune_plan_next")
    /\ PrunePlanNext
    /\ pState'.pc = RawTrace(NONE)[l].pc

MatchPruneFlushCallP1 ==
    /\ Step("prune_flush_call_p1")
    /\ PruneFlushCallPass1
    /\ cp' = RawTrace(NONE)[l].cp
    /\ phantom' = RawTrace(NONE)[l].phantom

MatchPruneCallP2 ==
    /\ Step("prune_call_p2")
    /\ PruneCallPass2

MatchPruneFlushFinal ==
    /\ Step("prune_flush_final")
    /\ PruneFlushFinal
    /\ cp' = RawTrace(NONE)[l].cp
    /\ phantom' = RawTrace(NONE)[l].phantom

MatchDfrStart ==
    /\ Step("dfr_start")
    /\ DfrStart
    /\ dState'.targetRuns = RawTrace(NONE)[l].targetRuns

MatchDfrQueryRuns ==
    /\ Step("dfr_query_runs")
    /\ DfrQueryRuns
    /\ dState'.doomed = RawTrace(NONE)[l].doomed

MatchDfrQueryLater ==
    /\ Step("dfr_query_later")
    /\ DfrQueryLater

MatchDfrCheckDelta ==
    /\ Step("dfr_check_delta")
    /\ DfrCheckDelta
    /\ dState'.pc = RawTrace(NONE)[l].pc

MatchDfrFlush ==
    /\ Step("dfr_flush")
    /\ DfrFlush
    /\ cp' = RawTrace(NONE)[l].cp
    /\ phantom' = RawTrace(NONE)[l].phantom

MatchDtStart ==
    /\ Step("dt_start")
    /\ DtStart
    /\ tState'.nsList = RawTrace(NONE)[l].nsList

MatchDtPickNs ==
    /\ Step("dt_pick_ns")
    /\ DtPickNs
    /\ tState'.pc = RawTrace(NONE)[l].pc

MatchDtFlushP1 ==
    /\ Step("dt_flush_p1")
    /\ DtFlushP1
    /\ cp' = RawTrace(NONE)[l].cp
    /\ phantom' = RawTrace(NONE)[l].phantom

MatchDtScanP2 ==
    /\ Step("dt_scan_p2")
    /\ DtScanP2

MatchDtFlushFinal ==
    /\ Step("dt_flush_final")
    /\ DtFlushFinal
    /\ cp' = RawTrace(NONE)[l].cp
    /\ phantom' = RawTrace(NONE)[l].phantom

TraceNext ==
    /\ l <= Len(RawTrace(NONE))
    /\ \/ MatchPut
       \/ MatchPruneStart
       \/ MatchPruneReadHead
       \/ MatchPruneCheckDelta
       \/ MatchPrunePlanNext
       \/ MatchPruneFlushCallP1
       \/ MatchPruneCallP2
       \/ MatchPruneFlushFinal
       \/ MatchDfrStart
       \/ MatchDfrQueryRuns
       \/ MatchDfrQueryLater
       \/ MatchDfrCheckDelta
       \/ MatchDfrFlush
       \/ MatchDtStart
       \/ MatchDtPickNs
       \/ MatchDtFlushP1
       \/ MatchDtScanP2
       \/ MatchDtFlushFinal

TraceDone == l > Len(RawTrace(NONE)) /\ UNCHANGED traceVars

TraceSpec == TraceInit /\ [][TraceNext \/ TraceDone]_traceVars /\ WF_traceVars(TraceNext)

TraceMatched == <>(l > Len(RawTrace(NONE)))

=============================================================================
