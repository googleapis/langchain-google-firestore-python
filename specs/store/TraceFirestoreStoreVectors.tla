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
-------------------- MODULE TraceFirestoreStoreVectors --------------------
(*
 * Trace-validation wrapper for FirestoreStoreVectors.tla.
 * TraceData is generated in a temporary directory by specs/validate_traces.py
 * from real FirestoreStore executions against FakeFirestore.
 *)
EXTENDS FirestoreStoreVectors, TraceData

VARIABLE l

traceVars == << l, vars >>

TraceInit == Init /\ l = 1

Step(ev) ==
    /\ Trace[l].event = ev
    /\ l' = l + 1

MatchStartPut ==
    /\ Step("start_put")
    /\ StartPut(Trace[l].actor, Trace[l].vc, Trace[l].initFill, Trace[l].indexed)

MatchStartDelete ==
    /\ Step("start_delete")
    /\ StartDelete(Trace[l].actor, Trace[l].initFill, Trace[l].indexed)

MatchQueryLeftover ==
    /\ Step("query_leftover")
    /\ QueryLeftoverAndQueue(Trace[l].actor)

MatchQueueUnindexed ==
    /\ Step("queue_unindexed")
    /\ QueueUnindexed(Trace[l].actor)

MatchMidFlush ==
    /\ Step("mid_flush")
    /\ MidFlush(Trace[l].actor)
    /\ itemDoc' = Trace[l].itemDoc
    /\ vecDocs' = Trace[l].vecDocs

MatchFinalFlush ==
    /\ Step("final_flush")
    /\ FinalFlush(Trace[l].actor)
    /\ itemDoc' = Trace[l].itemDoc
    /\ vecDocs' = Trace[l].vecDocs

MatchStartSearch ==
    /\ Step("start_search")
    /\ StartSearch(Trace[l].actor)

MatchSearchVectorQuery ==
    /\ Step("search_query")
    /\ SearchVectorQuery(Trace[l].actor)
    /\ rState'[Trace[l].actor].hits = Trace[l].hits
    /\ rState'[Trace[l].actor].pc = Trace[l].pc

MatchSearchGetItem ==
    /\ Step("search_get_item")
    /\ SearchGetItem(Trace[l].actor)
    /\ rState'[Trace[l].actor].snap = Trace[l].snap

MatchSearchRank ==
    /\ Step("search_rank")
    /\ SearchRank(Trace[l].actor)
    /\ rState'[Trace[l].actor].pc = Trace[l].pc
    /\ rState'[Trace[l].actor].resultVer = Trace[l].resultVer

TraceNext ==
    /\ l <= Len(Trace)
    /\ \/ MatchStartPut
       \/ MatchStartDelete
       \/ MatchQueryLeftover
       \/ MatchQueueUnindexed
       \/ MatchMidFlush
       \/ MatchFinalFlush
       \/ MatchStartSearch
       \/ MatchSearchVectorQuery
       \/ MatchSearchGetItem
       \/ MatchSearchRank

TraceDone == l > Len(Trace) /\ UNCHANGED traceVars

TraceSpec == TraceInit /\ [][TraceNext \/ TraceDone]_traceVars /\ WF_traceVars(TraceNext)

TraceMatched == <>(l > Len(Trace))

=============================================================================
