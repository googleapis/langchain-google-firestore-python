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
--------------------------- MODULE LifecycleOps ----------------------------
(*
 * Model of FirestoreCheckpointSaver lifecycle operations:
 *   - prune(thread_ids, strategy="keep_latest")
 *   - delete_for_runs(run_ids)
 *   - delete_thread(thread_id)
 * interleaved with checkpoint put (root, subgraph-call "sub_call" with ":",
 * persistent subgraph "sub_persist") and mid-operation crash + retry.
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    MaxCpId,                \* e.g. 3
    MaxCrashes,             \* e.g. 1
    MaxOpsPerActor,         \* Bound invocations per maintenance actor
    AllowConcurrentPut,     \* TRUE to allow put while maintenance runs
    AllowConcurrentMaint,   \* TRUE to allow overlapping prune / delete_for_runs / delete_thread
    AllowForkOrOutOfOrder,  \* FALSE = strictly monotonic append from current head
    SplitRunQueries,        \* TRUE to split delete_for_runs across 2 _run_queries RPCs
    EnableDelta,            \* TRUE to allow DeltaChannel checkpoints
    EnableSubgraph,         \* TRUE to allow "sub_call" and "sub_persist" namespaces
    EnablePhantom,          \* TRUE to allow crashed chunked put leaving phantom subdocs
    EnableDeleteThread,     \* TRUE to enable delete_thread
    DeleteFitsOneBatch,     \* TRUE when each checkpoint's parts + doc fit in one batch (<500)
    LexNsOrder,             \* TRUE = list_documents returns root, sub_persist, sub_call
    AllowSecondSubAfterRoot,\* FALSE = subgraph call on root r cannot append after root > r
    NONE

NS == IF EnableSubgraph THEN {"root", "sub_persist", "sub_call"} ELSE {"root"}
CPIDS == 1..MaxCpId
RUNS == {"r1", "r2"}

MaxOf(S) == CHOOSE x \in S : \A y \in S : x >= y
MinOf(S) == CHOOSE x \in S : \A y \in S : x <= y

RECURSIVE SetToSeqAsc(_)
SetToSeqAsc(S) ==
    IF S = {} THEN << >>
    ELSE LET m == MinOf(S)
         IN << m >> \o SetToSeqAsc(S \ {m})

RECURSIVE SetToSeqDesc(_)
SetToSeqDesc(S) ==
    IF S = {} THEN << >>
    ELSE LET m == MaxOf(S)
         IN << m >> \o SetToSeqDesc(S \ {m})

(*
 * _delete_checkpoint queues [parts..., doc] via add_group. When it fits in
 * one batch, parts and doc are deleted atomically; otherwise parts go first.
 *)
RECURSIVE DelCpOps(_, _)
DelCpOps(ns, idSeq) ==
    IF idSeq = << >> THEN << >>
    ELSE LET id == Head(idSeq)
             one == IF DeleteFitsOneBatch
                    THEN << [kind |-> "del_cp_atomic", ns |-> ns, id |-> id] >>
                    ELSE << [kind |-> "del_chunks", ns |-> ns, id |-> id],
                            [kind |-> "del_cp", ns |-> ns, id |-> id] >>
         IN one \o DelCpOps(ns, Tail(idSeq))

RECURSIVE ClearParentOps(_, _)
ClearParentOps(ns, idSeq) ==
    IF idSeq = << >> THEN << >>
    ELSE << [kind |-> "clear_parent", ns |-> ns, id |-> Head(idSeq)] >>
            \o ClearParentOps(ns, Tail(idSeq))

NsSeqLex(S) ==
    (IF "root" \in S THEN << "root" >> ELSE << >>)
    \o (IF "sub_persist" \in S THEN << "sub_persist" >> ELSE << >>)
    \o (IF "sub_call" \in S THEN << "sub_call" >> ELSE << >>)

VARIABLES
    cp,                     \* [NS -> [CPIDS -> NONE | record]]
    phantom,                \* [NS -> [CPIDS -> BOOLEAN]] (chunks/writes without cp doc)
    reqAnc,                 \* [NS -> [CPIDS -> SUBSET CPIDS]] ancestors required by DeltaChannel rebuild
    everCreated,            \* [NS -> SUBSET CPIDS] prevent re-minting same monotonic ID
    crashes,                \* 0..MaxCrashes
    pRuns,                  \* invocations of prune("keep_latest")
    dRuns,                  \* invocations of delete_for_runs
    tRuns,                  \* invocations of delete_thread
    pState,                 \* prune("keep_latest") state machine
    dState,                 \* delete_for_runs state machine
    tState,                 \* delete_thread state machine
    \* Ghost variables
    prunedNewerThanHead,    \* TRUE if prune deleted a checkpoint with id >= head it read
    pruneHitIncompleteHead, \* TRUE if prune failed reading chunks of a namespace head
    maintNotFound,          \* TRUE if update(parent_checkpoint_id=None) failed with NotFound
    justPruned,
    lastPruneRootHead,      \* Root head ID read by the most recently completed prune (0 if none)
    lastPruneSawSubCall,    \* TRUE if the most recently completed prune read a sub_call head
    justDeletedThread,
    lastDfrRuns

vars == << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
           pState, dState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
           maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
           justDeletedThread, lastDfrRuns >>

ExistingIds(ns) == { id \in CPIDS : cp[ns][id] # NONE }
ListedDocIds(ns) == { id \in CPIDS : cp[ns][id] # NONE \/ phantom[ns][id] }
ActiveNamespaces == { ns \in NS : ListedDocIds(ns) # {} }

MaintActive ==
    pState.pc # "idle" \/ dState.pc # "idle" \/ tState.pc # "idle"

PruneIdle == [pc |-> "idle", nsList |-> {}, heads |-> [ns \in NS |-> NONE],
              headOrder |-> << >>, calls |-> {}, planOrder |-> << >>,
              curNs |-> NONE, ops |-> << >>, pos |-> 1]
DfrIdle == [pc |-> "idle", targetRuns |-> {}, remRuns |-> {}, doomed |-> [ns \in NS |-> {}],
            scanNs |-> {}, orphaned |-> [ns \in NS |-> {}], blocked |-> FALSE,
            ops |-> << >>, pos |-> 1]
DtIdle == [pc |-> "idle", nsList |-> {}, curNs |-> NONE, ops |-> << >>, pos |-> 1]

Init ==
    /\ cp = [ns \in NS |-> [id \in CPIDS |-> NONE]]
    /\ phantom = [ns \in NS |-> [id \in CPIDS |-> FALSE]]
    /\ reqAnc = [ns \in NS |-> [id \in CPIDS |-> {}]]
    /\ everCreated = [ns \in NS |-> {}]
    /\ crashes = 0
    /\ pRuns = 0
    /\ dRuns = 0
    /\ tRuns = 0
    /\ pState = PruneIdle
    /\ dState = DfrIdle
    /\ tState = DtIdle
    /\ prunedNewerThanHead = FALSE
    /\ pruneHitIncompleteHead = FALSE
    /\ maintNotFound = FALSE
    /\ justPruned = FALSE
    /\ lastPruneRootHead = 0
    /\ lastPruneSawSubCall = FALSE
    /\ justDeletedThread = FALSE
    /\ lastDfrRuns = {}

UpdateTargetsMissing(cpMap, ops) ==
    \E i \in 1..Len(ops) :
        ops[i].kind = "clear_parent" /\ cpMap[ops[i].ns][ops[i].id] = NONE

ApplyMaintOne(st, op) ==
    CASE op.kind = "clear_parent" ->
            [st EXCEPT !.cp = [@ EXCEPT ![op.ns][op.id].parent = 0]]
      [] op.kind = "del_chunks" ->
            [st EXCEPT !.cp = IF @[op.ns][op.id] # NONE
                              THEN [@ EXCEPT ![op.ns][op.id].chunksPresent = FALSE]
                              ELSE @,
                       !.phantom = [@ EXCEPT ![op.ns][op.id] = FALSE]]
      [] op.kind = "del_cp" ->
            [st EXCEPT !.cp = [@ EXCEPT ![op.ns][op.id] = NONE]]
      [] op.kind = "del_cp_atomic" ->
            [st EXCEPT !.cp = [@ EXCEPT ![op.ns][op.id] = NONE],
                       !.phantom = [@ EXCEPT ![op.ns][op.id] = FALSE]]

RECURSIVE ApplyMaintSeq(_, _)
ApplyMaintSeq(st, ops) ==
    IF ops = << >> THEN st
    ELSE ApplyMaintSeq(ApplyMaintOne(st, Head(ops)), Tail(ops))

(* ------------------------------------------------------------------ *)
(* Checkpoint put                                                     *)
(* ------------------------------------------------------------------ *)
PutCheckpoint(ns) ==
    /\ (AllowConcurrentPut \/ ~MaintActive)
    /\ LET ex == ExistingIds(ns)
           avail == IF AllowForkOrOutOfOrder
                    THEN CPIDS \ everCreated[ns]
                    ELSE IF everCreated[ns] = {} THEN {1}
                         ELSE IF MaxOf(everCreated[ns]) < MaxCpId
                              THEN {MaxOf(everCreated[ns]) + 1}
                              ELSE {}
           parentChoices == IF ex = {} THEN {0}
                            ELSE IF AllowForkOrOutOfOrder THEN ex \cup {0}
                            ELSE {MaxOf(ex)}
           rootEx == ExistingIds("root")
           rootParentChoices ==
                IF ns # "sub_call" THEN {0}
                ELSE IF rootEx = {} THEN {}
                ELSE IF ex = {} THEN IF everCreated["sub_call"] = {} THEN {MaxOf(rootEx)} ELSE {}
                ELSE LET orig == cp["sub_call"][MaxOf(ex)].rootParent
                     IN IF AllowSecondSubAfterRoot \/ MaxOf(rootEx) = orig
                        THEN {orig}
                        ELSE {}
       IN /\ avail # {}
          /\ rootParentChoices # {}
          /\ \E id \in avail, par \in parentChoices, rPar \in rootParentChoices,
                run \in RUNS, dMode \in (IF EnableDelta THEN {"none", "snap", "rebuild"} ELSE {"none"}) :
                LET hasSnapBefore == \E x \in ex : x < id /\ cp[ns][x].deltaSnap
                    validDelta == (dMode # "rebuild") \/ hasSnapBefore
                    lastSnap == IF hasSnapBefore
                                THEN MaxOf({ x \in ex : x < id /\ cp[ns][x].deltaSnap })
                                ELSE 0
                    needed == IF dMode = "rebuild"
                              THEN { x \in ex : x >= lastSnap /\ x < id }
                              ELSE {}
                IN /\ validDelta
                   /\ cp' = [cp EXCEPT ![ns][id] =
                                [parent |-> par, rootParent |-> rPar, runId |-> run,
                                 deltaSnap |-> (dMode = "snap"),
                                 deltaRebuild |-> (dMode = "rebuild"),
                                 chunksPresent |-> TRUE]]
                   /\ phantom' = [phantom EXCEPT ![ns][id] = FALSE]
                   /\ reqAnc' = [reqAnc EXCEPT ![ns][id] = needed]
                   /\ everCreated' = [everCreated EXCEPT ![ns] = @ \cup {id}]
    /\ justPruned' = FALSE
    /\ lastPruneRootHead' = 0
    /\ lastPruneSawSubCall' = FALSE
    /\ justDeletedThread' = FALSE
    /\ lastDfrRuns' = {}
    /\ UNCHANGED << crashes, pRuns, dRuns, tRuns, pState, dState, tState,
                    prunedNewerThanHead, pruneHitIncompleteHead, maintNotFound >>

PutPhantomCrash(ns) ==
    /\ EnablePhantom
    /\ crashes < MaxCrashes
    /\ (AllowConcurrentPut \/ ~MaintActive)
    /\ LET avail == IF everCreated[ns] = {} THEN {1}
                    ELSE IF MaxOf(everCreated[ns]) < MaxCpId
                         THEN {MaxOf(everCreated[ns]) + 1}
                         ELSE {}
       IN /\ avail # {}
          /\ \E id \in avail :
                /\ phantom' = [phantom EXCEPT ![ns][id] = TRUE]
                /\ everCreated' = [everCreated EXCEPT ![ns] = @ \cup {id}]
                /\ crashes' = crashes + 1
    /\ justDeletedThread' = FALSE
    /\ UNCHANGED << cp, reqAnc, pRuns, dRuns, tRuns, pState, dState, tState,
                    prunedNewerThanHead, pruneHitIncompleteHead, maintNotFound,
                    justPruned, lastPruneRootHead, lastPruneSawSubCall, lastDfrRuns >>

(* ------------------------------------------------------------------ *)
(* prune([t1], strategy="keep_latest")                                *)
(* ------------------------------------------------------------------ *)
PruneStart ==
    /\ pState.pc = "idle"
    /\ pRuns < MaxOpsPerActor
    /\ (AllowConcurrentMaint \/ ~MaintActive)
    /\ ActiveNamespaces # {}
    /\ pRuns' = pRuns + 1
    /\ pState' = [PruneIdle EXCEPT !.pc = "read_head", !.nsList = ActiveNamespaces]
    /\ justPruned' = FALSE
    /\ lastPruneRootHead' = 0
    /\ lastPruneSawSubCall' = FALSE
    /\ justDeletedThread' = FALSE
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, dRuns, tRuns,
                    dState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, lastDfrRuns >>

PruneReadHead ==
    /\ pState.pc = "read_head"
    /\ IF pState.nsList = {}
       THEN /\ pState' = [pState EXCEPT !.pc = "check_delta"]
            /\ pruneHitIncompleteHead' = pruneHitIncompleteHead
       ELSE LET choices == IF LexNsOrder THEN {Head(NsSeqLex(pState.nsList))} ELSE pState.nsList
            IN \E ns \in choices :
                LET ex == ExistingIds(ns)
                IN IF ex = {}
                   THEN /\ pState' = [pState EXCEPT !.nsList = @ \ {ns}]
                        /\ pruneHitIncompleteHead' = pruneHitIncompleteHead
                   ELSE LET hid == MaxOf(ex)
                            hdoc == cp[ns][hid]
                        IN IF ~hdoc.chunksPresent
                           THEN /\ pruneHitIncompleteHead' = TRUE
                                /\ pState' = PruneIdle
                           ELSE /\ pState' = [pState EXCEPT
                                        !.nsList = @ \ {ns},
                                        !.headOrder = Append(@, ns),
                                        !.heads = [@ EXCEPT ![ns] =
                                            [id |-> hid, parent |-> hdoc.parent,
                                             rootParent |-> hdoc.rootParent,
                                             usesDelta |-> (hdoc.deltaSnap \/ hdoc.deltaRebuild)]]]
                                /\ pruneHitIncompleteHead' = pruneHitIncompleteHead
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, prunedNewerThanHead, maintNotFound,
                    justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

(* _refuse_delta_threads + _finished_subgraph_calls *)
PruneCheckDelta ==
    /\ pState.pc = "check_delta"
    /\ IF \E ns \in NS : pState.heads[ns] # NONE /\ pState.heads[ns].usesDelta
       THEN pState' = PruneIdle
       ELSE LET rHead == pState.heads["root"]
                calls == { ns \in NS :
                             ns = "sub_call"
                             /\ pState.heads[ns] # NONE
                             /\ rHead # NONE
                             /\ pState.heads[ns].rootParent # 0
                             /\ pState.heads[ns].rootParent < rHead.id }
            IN pState' = [pState EXCEPT !.pc = "plan_next",
                                        !.calls = calls,
                                        !.planOrder = pState.headOrder]
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

(* _keep_latest single loop over heads, in the order read by _heads. *)
PrunePlanNext ==
    /\ pState.pc = "plan_next"
    /\ IF pState.planOrder = << >>
       THEN IF pState.ops = << >>
            THEN /\ pState' = PruneIdle
                 /\ justPruned' = TRUE
                 /\ lastPruneRootHead' = IF pState.heads["root"] # NONE
                                         THEN pState.heads["root"].id ELSE 0
                 /\ lastPruneSawSubCall' = IF "sub_call" \in NS
                                           THEN pState.heads["sub_call"] # NONE ELSE FALSE
            ELSE /\ pState' = [pState EXCEPT !.pc = "flush_final", !.pos = 1]
                 /\ UNCHANGED << justPruned, lastPruneRootHead, lastPruneSawSubCall >>
       ELSE LET ns == Head(pState.planOrder)
                rest == Tail(pState.planOrder)
            IN IF ns \in pState.calls
               THEN \* _delete_namespace pass 1 queues existing checkpoints, then flushes.
                    LET dels == DelCpOps(ns, SetToSeqAsc(ExistingIds(ns)))
                        allOps == pState.ops \o dels
                    IN /\ pState' = [pState EXCEPT
                                !.planOrder = rest,
                                !.curNs = ns,
                                !.ops = allOps,
                                !.pos = 1,
                                !.pc = IF allOps = << >> THEN "call_p2" ELSE "flush_call_p1"]
                       /\ UNCHANGED << justPruned, lastPruneRootHead, lastPruneSawSubCall >>
               ELSE LET h == pState.heads[ns]
                        upd == IF h.parent # 0
                               THEN << [kind |-> "clear_parent", ns |-> ns, id |-> h.id] >>
                               ELSE << >>
                        older == { id \in ExistingIds(ns) : id < h.id }
                        dels == DelCpOps(ns, SetToSeqAsc(older))
                    IN /\ pState' = [pState EXCEPT
                                !.planOrder = rest,
                                !.ops = @ \o upd \o dels]
                       /\ UNCHANGED << justPruned, lastPruneRootHead, lastPruneSawSubCall >>
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justDeletedThread, lastDfrRuns >>

(* Mid-loop _BatchWriter flush while queuing in _keep_latest. *)
PruneFlushBuffered ==
    /\ pState.pc = "plan_next"
    /\ pState.ops # << >>
    /\ \E end \in 1..Len(pState.ops) :
        LET slice == SubSeq(pState.ops, 1, end)
        IN IF UpdateTargetsMissing(cp, slice)
           THEN /\ maintNotFound' = TRUE
                /\ pState' = PruneIdle
                /\ justPruned' = FALSE
                /\ lastPruneRootHead' = 0
                /\ lastPruneSawSubCall' = FALSE
                /\ UNCHANGED << cp, phantom, prunedNewerThanHead >>
           ELSE LET res == ApplyMaintSeq([cp |-> cp, phantom |-> phantom], slice)
                    badDel == \E i \in 1..Len(slice) :
                                slice[i].kind \in {"del_cp", "del_cp_atomic"}
                                /\ slice[i].ns \notin pState.calls
                                /\ pState.heads[slice[i].ns] # NONE
                                /\ slice[i].id >= pState.heads[slice[i].ns].id
                    rem == SubSeq(pState.ops, end + 1, Len(pState.ops))
                IN /\ cp' = res.cp
                   /\ phantom' = res.phantom
                   /\ prunedNewerThanHead' = (prunedNewerThanHead \/ badDel)
                   /\ pState' = [pState EXCEPT !.ops = rem, !.pos = 1]
                   /\ UNCHANGED << maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall >>
    /\ UNCHANGED << reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, pruneHitIncompleteHead, justDeletedThread, lastDfrRuns >>

PruneFlushCallPass1 ==
    /\ pState.pc = "flush_call_p1"
    /\ LET ops == pState.ops
           pos == pState.pos
       IN \E end \in pos..Len(ops) :
            LET slice == SubSeq(ops, pos, end)
            IN IF UpdateTargetsMissing(cp, slice)
               THEN /\ maintNotFound' = TRUE
                    /\ pState' = PruneIdle
                    /\ justPruned' = FALSE
                    /\ lastPruneRootHead' = 0
                    /\ lastPruneSawSubCall' = FALSE
                    /\ UNCHANGED << cp, phantom, prunedNewerThanHead >>
               ELSE LET res == ApplyMaintSeq([cp |-> cp, phantom |-> phantom], slice)
                        badDel == \E i \in 1..Len(slice) :
                                    slice[i].kind \in {"del_cp", "del_cp_atomic"}
                                    /\ slice[i].ns \notin pState.calls
                                    /\ pState.heads[slice[i].ns] # NONE
                                    /\ slice[i].id >= pState.heads[slice[i].ns].id
                    IN /\ cp' = res.cp
                       /\ phantom' = res.phantom
                       /\ prunedNewerThanHead' = (prunedNewerThanHead \/ badDel)
                       /\ maintNotFound' = maintNotFound
                       /\ UNCHANGED << justPruned, lastPruneRootHead, lastPruneSawSubCall >>
                       /\ pState' = [pState EXCEPT
                              !.pc = IF end = Len(ops) THEN "call_p2" ELSE "flush_call_p1",
                              !.ops = IF end = Len(ops) THEN << >> ELSE ops,
                              !.pos = IF end = Len(ops) THEN 1 ELSE end + 1]
    /\ UNCHANGED << reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, pruneHitIncompleteHead, justDeletedThread, lastDfrRuns >>

PruneCallPass2 ==
    /\ pState.pc = "call_p2"
    /\ LET ns == pState.curNs
           dels == DelCpOps(ns, SetToSeqAsc(ListedDocIds(ns)))
       IN pState' = [pState EXCEPT !.pc = "plan_next", !.curNs = NONE, !.ops = dels, !.pos = 1]
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

PruneFlushFinal ==
    /\ pState.pc = "flush_final"
    /\ LET ops == pState.ops
           pos == pState.pos
       IN \E end \in pos..Len(ops) :
            LET slice == SubSeq(ops, pos, end)
            IN IF UpdateTargetsMissing(cp, slice)
               THEN /\ maintNotFound' = TRUE
                    /\ pState' = PruneIdle
                    /\ justPruned' = FALSE
                    /\ lastPruneRootHead' = 0
                    /\ UNCHANGED << cp, phantom, prunedNewerThanHead >>
               ELSE LET res == ApplyMaintSeq([cp |-> cp, phantom |-> phantom], slice)
                        badDel == \E i \in 1..Len(slice) :
                                    slice[i].kind \in {"del_cp", "del_cp_atomic"}
                                    /\ slice[i].ns \notin pState.calls
                                    /\ pState.heads[slice[i].ns] # NONE
                                    /\ slice[i].id >= pState.heads[slice[i].ns].id
                    IN /\ cp' = res.cp
                       /\ phantom' = res.phantom
                       /\ prunedNewerThanHead' = (prunedNewerThanHead \/ badDel)
                       /\ pState' = IF end = Len(ops) THEN PruneIdle
                                    ELSE [pState EXCEPT !.pos = end + 1]
                       /\ justPruned' = IF end = Len(ops) THEN TRUE ELSE justPruned
                       /\ lastPruneRootHead' =
                              IF end = Len(ops) /\ pState.heads["root"] # NONE
                              THEN pState.heads["root"].id ELSE lastPruneRootHead
                       /\ lastPruneSawSubCall' =
                              IF end = Len(ops) /\ "sub_call" \in NS
                              THEN pState.heads["sub_call"] # NONE
                              ELSE IF end = Len(ops) THEN FALSE ELSE lastPruneSawSubCall
                       /\ maintNotFound' = maintNotFound
    /\ UNCHANGED << reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    dState, tState, pruneHitIncompleteHead, justDeletedThread, lastDfrRuns >>

PruneCrash ==
    /\ crashes < MaxCrashes
    /\ pState.pc \in {"plan_next", "flush_call_p1", "call_p2", "flush_final"}
    /\ crashes' = crashes + 1
    /\ pState' = PruneIdle
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, pRuns, dRuns, tRuns,
                    dState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

(* ------------------------------------------------------------------ *)
(* delete_for_runs(run_ids): deletes doomed checkpoints newest first  *)
(* ------------------------------------------------------------------ *)
DfrStart ==
    /\ dState.pc = "idle"
    /\ dRuns < MaxOpsPerActor
    /\ (AllowConcurrentMaint \/ ~MaintActive)
    /\ \E ns \in NS : ExistingIds(ns) # {}
    /\ \E target \in {{"r1"}, {"r2"}, {"r1", "r2"}} :
        /\ dRuns' = dRuns + 1
        /\ dState' = [DfrIdle EXCEPT !.pc = "query_runs", !.targetRuns = target, !.remRuns = target]
    /\ lastDfrRuns' = {}
    /\ justPruned' = FALSE
    /\ lastPruneRootHead' = 0
    /\ lastPruneSawSubCall' = FALSE
    /\ justDeletedThread' = FALSE
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, tRuns,
                    pState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound >>

DfrQueryRuns ==
    /\ dState.pc = "query_runs"
    /\ LET batch == IF SplitRunQueries
                    THEN { CHOOSE r \in dState.remRuns : TRUE }
                    ELSE dState.remRuns
           newDoomed == [ns \in NS |->
                            dState.doomed[ns] \cup
                            { id \in ExistingIds(ns) : cp[ns][id].runId \in batch }]
           left == dState.remRuns \ batch
       IN dState' = [dState EXCEPT
            !.remRuns = left,
            !.doomed = newDoomed,
            !.scanNs = IF left = {} THEN { ns \in NS : newDoomed[ns] # {} } ELSE {},
            !.pc = IF left = {} THEN "query_later" ELSE "query_runs"]
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

DfrQueryLater ==
    /\ dState.pc = "query_later"
    /\ IF dState.scanNs = {}
       THEN dState' = [dState EXCEPT !.pc = "check_delta"]
       ELSE LET ns == CHOOSE x \in dState.scanNs : TRUE
                doomed == dState.doomed[ns]
                later == { id \in ExistingIds(ns) : id > MinOf(doomed) /\ id \notin doomed }
                hitDelta == \E id \in later : cp[ns][id].deltaRebuild
                orph == { id \in later : cp[ns][id].parent \in doomed }
            IN dState' = [dState EXCEPT !.scanNs = @ \ {ns},
                                        !.blocked = (@ \/ hitDelta),
                                        !.orphaned = [@ EXCEPT ![ns] = orph]]
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

DfrCheckDelta ==
    /\ dState.pc = "check_delta"
    /\ IF dState.blocked
       THEN dState' = DfrIdle
       ELSE LET nsOrd == NsSeqLex({ ns \in NS : dState.doomed[ns] # {} })
                \* _RunDeletion.doomed is sorted newest first.
                opsFor(ns) == ClearParentOps(ns, SetToSeqAsc(dState.orphaned[ns]))
                              \o DelCpOps(ns, SetToSeqDesc(dState.doomed[ns]))
                RECURSIVE BuildAll(_)
                BuildAll(seq) == IF seq = << >> THEN << >>
                                 ELSE opsFor(Head(seq)) \o BuildAll(Tail(seq))
                allOps == BuildAll(nsOrd)
            IN dState' = IF allOps = << >> THEN DfrIdle
                         ELSE [dState EXCEPT !.pc = "flush", !.ops = allOps, !.pos = 1]
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

DfrFlush ==
    /\ dState.pc = "flush"
    /\ LET ops == dState.ops
           pos == dState.pos
       IN \E end \in pos..Len(ops) :
            LET slice == SubSeq(ops, pos, end)
            IN IF UpdateTargetsMissing(cp, slice)
               THEN /\ maintNotFound' = TRUE
                    /\ dState' = DfrIdle
                    /\ lastDfrRuns' = {}
                    /\ UNCHANGED << cp, phantom >>
               ELSE LET res == ApplyMaintSeq([cp |-> cp, phantom |-> phantom], slice)
                    IN /\ cp' = res.cp
                       /\ phantom' = res.phantom
                       /\ dState' = IF end = Len(ops) THEN DfrIdle
                                    ELSE [dState EXCEPT !.pos = end + 1]
                       /\ lastDfrRuns' = IF end = Len(ops) THEN dState.targetRuns ELSE lastDfrRuns
                       /\ maintNotFound' = maintNotFound
    /\ UNCHANGED << reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    justPruned, lastPruneRootHead, lastPruneSawSubCall, justDeletedThread >>

DfrCrash ==
    /\ crashes < MaxCrashes
    /\ dState.pc = "flush"
    /\ dState.pos > 1
    /\ crashes' = crashes + 1
    /\ dState' = DfrIdle
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, pRuns, dRuns, tRuns,
                    pState, tState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

(* ------------------------------------------------------------------ *)
(* delete_thread(t1)                                                  *)
(* ------------------------------------------------------------------ *)
DtStart ==
    /\ EnableDeleteThread
    /\ tState.pc = "idle"
    /\ tRuns < MaxOpsPerActor
    /\ (AllowConcurrentMaint \/ ~MaintActive)
    /\ ActiveNamespaces # {}
    /\ tRuns' = tRuns + 1
    /\ tState' = [DtIdle EXCEPT !.pc = "pick_ns", !.nsList = ActiveNamespaces]
    /\ justDeletedThread' = FALSE
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns,
                    pState, dState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    lastDfrRuns >>

DtPickNs ==
    /\ tState.pc = "pick_ns"
    /\ IF tState.nsList = {}
       THEN IF tState.ops = << >>
            THEN /\ tState' = DtIdle
                 /\ justDeletedThread' = TRUE
            ELSE /\ tState' = [tState EXCEPT !.pc = "flush_final", !.pos = 1]
                 /\ justDeletedThread' = justDeletedThread
       ELSE LET ns == CHOOSE x \in tState.nsList : TRUE
                ops == DelCpOps(ns, SetToSeqAsc(ExistingIds(ns)))
            IN /\ tState' = [tState EXCEPT !.nsList = @ \ {ns}, !.curNs = ns,
                                           !.ops = @ \o ops, !.pc = "flush_p1", !.pos = 1]
               /\ justDeletedThread' = justDeletedThread
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, dState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    lastDfrRuns >>

DtFlushP1 ==
    /\ tState.pc = "flush_p1"
    /\ IF tState.pos > Len(tState.ops)
       THEN /\ tState' = [tState EXCEPT !.pc = "scan_p2", !.ops = << >>, !.pos = 1]
            /\ UNCHANGED << cp, phantom >>
       ELSE \E end \in tState.pos..Len(tState.ops) :
              LET slice == SubSeq(tState.ops, tState.pos, end)
                  res == ApplyMaintSeq([cp |-> cp, phantom |-> phantom], slice)
              IN /\ cp' = res.cp
                 /\ phantom' = res.phantom
                 /\ tState' = [tState EXCEPT !.pc = IF end = Len(tState.ops) THEN "scan_p2" ELSE "flush_p1",
                                             !.ops = IF end = Len(tState.ops) THEN << >> ELSE @,
                                             !.pos = IF end = Len(tState.ops) THEN 1 ELSE end + 1]
    /\ UNCHANGED << reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, dState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

DtScanP2 ==
    /\ tState.pc = "scan_p2"
    /\ LET ops == DelCpOps(tState.curNs, SetToSeqAsc(ListedDocIds(tState.curNs)))
       IN tState' = [tState EXCEPT !.pc = "pick_ns", !.curNs = NONE, !.ops = ops]
    /\ UNCHANGED << cp, phantom, reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, dState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    justDeletedThread, lastDfrRuns >>

DtFlushFinal ==
    /\ tState.pc = "flush_final"
    /\ \E end \in tState.pos..Len(tState.ops) :
        LET slice == SubSeq(tState.ops, tState.pos, end)
            res == ApplyMaintSeq([cp |-> cp, phantom |-> phantom], slice)
        IN /\ cp' = res.cp
           /\ phantom' = res.phantom
           /\ tState' = IF end = Len(tState.ops) THEN DtIdle
                        ELSE [tState EXCEPT !.pos = end + 1]
           /\ justDeletedThread' = IF end = Len(tState.ops) THEN TRUE ELSE justDeletedThread
    /\ UNCHANGED << reqAnc, everCreated, crashes, pRuns, dRuns, tRuns,
                    pState, dState, prunedNewerThanHead, pruneHitIncompleteHead,
                    maintNotFound, justPruned, lastPruneRootHead, lastPruneSawSubCall,
                    lastDfrRuns >>

Terminal ==
    /\ ~MaintActive
    /\ ~\E ns \in NS : ENABLED PutCheckpoint(ns)
    /\ (~EnablePhantom \/ crashes = MaxCrashes \/ ~\E ns \in NS : everCreated[ns] = {} \/ MaxOf(everCreated[ns]) < MaxCpId)
    /\ (pRuns = MaxOpsPerActor \/ ActiveNamespaces = {})
    /\ (dRuns = MaxOpsPerActor \/ ~\E ns \in NS : ExistingIds(ns) # {})
    /\ (~EnableDeleteThread \/ tRuns = MaxOpsPerActor \/ ActiveNamespaces = {})
    /\ UNCHANGED vars

Next ==
    \/ \E ns \in NS : PutCheckpoint(ns) \/ PutPhantomCrash(ns)
    \/ PruneStart \/ PruneReadHead \/ PruneCheckDelta \/ PrunePlanNext
    \/ PruneFlushBuffered \/ PruneFlushCallPass1 \/ PruneCallPass2
    \/ PruneFlushFinal \/ PruneCrash
    \/ DfrStart \/ DfrQueryRuns \/ DfrQueryLater \/ DfrCheckDelta \/ DfrFlush \/ DfrCrash
    \/ DtStart \/ DtPickNs \/ DtFlushP1 \/ DtScanP2 \/ DtFlushFinal
    \/ Terminal

Spec == Init /\ [][Next]_vars

(* ------------------------------------------------------------------ *)
(* State constraints for targeted configs                             *)
(* ------------------------------------------------------------------ *)
PruneOnly == dRuns = 0 /\ tRuns = 0
DfrOnly == pRuns = 0 /\ tRuns = 0
DfrOnlyR1 == pRuns = 0 /\ tRuns = 0 /\ dState.targetRuns \in {{}, {"r1"}}
DtOnly == pRuns = 0 /\ dRuns = 0
NoSubPersist == everCreated["sub_persist"] = {}

StrictDelta ==
    \A ns \in NS, id \in CPIDS :
        (cp[ns][id] # NONE /\ \E x \in 1..(id - 1) : cp[ns][x] # NONE /\ cp[ns][x].deltaSnap) =>
            (cp[ns][id].deltaSnap \/ cp[ns][id].deltaRebuild)

MonotonicRuns ==
    \A ns \in NS, i \in CPIDS, j \in CPIDS :
        (i < j /\ cp[ns][i] # NONE /\ cp[ns][j] # NONE /\ cp[ns][i].runId = "r2") =>
            cp[ns][j].runId = "r2"

(* ------------------------------------------------------------------ *)
(* Invariants                                                         *)
(* ------------------------------------------------------------------ *)
NoDanglingParent ==
    \A ns \in NS, id \in CPIDS :
        cp[ns][id] # NONE /\ cp[ns][id].parent # 0 =>
            cp[ns][cp[ns][id].parent] # NONE

NoDanglingParentClean == (~MaintActive /\ crashes = 0) => NoDanglingParent
NoDanglingParentAfterCrash == ~MaintActive => NoDanglingParent
NoDanglingParentAfterDfrCrash == (~MaintActive /\ pRuns = 0) => NoDanglingParent
NoPruneHeadDanglingParent ==
    dRuns = 0 =>
        \A ns \in NS \ {"sub_call"} :
            ExistingIds(ns) # {} =>
                LET h == MaxOf(ExistingIds(ns))
                IN cp[ns][h].parent = 0 \/ cp[ns][cp[ns][h].parent] # NONE

NoMissingChunks ==
    \A ns \in NS, id \in CPIDS :
        cp[ns][id] # NONE => cp[ns][id].chunksPresent

NoDeltaLineageBroken ==
    \A ns \in NS, id \in CPIDS :
        cp[ns][id] # NONE /\ cp[ns][id].deltaRebuild =>
            \A anc \in reqAnc[ns][id] : cp[ns][anc] # NONE

NoDeltaLineageBrokenClean == (~MaintActive /\ crashes = 0) => NoDeltaLineageBroken
NoDeltaLineageBrokenAfterCrash == ~MaintActive => NoDeltaLineageBroken

NeverPruneNewerThanHead == ~prunedNewerThanHead
PruneNeverHitsIncompleteHead == ~pruneHitIncompleteHead
NoMaintNotFound == ~maintNotFound

(*
 * After a prune completes, no subgraph call that started from a root
 * checkpoint strictly older than the root head that prune read remains.
 *)
NoFinishedSubgraphCallAfterPrune ==
    (justPruned /\ ~MaintActive /\ lastPruneRootHead > 0 /\ ExistingIds("sub_call") # {}) =>
        LET sHead == MaxOf(ExistingIds("sub_call"))
        IN cp["sub_call"][sHead].rootParent >= lastPruneRootHead

NoFinishedSeenSubgraphCallAfterPrune ==
    lastPruneSawSubCall => NoFinishedSubgraphCallAfterPrune

NoSurvivingTargetRunAfterDfr ==
    (lastDfrRuns # {} /\ ~MaintActive /\ crashes = 0) =>
        \A ns \in NS, id \in CPIDS :
            cp[ns][id] # NONE => cp[ns][id].runId \notin lastDfrRuns

NoPhantomAfterPrune ==
    (justPruned /\ ~MaintActive /\ crashes <= 1 /\ ExistingIds("root") # {}) =>
        \A id \in CPIDS : id < MaxOf(ExistingIds("root")) => ~phantom["root"][id]

ThreadEmptyAfterDt ==
    (justDeletedThread /\ ~MaintActive /\ ~AllowConcurrentPut) =>
        \A ns \in NS : ListedDocIds(ns) = {}

=============================================================================
