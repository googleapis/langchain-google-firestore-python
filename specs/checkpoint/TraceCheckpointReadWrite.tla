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
--------------------- MODULE TraceCheckpointReadWrite ---------------------
(*
 * Trace-validation wrapper for CheckpointReadWrite.tla.
 * TraceData is generated in a temporary directory by specs/validate_traces.py
 * from real FirestoreCheckpointSaver executions against FakeFirestore.
 *)
EXTENDS CheckpointReadWrite, TraceData

VARIABLE l

traceVars == << l, vars >>

TraceInit == Init /\ l = 1

Step(ev) ==
    LET e == RawTrace(NONE)[l]
    IN /\ e.event = ev
       /\ l' = l + 1

MatchPutStart ==
    /\ Step("put_start")
    /\ PutStart(RawTrace(NONE)[l].actor)
    /\ LET ops == putState'[RawTrace(NONE)[l].actor].ops
           isChunked == \E i \in 1..Len(ops) : ops[i].kind = "set_chunk"
       IN isChunked = RawTrace(NONE)[l].chunked

MatchPutFlush ==
    /\ Step("put_flush")
    /\ PutFlushBatch(RawTrace(NONE)[l].actor)
    /\ db' = RawTrace(NONE)[l].db

MatchPWStart ==
    /\ Step("pw_start")
    /\ PWStart(RawTrace(NONE)[l].actor)
    /\ LET es == pwState'[RawTrace(NONE)[l].actor].entries
           e == RawTrace(NONE)[l]
       IN /\ Len(es) = e.entryLen
          /\ es[1].key = e.firstKey
          /\ es[Len(es)].key = e.lastKey
          /\ HasChunkedOnce(es) = e.chunkedOnce

MatchPWPrecheck ==
    /\ Step("pw_precheck")
    /\ PWPrecheck(RawTrace(NONE)[l].actor)

MatchPWFlush ==
    /\ Step("pw_flush")
    /\ PWFlushBatch(RawTrace(NONE)[l].actor)
    /\ db' = RawTrace(NONE)[l].db
    /\ (RawTrace(NONE)[l].rejected => pwState'[RawTrace(NONE)[l].actor].pc = "recheck")
    /\ (~RawTrace(NONE)[l].rejected => pwState'[RawTrace(NONE)[l].actor].pc \in {"flush", "done"})

MatchPWRecheck ==
    /\ Step("pw_recheck")
    /\ PWRecheck(RawTrace(NONE)[l].actor)

MatchReaderReadCp ==
    /\ Step("reader_read_cp")
    /\ ReaderReadCp
    /\ rState'.snap = RawTrace(NONE)[l].snap

MatchReaderFetchCpChunks ==
    /\ Step("reader_fetch_cp_chunks")
    /\ ReaderFetchCpChunks
    /\ readError' = RawTrace(NONE)[l].readError

MatchReaderStreamWrites ==
    /\ Step("reader_stream_writes")
    /\ ReaderStreamWrites

MatchReaderFetchWriteChunks ==
    /\ Step("reader_fetch_write_chunks")
    /\ ReaderFetchWriteChunks
    /\ readError' = RawTrace(NONE)[l].readError

MatchListScanMeta ==
    /\ Step("list_scan_meta")
    /\ ListScanMeta
    /\ lState'.wantedMeta = RawTrace(NONE)[l].wantedMeta

MatchListBatchGet ==
    /\ Step("list_batch_get")
    /\ ListBatchGet
    /\ listYielded' = RawTrace(NONE)[l].listYielded

MatchCopyReadCp ==
    /\ Step("copy_read_cp")
    /\ CopyReadCp

MatchCopyReadWrites ==
    /\ Step("copy_read_writes")
    /\ CopyReadWrites

MatchCopyReadChunks ==
    /\ Step("copy_read_chunks")
    /\ CopyReadChunks

MatchCopyFlush ==
    /\ Step("copy_flush")
    /\ CopyFlushBatch
    /\ db' = RawTrace(NONE)[l].db

MatchDeleteListChunks ==
    /\ Step("delete_list_chunks")
    /\ DeleteListChunks

MatchDeleteListWrites ==
    /\ Step("delete_list_writes")
    /\ DeleteListWrites

MatchDeleteFlush ==
    /\ Step("delete_flush")
    /\ DeleteFlushBatch
    /\ db' = RawTrace(NONE)[l].db

TraceNext ==
    /\ l <= Len(RawTrace(NONE))
    /\ \/ MatchPutStart
       \/ MatchPutFlush
       \/ MatchPWStart
       \/ MatchPWPrecheck
       \/ MatchPWFlush
       \/ MatchPWRecheck
       \/ MatchReaderReadCp
       \/ MatchReaderFetchCpChunks
       \/ MatchReaderStreamWrites
       \/ MatchReaderFetchWriteChunks
       \/ MatchListScanMeta
       \/ MatchListBatchGet
       \/ MatchCopyReadCp
       \/ MatchCopyReadWrites
       \/ MatchCopyReadChunks
       \/ MatchCopyFlush
       \/ MatchDeleteListChunks
       \/ MatchDeleteListWrites
       \/ MatchDeleteFlush

TraceDone == l > Len(RawTrace(NONE)) /\ UNCHANGED traceVars

TraceSpec == TraceInit /\ [][TraceNext \/ TraceDone]_traceVars /\ WF_traceVars(TraceNext)

TraceMatched == <>(l > Len(RawTrace(NONE)))

=============================================================================
