# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run TLC on the TLA+ specifications in this directory."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple, Optional, Sequence

SPECS_DIR = pathlib.Path(__file__).resolve().parent
STATES_RE = re.compile(r"(\d+) states generated, (\d+) distinct states found")


class Check(NamedTuple):
    """One TLC invocation."""

    spec: str
    cfg: str
    expected_violation: Optional[str] = None
    timeout_seconds: int = 300


CHECKS: Sequence[Check] = (
    # Checkpointer: read/write/copy/delete
    Check("checkpoint/CheckpointReadWrite.tla", "checkpoint/RW_Core.cfg"),
    Check("checkpoint/CheckpointReadWrite.tla", "checkpoint/RW_Copy.cfg"),
    Check("checkpoint/CheckpointReadWrite.tla", "checkpoint/RW_DeleteAtomic.cfg"),
    Check(
        "checkpoint/CheckpointReadWrite.tla",
        "checkpoint/RW_WitnessSplitDelete.cfg",
        expected_violation="SourceCpChunksComplete",
    ),
    Check(
        "checkpoint/CheckpointReadWrite.tla",
        "checkpoint/RW_WitnessConcurrentDeletePut.cfg",
        expected_violation="SourceCpChunksComplete",
    ),
    # Checkpointer: prune / delete_for_runs / delete_thread
    Check("checkpoint/LifecycleOps.tla", "checkpoint/LC_SequentialRoot.cfg"),
    Check("checkpoint/LifecycleOps.tla", "checkpoint/LC_SequentialSubgraph.cfg"),
    Check("checkpoint/LifecycleOps.tla", "checkpoint/LC_PruneConcurrentPut.cfg"),
    Check("checkpoint/LifecycleOps.tla", "checkpoint/LC_DeleteThread.cfg"),
    Check(
        "checkpoint/LifecycleOps.tla",
        "checkpoint/LC_WitnessDfrConcurrentPut.cfg",
        expected_violation="NoDanglingParentClean",
    ),
    Check(
        "checkpoint/LifecycleOps.tla",
        "checkpoint/LC_WitnessSplitDelete.cfg",
        expected_violation="PruneNeverHitsIncompleteHead",
    ),
    Check(
        "checkpoint/LifecycleOps.tla",
        "checkpoint/LC_WitnessPruneCrashOrder.cfg",
        expected_violation="NoDanglingParentAfterCrash",
    ),
    # Store: vectors and semantic search
    Check("store/FirestoreStoreVectors.tla", "store/Vec_SingleCommit.cfg"),
    Check("store/FirestoreStoreVectors.tla", "store/Vec_Search.cfg"),
    Check(
        "store/FirestoreStoreVectors.tla",
        "store/Vec_WitnessSplitBatch.cfg",
        expected_violation="InvCrashSafeVectorCompleteness",
    ),
    Check(
        "store/FirestoreStoreVectors.tla",
        "store/Vec_WitnessOrphanVectors.cfg",
        expected_violation="InvQuiescentNoOrphanVectors",
    ),
    # Store: TTL, refresh_on_read, and sweep_ttl
    Check("store/FirestoreStoreTTL.tla", "store/TTL_Core.cfg"),
    Check("store/FirestoreStoreTTL.tla", "store/TTL_Aligned.cfg"),
    Check("store/FirestoreStoreTTL.tla", "store/TTL_ConcurrentReaders.cfg"),
    Check("store/FirestoreStoreTTL.tla", "store/TTL_SweepPaging.cfg"),
    Check("store/FirestoreStoreTTL.tla", "store/TTL_Unindexed.cfg"),
)


def run_check(jar: pathlib.Path, check: Check, workers: str) -> tuple[bool, str]:
    """Run one TLC check and return (passed, summary)."""
    spec_path = SPECS_DIR / check.spec
    cfg_path = SPECS_DIR / check.cfg
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tlc_meta_") as meta_dir:
        command = [
            "java",
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-cleanup",
            "-nowarning",
            "-noGenerateSpecTE",
            "-workers",
            workers,
            "-metadir",
            meta_dir,
            "-config",
            cfg_path.name,
            spec_path.name,
        ]
        try:
            result = subprocess.run(
                command,
                cwd=spec_path.parent,
                capture_output=True,
                text=True,
                timeout=check.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT after {check.timeout_seconds}s"
    elapsed = time.monotonic() - start
    output = result.stdout + "\n" + result.stderr
    match = STATES_RE.search(output)
    states = f"{match.group(2)} distinct ({match.group(1)} gen)" if match else "?"

    if check.expected_violation is None:
        if result.returncode == 0 and "Error:" not in output:
            return True, f"PASS  {elapsed:5.1f}s  {states}"
        lines = output.strip().splitlines()
        errors = [line for line in lines if line.startswith("Error:")][:5]
        tail = "\n".join(lines[-25:])
        head = "\n".join(errors) + ("\n...\n" if errors else "")
        return False, f"FAIL (rc={result.returncode})  {elapsed:5.1f}s\n{head}{tail}"

    marker = f"Invariant {check.expected_violation} is violated."
    if result.returncode == 12 and marker in output:
        return True, f"WITN  {elapsed:5.1f}s  {states}  ({check.expected_violation})"
    tail = "\n".join(output.strip().splitlines()[-30:])
    return (
        False,
        f"FAIL expected rc=12 with {marker!r}, got rc={result.returncode}  "
        f"{elapsed:5.1f}s\n{tail}",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jar",
        default=os.environ.get("TLC_JAR", ""),
        help="Path to tla2tools.jar (or set TLC_JAR).",
    )
    parser.add_argument(
        "--workers",
        default="auto",
        help="Value passed to TLC -workers (default: auto).",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Only run checks whose config path contains this substring.",
    )
    args = parser.parse_args(argv)
    if not args.jar:
        print("Pass --jar /path/to/tla2tools.jar or set TLC_JAR.", file=sys.stderr)
        return 2
    jar = pathlib.Path(args.jar).resolve()
    if not jar.is_file():
        print(f"TLC jar not found: {jar}", file=sys.stderr)
        return 2

    selected = [c for c in CHECKS if args.filter in c.cfg]
    if not selected:
        print(f"No checks matched filter {args.filter!r}.", file=sys.stderr)
        return 2

    failed = 0
    for check in selected:
        ok, summary = run_check(jar, check, args.workers)
        print(f"{check.cfg:42s} {summary}", flush=True)
        if not ok:
            failed += 1
    print(f"\n{len(selected) - failed}/{len(selected)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
