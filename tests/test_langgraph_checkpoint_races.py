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

"""Two savers storing the same thing at once, in every order of their calls.

Each saver runs in a thread of its own that stops before every Firestore call.
The test lets one thread at a time make its next call, looks at what a reader
gets after each call, and repeats the scenario until every order in which the
calls of the two savers can interleave has been tried.

The storage limits are lowered for these tests, so that a value of a few
kilobytes takes several commits, as a value of tens of megabytes really does.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast
from unittest.mock import patch

import pytest
from fake_firestore import FakeAsyncClient, FakeClient, FakeFirestore
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata
from langgraph.checkpoint.serde.types import ERROR

from langchain_google_firestore import (
    FirestoreCheckpointSaver,
    langgraph_checkpoint_utils,
)

_TIMEOUT_SECONDS = 30.0
# (the thread that went, as an index into those waiting; how many were waiting)
_Pick = Tuple[int, int]


def _config(checkpoint_id: Optional[str] = None) -> RunnableConfig:
    configurable: Dict[str, Any] = {"thread_id": "t1", "checkpoint_ns": ""}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _checkpoint(cp_id: str, values: Dict[str, Any]) -> Checkpoint:
    return {
        "v": 1,
        "id": cp_id,
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": values,
        "channel_versions": {name: 1 for name in values},
        "versions_seen": {},
        "updated_channels": None,
    }


def _metadata(**extra: Any) -> CheckpointMetadata:
    metadata: Dict[str, Any] = {"source": "loop", "step": 0, "parents": {}}
    metadata.update(extra)
    return metadata  # type: ignore[return-value]


class _Turns:
    """Runs callables in threads that take turns at their Firestore calls.

    `order` says which of the threads waiting for a turn goes next, as an index
    into them; where it ends, the first one goes. `taken` records every pick
    with the number of threads that could have gone, which is what
    `_every_order` needs to find the orders not tried yet.
    """

    def __init__(self, store: FakeFirestore, order: Sequence[int]) -> None:
        self._store = store
        self._order = list(order)
        self._changed = threading.Condition()
        self._thread = threading.local()
        self._waiting: List[int] = []
        self._busy = 0
        self._turn: Optional[int] = None
        self._stopped = False
        self.taken: List[_Pick] = []
        self.errors: List[BaseException] = []

    def _before_rpc(self) -> None:
        number = getattr(self._thread, "number", None)
        if number is None:
            return  # a call made by the test itself
        with self._changed:
            self._waiting.append(number)
            self._busy -= 1
            self._changed.notify_all()
            self._changed.wait_for(
                lambda: self._turn == number or self._stopped, _TIMEOUT_SECONDS
            )
            if self._turn != number:
                raise RuntimeError("stopped while waiting for a turn")
            self._turn = None

    def _work(self, number: int, call: Callable[[], None]) -> None:
        self._thread.number = number
        try:
            call()
        except BaseException as exc:
            self.errors.append(exc)
        finally:
            with self._changed:
                self._busy -= 1
                self._changed.notify_all()

    def run(
        self, calls: Sequence[Callable[[], None]], after_each_call: Callable[[], None]
    ) -> None:
        """Run `calls` to the end, with `after_each_call` between their turns."""
        self._store.before_rpc_hook = self._before_rpc
        self._busy = len(calls)
        threads = [
            threading.Thread(target=self._work, args=(number, call), daemon=True)
            for number, call in enumerate(calls)
        ]
        for thread in threads:
            thread.start()
        try:
            with self._changed:
                while True:
                    # Every thread is at its next call, or has finished.
                    assert self._changed.wait_for(
                        lambda: self._busy == 0, _TIMEOUT_SECONDS
                    )
                    after_each_call()
                    if not self._waiting:
                        return
                    self._waiting.sort()
                    step = len(self.taken)
                    pick = self._order[step] if step < len(self._order) else 0
                    self.taken.append((pick, len(self._waiting)))
                    self._turn = self._waiting.pop(pick)
                    self._busy += 1
                    self._changed.notify_all()
        finally:
            with self._changed:
                self._stopped = True
                self._changed.notify_all()
            for thread in threads:
                thread.join(_TIMEOUT_SECONDS)
            self._store.before_rpc_hook = None


def _every_order(scenario: Callable[[Sequence[int]], List[_Pick]]) -> int:
    """Run a scenario under every order of turns, and count the runs.

    A scenario takes an order and returns the picks `_Turns` made under it. The
    next order repeats those picks up to the last one that had another choice,
    and takes that choice instead.
    """
    order: List[int] = []
    runs = 0
    while True:
        taken = scenario(order)
        runs += 1
        while taken and taken[-1][0] + 1 == taken[-1][1]:
            taken.pop()
        if not taken:
            return runs
        order = [pick for pick, _ in taken[:-1]] + [taken[-1][0] + 1]


class _Race:
    """A store with one checkpoint, a reader, and savers that write to it."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.store = FakeFirestore()
        self.reader = FirestoreCheckpointSaver(
            client=FakeClient(self.store)  # type: ignore[arg-type]
        )
        self.stored = self.reader.put(_config(), _checkpoint("cp-1", {}), {}, {})

    def call(self, method: str, *args: Any) -> None:
        """Call a method of a new saver, through the API under test."""
        if self.mode == "sync":
            saver = FirestoreCheckpointSaver(
                client=FakeClient(self.store)  # type: ignore[arg-type]
            )
            getattr(saver, method)(*args)
        else:
            saver = FirestoreCheckpointSaver(
                async_client=FakeAsyncClient(self.store)  # type: ignore[arg-type]
            )
            asyncio.run(getattr(saver, f"a{method}")(*args))

    def pending_values(self) -> List[Any]:
        loaded = self.reader.get_tuple(self.stored)
        assert loaded is not None
        return [value for _, _, value in loaded.pending_writes or []]

    def run(
        self,
        order: Sequence[int],
        calls: Sequence[Callable[[], None]],
        after_each_call: Callable[[], None],
    ) -> List[_Pick]:
        turns = _Turns(self.store, order)
        turns.run(calls, after_each_call)
        assert turns.errors == []
        # What the slower writer left behind goes away with the thread.
        self.reader.delete_thread("t1")
        assert not self.store.docs
        return turns.taken


@pytest.fixture(params=["sync", "async"])
def mode(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(params=["different values", "the same value"])
def values(request: pytest.FixtureRequest) -> Tuple[bytes, bytes]:
    """What the two savers store.

    Under the lowered limits each value is four chunks, which go out in two
    commits, followed by a third commit for the document that names them.
    """
    first = b"a" * 4_000
    return (first, b"b" * 4_000 if request.param == "different values" else first)


@pytest.fixture(autouse=True)
def lowered_limits() -> Iterator[None]:
    with (
        patch.object(langgraph_checkpoint_utils, "_MAX_INLINE_BYTES", 2_000),
        patch.object(langgraph_checkpoint_utils, "_CHUNK_BYTES", 1_000),
        patch.object(langgraph_checkpoint_utils, "WRITE_BATCH_SIZE", 2),
    ):
        yield


def test_two_writers_of_a_pending_write_keep_the_first_whole_value(
    mode: str, values: Tuple[bytes, bytes]
) -> None:
    def scenario(order: Sequence[int]) -> List[_Pick]:
        race = _Race(mode)
        seen: List[bytes] = []

        def check() -> None:
            seen.extend(race.pending_values())
            # Never a mix of the two values, and never replaced once stored.
            assert set(seen) <= set(values)
            assert len(set(seen)) <= 1

        calls = [
            lambda value=value: race.call(
                "put_writes", race.stored, [("blob", value)], "task-1"
            )
            for value in values
        ]
        taken = race.run(order, calls, check)
        assert seen
        return taken

    # Each writer makes at least three calls, which alone gives 20 orders.
    assert _every_order(scenario) >= 20


def test_two_writers_of_a_replaced_write_leave_one_whole_value(
    mode: str, values: Tuple[bytes, bytes]
) -> None:
    def scenario(order: Sequence[int]) -> List[_Pick]:
        race = _Race(mode)
        seen: List[bytes] = []

        def check() -> None:
            seen.extend(race.pending_values())
            # Either value may be the last one stored, but never a mix of them.
            assert set(seen) <= set(values)

        calls = [
            lambda value=value: race.call(
                "put_writes", race.stored, [(ERROR, value)], "task-1"
            )
            for value in values
        ]
        taken = race.run(order, calls, check)
        assert seen
        return taken

    assert _every_order(scenario) >= 20


def test_two_puts_of_one_checkpoint_leave_one_whole_checkpoint(
    mode: str, values: Tuple[bytes, bytes]
) -> None:
    def scenario(order: Sequence[int]) -> List[_Pick]:
        race = _Race(mode)
        seen: List[bytes] = []

        def check() -> None:
            loaded = race.reader.get_tuple(_config("cp-2"))
            if loaded is None:
                return
            # The payload and the metadata are those of one writer.
            writer = cast(Dict[str, int], loaded.metadata)["writer"]
            assert loaded.checkpoint["channel_values"]["blob"] == values[writer]
            seen.append(values[writer])

        calls = [
            lambda writer=writer, value=value: race.call(
                "put",
                _config(),
                _checkpoint("cp-2", {"blob": value}),
                _metadata(writer=writer),
                {},
            )
            for writer, value in enumerate(values)
        ]
        taken = race.run(order, calls, check)
        assert seen
        return taken

    assert _every_order(scenario) >= 20
