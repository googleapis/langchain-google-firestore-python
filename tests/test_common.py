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

"""Tests for the user agent helpers that every integration in the package uses."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent import futures
from typing import Any, List

import grpc  # type: ignore[import-untyped]
import pytest
from fake_firestore import FakeAsyncClient, FakeClient
from google.api_core.exceptions import GoogleAPICallError
from google.cloud import firestore  # type: ignore

from langchain_google_firestore.common import (
    async_client_with_user_agent,
    client_with_user_agent,
)

_USER_AGENT = "langchain-google-firestore-python:test/0.0.0"


class _ApiClientHeaders(grpc.GenericRpcHandler):
    """Records the `x-goog-api-client` header of every call, and serves none."""

    def __init__(self) -> None:
        self.seen: List[str] = []

    def service(self, handler_call_details: Any) -> None:
        metadata = dict(handler_call_details.invocation_metadata)
        self.seen.append(metadata.get("x-goog-api-client", ""))
        return None  # the call ends as UNIMPLEMENTED


@pytest.fixture
def headers(monkeypatch: pytest.MonkeyPatch) -> Iterator[_ApiClientHeaders]:
    """A local gRPC server that the Firestore clients made in a test call."""
    recorded = _ApiClientHeaders()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1), handlers=[recorded])
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    monkeypatch.setenv("FIRESTORE_EMULATOR_HOST", f"127.0.0.1:{port}")
    # A proxy configured in the environment is not for a local server.
    monkeypatch.setenv("no_grpc_proxy", "127.0.0.1")
    yield recorded
    server.stop(None)


def test_only_the_tagged_clients_send_the_user_agent(
    headers: _ApiClientHeaders,
) -> None:
    # The server knows no method, so every call fails, and at once: without
    # `retry` a connection problem is not retried either.
    def call(client: Any) -> None:
        with pytest.raises(GoogleAPICallError):
            client.collection("c").document("d").get(retry=None, timeout=10)

    async def acall(client: Any) -> None:
        with pytest.raises(GoogleAPICallError):
            await client.collection("c").document("d").get(retry=None, timeout=10)

    # Clients made before and after the tagged ones, with no ClientInfo of
    # their own: they share the SDK's default one.
    earlier = firestore.Client()
    given = client_with_user_agent(_USER_AGENT, firestore.Client())
    created = client_with_user_agent(_USER_AGENT)
    later = firestore.Client()
    for client in (earlier, given, created, later):
        call(client)
    asyncio.run(acall(async_client_with_user_agent(_USER_AGENT)))
    asyncio.run(acall(firestore.AsyncClient()))

    plain = headers.seen[0]
    tagged = f"{_USER_AGENT} {plain}"
    # Tagging adds the user agent in front of what the SDK reports about
    # itself, and only for the clients that were tagged.
    assert _USER_AGENT not in plain
    assert headers.seen == [plain, tagged, tagged, plain, tagged, plain]


def test_user_agent_is_added_once_and_before_an_existing_one() -> None:
    sync_client = FakeClient(user_agent="")
    client_with_user_agent("ua-a", sync_client)  # type: ignore[arg-type]
    assert sync_client._client_info.user_agent == "ua-a"
    client_with_user_agent("ua-b", sync_client)  # type: ignore[arg-type]
    client_with_user_agent("ua-b", sync_client)  # type: ignore[arg-type]
    assert sync_client._client_info.user_agent == "ua-b ua-a"

    async_client = FakeAsyncClient(user_agent="")
    async_client_with_user_agent("ua-a", async_client)  # type: ignore[arg-type]
    assert async_client._client_info.user_agent == "ua-a"
    async_client_with_user_agent("ua-b", async_client)  # type: ignore[arg-type]
    async_client_with_user_agent("ua-b", async_client)  # type: ignore[arg-type]
    assert async_client._client_info.user_agent == "ua-b ua-a"
