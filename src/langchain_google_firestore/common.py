# Copyright 2024 Google LLC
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

import copy
from typing import Any, Optional

from google.cloud import firestore  # type: ignore


def _with_user_agent(user_agent: str, client: Any, client_class: Any) -> Any:
    """Add `user_agent` to a client, creating a default client if none is given.

    The client gets a ClientInfo of its own, so the user agent does not appear
    on other Firestore clients in the process. google-cloud-firestore sends a
    client's ClientInfo from release 2.34.3 on, and reads it when the client
    makes its first call: a client that has already made a call keeps the user
    agent it had.
    """
    if not client:
        client = client_class()
    client_agent = client._client_info.user_agent
    if client_agent and user_agent in client_agent:
        return client
    client_info = copy.copy(client._client_info)
    client_info.user_agent = " ".join(filter(None, [user_agent, client_agent]))
    client._client_info = client_info
    return client


def client_with_user_agent(
    user_agent: str, client: Optional[firestore.Client] = None
) -> firestore.Client:
    return _with_user_agent(user_agent, client, firestore.Client)


def async_client_with_user_agent(
    user_agent: str, client: Optional[firestore.AsyncClient] = None
) -> firestore.AsyncClient:
    return _with_user_agent(user_agent, client, firestore.AsyncClient)
