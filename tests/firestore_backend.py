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

"""Firestore clients for the tests that run against Firestore itself.

The project comes from the default credentials, or from GOOGLE_CLOUD_PROJECT.
The database is the default one unless LANGCHAIN_FIRESTORE_TEST_DATABASE names
another. The variable is specific to these tests so that a database name left
in the environment by another tool is never picked up by accident.
"""

from __future__ import annotations

import os
from typing import Any

import google.auth
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import firestore  # type: ignore

DATABASE_ENV = "LANGCHAIN_FIRESTORE_TEST_DATABASE"


def backend_available() -> bool:
    """Whether there is an emulator, or credentials that name a project."""
    if os.environ.get("FIRESTORE_EMULATOR_HOST"):
        return True
    try:
        _, project = google.auth.default()
    except DefaultCredentialsError:
        return False
    return bool(project)


def sync_client() -> Any:
    return firestore.Client(database=os.environ.get(DATABASE_ENV) or None)


def async_client() -> Any:
    return firestore.AsyncClient(database=os.environ.get(DATABASE_ENV) or None)
