"""Base classes shared by every ModelGate artifact.

Two flavours:

* ``ArtifactModel`` - machine-written JSON. Unknown fields are *kept* so an older reader
  can pass through fields added by a newer writer (contracts may grow, never shrink).
* ``StrictModel`` - human-written YAML (task specs, policies, train configs). Unknown
  fields are *rejected* so a typo like ``min_detla`` fails loudly instead of being ignored.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "1.0"


class ArtifactModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Artifact(ArtifactModel):
    """Top-level artifact: always carries ``schema_version``."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
