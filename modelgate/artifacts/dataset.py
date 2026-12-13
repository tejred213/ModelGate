"""dataset.json - dataset manifest produced by Curator."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from .base import Artifact, ArtifactModel


class SourceFile(ArtifactModel):
    path: str
    sha256: str
    n_records: int
    pinned_split: str | None = None


class SourceInfo(ArtifactModel):
    path: str
    sha256: str
    n_records: int = 0
    files: list[SourceFile] = Field(default_factory=list)


class DuplicateExample(ArtifactModel):
    removed_id: str
    kept_id: str
    kind: str  # "exact" | "near"
    similarity: float


class DedupeCheck(ArtifactModel):
    exact_duplicates: int
    near_duplicates: int
    removed: int
    near_threshold: float = 0.8
    method: str = "sha256(normalized text) + char-5-shingle Jaccard"
    examples: list[DuplicateExample] = Field(default_factory=list)


class PIICheck(ArtifactModel):
    emails: int
    phones: int
    names: int
    redacted: bool
    records_affected: int = 0


class LeakageExample(ArtifactModel):
    eval_id: str
    eval_split: str
    train_id: str
    train_split: str
    method: str  # "exact" | "ngram"
    containment: float


class LeakageCheck(ArtifactModel):
    eval_examples_in_train: int
    method: str = "exact|ngram"
    removed: int
    by_method: dict[str, int] = Field(default_factory=dict)
    ngram_n: int = 8
    containment_threshold: float = 0.5
    examples: list[LeakageExample] = Field(default_factory=list)


class Checks(ArtifactModel):
    dedupe: DedupeCheck
    pii: PIICheck
    leakage: LeakageCheck


class LabelInfo(ArtifactModel):
    field: str | None = "label"
    distribution: dict[str, float] = Field(default_factory=dict)
    strata: dict[str, Any] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    by_split: dict[str, dict[str, int]] = Field(default_factory=dict)


class DatasetManifest(Artifact):
    created_at: str
    source: SourceInfo
    records_path: str = "records.jsonl"
    records_sha256: str = ""
    id_field: str = "id"
    text_field: str = "text"
    split_field: str = "split"
    splits: dict[str, int]
    checks: Checks
    labels: LabelInfo
    seed: int = 0
    params: dict[str, Any] = Field(default_factory=dict)
