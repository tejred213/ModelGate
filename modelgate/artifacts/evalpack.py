"""evalpack.json - evaluation suite produced by Probe, plus the task spec it is built from."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import Artifact, ArtifactModel, StrictModel

TaskType = Literal["classification", "ordinal", "multilabel", "generation"]


class GraderSpec(StrictModel):
    type: Literal["exact", "llm_judge"]
    rubric: str | None = None
    # Judge implementation: "stub" (offline deterministic) or "package.module:ClassName".
    judge: str = "stub"
    params: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(StrictModel):
    """One evaluation task. Authored as YAML; embedded verbatim in evalpack.json."""

    id: str
    type: TaskType = "classification"
    input_field: str = "text"
    label_field: str = "label"
    split: str = "test"
    graders: list[GraderSpec] = Field(default_factory=lambda: [GraderSpec(type="exact")])
    metrics: list[str] = Field(default_factory=lambda: ["accuracy"])
    labels: list[str] | None = None  # class set; for ordinal tasks, ordered low -> high
    positive_label: str | None = None  # class treated as "positive" for PR-AUC
    stratum_field: str | None = None  # record field used for per-stratum analysis
    description: str = ""


class BiasCheck(ArtifactModel):
    value: float
    threshold: float
    flagged: bool
    detail: dict[str, Any] = Field(default_factory=dict)


class JudgeCalibration(ArtifactModel):
    agreement: float | None = None
    cohen_kappa: float | None = None
    n: int = 0
    bias_checks: dict[str, BiasCheck] = Field(default_factory=dict)
    judge: str = ""
    task_id: str | None = None
    flagged: bool = False
    notes: list[str] = Field(default_factory=list)


class SaturationFlag(ArtifactModel):
    task_id: str
    metric: str
    threshold: float
    values: dict[str, float]


class MinNWarning(ArtifactModel):
    task_id: str
    scope: str  # "task" or "class:<label>"
    n: int
    min_n: int


class CIWidthCheck(ArtifactModel):
    task_id: str
    metric: str
    width: float
    max_width: float
    flagged: bool
    method: str


class Lint(ArtifactModel):
    saturation: list[SaturationFlag] = Field(default_factory=list)
    label_noise_est: float | None = None
    label_noise_method: str = "unavailable"
    redundancy: float = 0.0
    min_n_warning: list[MinNWarning] = Field(default_factory=list)
    ci_width: list[CIWidthCheck] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class ContaminationExample(ArtifactModel):
    eval_id: str
    train_id: str
    overlap: float
    snippet: str


class Contamination(ArtifactModel):
    overlap_ratio: float
    examples: list[ContaminationExample] = Field(default_factory=list)
    n_eval: int = 0
    n_contaminated: int = 0
    ngram_n: int = 8
    threshold: float = 0.5


class EvalPack(Artifact):
    created_at: str = ""
    dataset_ref: str
    dataset_sha256: str = ""
    tasks: list[TaskSpec]
    judge_calibration: JudgeCalibration | None = None
    lint: Lint = Field(default_factory=Lint)
    contamination: Contamination = Field(default_factory=lambda: Contamination(overlap_ratio=0.0))
    params: dict[str, Any] = Field(default_factory=dict)
