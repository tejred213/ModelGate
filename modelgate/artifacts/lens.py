"""metrics.json (Lens recommend) and sensitivity.json (Lens analyze)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import Artifact, ArtifactModel
from .run import MetricValue, TaskResult


class DataProfile(ArtifactModel):
    task_type: str
    n: int
    n_classes: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    majority_label: str | None = None
    majority_share: float | None = None
    minority_label: str | None = None
    min_class_count: int | None = None
    has_scores: bool = False
    has_predictions: bool = False
    label_cardinality: float | None = None  # mean labels per example (multilabel)
    strata: dict[str, int] = Field(default_factory=dict)


class Recommendation(ArtifactModel):
    metric: str
    role: Literal["primary", "secondary", "avoid", "report"]
    rule: str
    rationale: str
    pitfall: str
    value: MetricValue | None = None


class MetricsReport(Artifact):
    """metrics.json - which metrics to trust for one task, and why."""

    created_at: str
    task_id: str
    task_type: str
    profile: DataProfile
    primary: str
    recommendations: list[Recommendation]
    rules_fired: list[str]
    caveats: list[str] = Field(default_factory=list)
    bootstrap: dict[str, int] = Field(default_factory=dict)


class PerturbationInfo(ArtifactModel):
    name: str
    kind: str
    description: str
    params: dict[str, Any] = Field(default_factory=dict)
    n_affected: int = 0


class SensitivityCell(ArtifactModel):
    metric: str
    perturbation: str
    base: float | None
    perturbed: float | None
    delta: float | None
    delta_ci95: list[float] | None = None
    snr: float | None = None  # |delta| / half-width of the base metric's 95% CI
    detectable: bool = False


class MetricDiscrimination(ArtifactModel):
    metric: str
    detected: int
    total: int
    mean_snr: float
    blind_to: list[str] = Field(default_factory=list)


class Finding(ArtifactModel):
    kind: str
    perturbation: str
    blind: list[str]
    sensitive: list[str]
    message: str


class CandidateResults(ArtifactModel):
    run_id: str
    predictions_ref: str
    results: list[TaskResult]


class CandidateComparison(ArtifactModel):
    metric: str
    a: str
    b: str
    delta: float | None
    delta_ci95: list[float] | None
    separable: bool


class SensitivityReport(Artifact):
    """sensitivity.json - metric x perturbation deltas, plus cross-candidate separability."""

    created_at: str
    evalpack_ref: str
    task_id: str
    reference_run: str
    n: int
    detect_threshold: float = 1.0
    bootstrap: dict[str, int] = Field(default_factory=dict)
    metrics: list[str]
    base_metrics: dict[str, MetricValue]
    perturbations: list[PerturbationInfo]
    matrix: list[SensitivityCell]
    metric_summary: list[MetricDiscrimination]
    findings: list[Finding] = Field(default_factory=list)
    candidates: list[CandidateResults] = Field(default_factory=list)
    comparisons: list[CandidateComparison] = Field(default_factory=list)
    conclusion: list[str] = Field(default_factory=list)
