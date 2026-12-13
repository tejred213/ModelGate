"""run.json - one model run. Written by Forge, results completed by Gate from Probe/Lens output.

Also defines the prediction-record format (predictions.jsonl) and Probe's graded.json,
because those are the evidence a run's results are computed from.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import Artifact, ArtifactModel


class MetricValue(ArtifactModel):
    value: float | None
    ci95: list[float] | None = None  # [low, high], bootstrap percentile interval


class TaskResult(ArtifactModel):
    task_id: str
    metrics: dict[str, MetricValue]
    n: int
    examples_ref: str | None = None  # per-example evidence (graded.json), enables paired stats
    source: str | None = None  # which tool produced these numbers


class ModelInfo(ArtifactModel):
    base: str
    adapter_path: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    backend: Literal["mock", "peft"] = "mock"


class Cost(ArtifactModel):
    train_usd: float = 0.0
    eval_usd: float = 0.0


class Latency(ArtifactModel):
    mean_ms: float | None = None
    p95_ms: float | None = None


class TrainingInfo(ArtifactModel):
    config_hash: str = ""
    dataset_ref: str | None = None
    dataset_sha256: str = ""
    steps: int = 0
    epochs: int = 0
    final_loss: float | None = None
    loss_curve_ref: str | None = None
    log_ref: str | None = None
    predictions_ref: str | None = None
    predict_split: str = "test"


class Run(Artifact):
    run_id: str
    created_at: str
    model: ModelInfo
    evalpack_ref: str | None = None
    evaluation_status: Literal["pending", "complete"] = "pending"
    results: list[TaskResult] = Field(default_factory=list)
    cost: Cost = Field(default_factory=Cost)
    latency: Latency = Field(default_factory=Latency)
    training: TrainingInfo | None = None
    evidence_ref: str | None = None


class Prediction(ArtifactModel):
    """One line of predictions.jsonl."""

    id: str
    task_id: str | None = None
    prediction: str | list[str] | None = None
    scores: dict[str, float] | None = None
    latency_ms: float | None = None
    run_id: str | None = None


class GradedExample(ArtifactModel):
    task_id: str
    id: str
    label: str | list[str] | None
    prediction: str | list[str] | None
    scores: dict[str, float] | None = None
    correct: bool
    judge_pass: bool | None = None
    stratum: str | None = None


class GradedReport(Artifact):
    """graded.json - Probe's grading of one prediction file against an evalpack."""

    created_at: str
    run_id: str
    evalpack_ref: str
    predictions_ref: str
    predictions_sha256: str
    results: list[TaskResult]
    examples: list[GradedExample] = Field(default_factory=list)
    grader_agreement: dict[str, float] = Field(default_factory=dict)
    missing: dict[str, int] = Field(default_factory=dict)
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)
    latency: Latency | None = None
    bootstrap: dict[str, int] = Field(default_factory=dict)
