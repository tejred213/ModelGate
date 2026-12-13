"""policy.yaml (Gate input) and release.json (Gate output)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .base import Artifact, ArtifactModel, StrictModel
from .run import TaskResult

# Run-level metrics read from run.json's cost/latency blocks rather than task results.
SYSTEM_METRICS = {
    "p95_latency_ms": ("latency", "p95_ms"),
    "mean_latency_ms": ("latency", "mean_ms"),
    "train_usd": ("cost", "train_usd"),
    "eval_usd": ("cost", "eval_usd"),
    "total_usd": ("cost", "total_usd"),
}


class Rule(StrictModel):
    metric: str
    task: str | None = None  # glob over task ids; defaults to "*" for quality metrics
    min: float | None = None
    max: float | None = None
    relative_to: Literal["baseline"] | None = None
    min_delta: float | None = None
    max_delta: float | None = None
    id: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Rule:
        if self.relative_to is None:
            if self.min_delta is not None or self.max_delta is not None:
                raise ValueError(f"rule on {self.metric!r}: min_delta/max_delta need relative_to")
            if self.min is None and self.max is None:
                raise ValueError(f"rule on {self.metric!r} needs `min` or `max`")
        else:
            if self.min_delta is None and self.max_delta is None:
                raise ValueError(f"relative rule on {self.metric!r} needs min_delta or max_delta")
        return self

    @property
    def is_system(self) -> bool:
        return self.metric in SYSTEM_METRICS


class ParetoSpec(StrictModel):
    x: str = "total_usd"  # cost axis: any system metric
    y: str | None = None  # quality axis; defaults to the first quality rule's metric
    task: str | None = None  # task whose quality is plotted; defaults to the first task


class Policy(StrictModel):
    version: int = 1
    baseline: str | None = None
    rules: list[Rule]
    pareto: ParetoSpec = Field(default_factory=ParetoSpec)
    select: Literal["knee", "best_quality", "cheapest"] = "knee"


Status = Literal["pass", "fail", "inconclusive"]


class Verdict(ArtifactModel):
    rule_id: str
    metric: str
    task: str | None
    observed: float | None
    ci95: list[float] | None = None
    threshold: str
    status: Status
    reason: str
    baseline_value: float | None = None
    delta: float | None = None
    delta_ci95: list[float] | None = None
    ci_method: str | None = None


class RunSummary(ArtifactModel):
    """What the report shows about a run (everything rendering needs, nothing it re-reads)."""

    run_id: str
    run_ref: str
    base_model: str | None = None
    total_usd: float | None = None
    p95_latency_ms: float | None = None
    results: list[TaskResult] = Field(default_factory=list)
    evidence: str | None = None  # where the results came from


class RunDecision(RunSummary):
    status: Status
    verdicts: list[Verdict]


class ParetoPoint(ArtifactModel):
    run_id: str
    x: float | None
    y: float | None
    y_ci95: list[float] | None = None
    dominated: bool = False
    frontier: bool = False
    knee: bool = False
    released: bool = False
    is_baseline: bool = False
    status: str = ""


class ReferenceLine(ArtifactModel):
    axis: Literal["x", "y"]
    value: float
    label: str


class ParetoSummary(ArtifactModel):
    x_metric: str
    y_metric: str
    task: str | None
    points: list[ParetoPoint]
    knee: str | None = None
    frontier: list[str] = Field(default_factory=list)
    x_scale: Literal["linear", "log"] = "linear"
    y_higher_is_better: bool = True
    references: list[ReferenceLine] = Field(default_factory=list)


class Caveat(ArtifactModel):
    source: str
    severity: Literal["info", "warn"]
    message: str


class InputRef(ArtifactModel):
    role: str
    path: str
    sha256: str


class Signature(ArtifactModel):
    alg: str  # "hmac-sha256" (keyed) or "sha256" (integrity digest only)
    value: str
    key_id: str | None = None
    signed_payload: str = "canonical JSON of release.json without the `signature` field"


class GateDecision(Artifact):
    """release.json - the machine-readable gate decision (embedded in release.html)."""

    created_at: str
    policy_ref: str
    status: Status
    exit_code: int
    released: str | None
    selection: str
    runs: list[RunDecision]
    baseline: RunSummary | None = None
    policy: dict = Field(default_factory=dict)
    pareto: ParetoSummary | None = None
    caveats: list[Caveat] = Field(default_factory=list)
    inputs: list[InputRef] = Field(default_factory=list)
    signature: Signature | None = None
