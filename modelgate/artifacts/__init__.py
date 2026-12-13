"""Versioned artifact contracts. The only thing ModelGate modules share with each other.

Every module reads and writes these pydantic models (serialised as JSON/YAML). The models
double as the JSON Schema definitions: ``modelgate schema export`` writes them out.
"""

from .base import SCHEMA_VERSION, Artifact, ArtifactModel, StrictModel
from .dataset import (
    Checks,
    DatasetManifest,
    DedupeCheck,
    DuplicateExample,
    LabelInfo,
    LeakageCheck,
    LeakageExample,
    PIICheck,
    SourceFile,
    SourceInfo,
)
from .evalpack import (
    BiasCheck,
    CIWidthCheck,
    Contamination,
    ContaminationExample,
    EvalPack,
    GraderSpec,
    JudgeCalibration,
    Lint,
    MinNWarning,
    SaturationFlag,
    TaskSpec,
)
from .lens import (
    CandidateComparison,
    CandidateResults,
    DataProfile,
    Finding,
    MetricDiscrimination,
    MetricsReport,
    PerturbationInfo,
    Recommendation,
    SensitivityCell,
    SensitivityReport,
)
from .policy import (
    SYSTEM_METRICS,
    Caveat,
    GateDecision,
    InputRef,
    ParetoPoint,
    ParetoSpec,
    ParetoSummary,
    Policy,
    ReferenceLine,
    Rule,
    RunDecision,
    RunSummary,
    Signature,
    Verdict,
)
from .run import (
    Cost,
    GradedExample,
    GradedReport,
    Latency,
    MetricValue,
    ModelInfo,
    Prediction,
    Run,
    TaskResult,
    TrainingInfo,
)

# Name -> model, used by `modelgate schema export`.
SCHEMAS = {
    "dataset": DatasetManifest,
    "evalpack": EvalPack,
    "task": TaskSpec,
    "prediction": Prediction,
    "run": Run,
    "graded": GradedReport,
    "metrics": MetricsReport,
    "sensitivity": SensitivityReport,
    "policy": Policy,
    "release": GateDecision,
}

__all__ = [name for name in dir() if not name.startswith("_")]
