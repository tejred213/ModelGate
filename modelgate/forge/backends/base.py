"""The contract every training backend implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import TrainConfig


class BackendUnavailable(RuntimeError):
    """The backend's optional dependencies are not installed."""


@dataclass
class TrainInputs:
    config: TrainConfig
    config_hash: str
    dataset_sha256: str
    labels: list[str]
    id_field: str
    text_field: str
    label_field: str
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    predict: list[dict[str, Any]]
    run_id: str
    run_dir: Path


@dataclass
class TrainOutput:
    steps: int
    steps_per_epoch: int
    loss_points: list[dict[str, Any]]
    val_points: list[dict[str, Any]]
    log_lines: list[str]
    predictions: list[dict[str, Any]]
    train_usd: float
    eval_usd: float
    adapter_files: list[str] = field(default_factory=list)  # written under run_dir/adapter
    summary: dict[str, Any] = field(default_factory=dict)
