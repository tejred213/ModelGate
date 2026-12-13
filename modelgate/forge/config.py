"""Training configuration (YAML) and its content hash."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from ..artifacts import StrictModel
from ..common.io import canonical_dumps, load_yaml, sha256_text


class LoraSettings(StrictModel):
    rank: int = Field(8, ge=1, le=1024)
    alpha: int = 16
    dropout: float = Field(0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])


class TrainConfig(StrictModel):
    """Everything that determines a training run. Unknown keys are rejected."""

    base_model: str
    backend: Literal["mock", "peft"] = "mock"
    lora: LoraSettings = Field(default_factory=LoraSettings)
    lr: float = Field(2e-4, gt=0)
    epochs: int = Field(3, ge=1)
    batch_size: int = Field(16, ge=1)
    seed: int = 0
    max_seq_len: int = Field(256, ge=8)
    warmup_ratio: float = Field(0.05, ge=0.0, lt=1.0)
    predict_split: str = "test"
    text_field: str | None = None  # defaults to the dataset manifest's text_field
    label_field: str | None = None  # defaults to the dataset manifest's label field
    gpu_usd_per_hour: float | None = None  # peft backend: price wall-clock time
    notes: str = ""

    def config_hash(self) -> str:
        """Content hash of the config (notes excluded: they do not change training)."""
        payload = self.model_dump(mode="json", exclude={"notes"})
        return sha256_text(canonical_dumps(payload))[:16]


def load_config(path: str | Path) -> TrainConfig:
    return TrainConfig.model_validate(load_yaml(path))
