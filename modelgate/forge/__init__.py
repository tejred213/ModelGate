"""Forge - one-command reproducible fine-tuning.

Config in, checkpoint plus a complete run record out. The default ``mock`` backend simulates
training deterministically (offline, no GPU); ``peft`` wraps transformers + peft for real
LoRA runs. Standalone: reads dataset.json + a YAML config; writes runs/<run_id>/.
"""

from .backends import BackendUnavailable, get_backend
from .config import LoraSettings, TrainConfig, load_config
from .runner import train_run

__all__ = [
    "BackendUnavailable",
    "LoraSettings",
    "TrainConfig",
    "get_backend",
    "load_config",
    "train_run",
]
