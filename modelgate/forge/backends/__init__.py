"""Training backends. ``mock`` is pure Python; ``peft`` is imported lazily on demand."""

from __future__ import annotations

from collections.abc import Callable

from .base import BackendUnavailable, TrainInputs, TrainOutput

Backend = Callable[[TrainInputs], TrainOutput]


def get_backend(name: str) -> Backend:
    if name == "mock":
        from .mock import train

        return train
    if name == "peft":
        from .peft_backend import _import_stack, train

        _import_stack()  # fail fast with an actionable message if the extra is missing
        return train
    raise ValueError(f"unknown backend {name!r}; expected 'mock' or 'peft'")


__all__ = ["BackendUnavailable", "TrainInputs", "TrainOutput", "get_backend"]
