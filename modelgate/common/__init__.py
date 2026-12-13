"""Shared kernel: deterministic IO, RNG, text overlap, metrics and bootstrap.

This package holds *primitives* only - no module-specific logic - so every ModelGate module
(curator, probe, lens, forge, gate) can depend on it without depending on each other.
"""
