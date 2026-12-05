"""Small protocol helpers for RaBitQ benchmarks."""

from __future__ import annotations


def rabitq_code_bytes(dim: int) -> int:
    """Persisted 1-bit RaBitQ bytes: packed signs plus two fp32 factors."""
    if dim <= 0:
        raise ValueError("RaBitQ dimension must be positive")
    return (dim + 7) // 8 + 8
