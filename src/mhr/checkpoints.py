"""Checkpoint resolution shared by evaluation and the experiment scripts."""

from __future__ import annotations

from pathlib import Path


def resolve_eval_checkpoint(output_dir: str | Path, override: str | Path | None = None) -> Path:
    """Return ``override`` if given, else ``<output_dir>/model_last.pt``. Never falls back."""
    path = Path(override) if override is not None else Path(output_dir) / "model_last.pt"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path
