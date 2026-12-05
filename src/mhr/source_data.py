"""Shared source-data helpers for MHR experiment scripts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def dataset_dir(data_dir: str, dataset: str) -> Path:
    """Resolve an existing BEIR dataset directory."""
    path = Path(data_dir) / dataset
    if not path.exists():
        raise FileNotFoundError(f"BEIR dataset directory does not exist: {path}")
    return path


def document_text(row: dict[str, object]) -> str:
    """Join a BEIR document title and body using the project's convention."""
    title = str(row.get("title", "")).strip()
    text = str(row.get("text", "")).strip()
    if title and text:
        return f"{title}. {text}"
    return title or text


def iter_corpus(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(document_id, text)`` pairs from a BEIR corpus JSONL file."""
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "_id" not in row:
                raise ValueError(f"Invalid corpus row at {path}:{line_no}")
            yield str(row["_id"]), document_text(row)


def load_source_floats(
    path: str | Path,
    *,
    expected_rows: int | None = None,
    expected_dimension: int | None = None,
) -> np.ndarray:
    """Load and validate a two-dimensional source-fitting embedding array."""
    source_path = Path(path)
    values = np.load(source_path, allow_pickle=False)
    if not isinstance(values, np.ndarray):
        raise ValueError(f"Expected a NumPy array at {source_path}")
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D source array, got shape {values.shape}")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"Source array must be non-empty, got shape {values.shape}")
    if expected_rows is not None and values.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} source vectors, got shape {values.shape}")
    if expected_dimension is not None and values.shape[1] != expected_dimension:
        raise ValueError(
            f"Expected source dimension {expected_dimension}, got shape {values.shape}"
        )
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"Source array must be numeric, got dtype {values.dtype}")
    if not np.isfinite(values).all():
        raise ValueError(f"Source array contains non-finite values: {source_path}")
    return np.ascontiguousarray(values, dtype=np.float32)
