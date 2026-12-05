"""Utilities for using MHR codes in LEANN's PQ-pruning file format.

LEANN's HNSW backend consumes DiskANN-style PQ pivots plus one byte-sized
centroid ID per chunk. An MHR byte is already an ID for one of the 256 sign
patterns in an eight-bit chunk, so no target-side fitting is required.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def pruning_strategy_parameters(strategy: str) -> tuple[bool, float]:
    if strategy == "global":
        return False, 0.0
    if strategy == "local":
        return True, 0.0
    if strategy == "proportional":
        return False, 1.0
    raise ValueError(f"unknown pruning strategy: {strategy}")


def pruning_queries(
    method: str,
    float_queries: np.ndarray,
    mhr_queries: np.ndarray,
    bits: int,
) -> np.ndarray:
    if method in {"pq_source", "pq_target"}:
        return float_queries
    if method == "mhr":
        return mhr_queries[:, :bits]
    raise ValueError(f"unknown method: {method}")


def analytic_mhr_pivots(bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed 256-row sign table and eight-bit chunk offsets."""
    if bits <= 0 or bits % 8:
        raise ValueError("bits must be a positive multiple of 8")
    byte_ids = np.arange(256, dtype=np.uint16)[:, None]
    shifts = np.arange(7, -1, -1, dtype=np.uint16)[None, :]
    signs = (((byte_ids >> shifts) & 1).astype(np.float32) * 2.0) - 1.0
    pivots = np.tile(signs, (1, bits // 8))
    offsets = np.arange(0, bits + 1, 8, dtype=np.uint32)
    return np.ascontiguousarray(pivots), offsets


def faiss_pq_pivots(
    centroids: np.ndarray,
    *,
    dim: int,
    chunks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert FAISS ProductQuantizer centroids to DiskANN's pivot layout."""
    if dim <= 0 or chunks <= 0 or dim % chunks:
        raise ValueError("dim must be positive and divisible by chunks")
    subdim = dim // chunks
    expected = chunks * 256 * subdim
    flat = np.asarray(centroids, dtype=np.float32).reshape(-1)
    if flat.size != expected:
        raise ValueError(f"expected {expected} centroid values, found {flat.size}")
    by_chunk = flat.reshape(chunks, 256, subdim)
    pivots = by_chunk.transpose(1, 0, 2).reshape(256, dim)
    offsets = np.arange(0, dim + 1, subdim, dtype=np.uint32)
    return np.ascontiguousarray(pivots), offsets


def write_diskann_pivots(
    path: str | Path,
    pivots: np.ndarray,
    chunk_offsets: np.ndarray,
    *,
    centroid: np.ndarray | None = None,
) -> None:
    """Write the four-section pivot file read by LEANN's PQPrunerDataLoader."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pivot_array = np.ascontiguousarray(pivots, dtype=np.float32)
    if pivot_array.ndim != 2 or pivot_array.shape[0] != 256:
        raise ValueError("pivots must have shape (256, dim)")
    dim = pivot_array.shape[1]
    offsets_array = np.ascontiguousarray(chunk_offsets, dtype=np.uint32)
    if (
        offsets_array.ndim != 1
        or offsets_array.size < 2
        or offsets_array[0] != 0
        or offsets_array[-1] != dim
        or np.any(offsets_array[1:] <= offsets_array[:-1])
    ):
        raise ValueError("chunk_offsets must be strictly increasing from 0 to dim")
    center = (
        np.zeros(dim, dtype=np.float32)
        if centroid is None
        else np.ascontiguousarray(centroid, dtype=np.float32)
    )
    if center.shape != (dim,):
        raise ValueError(f"centroid must have shape ({dim},)")

    metadata_bytes = 8 + (4 * struct.calcsize("N"))
    pivot_bytes = 8 + pivot_array.nbytes
    centroid_bytes = 8 + center.nbytes
    offset_bytes = 8 + offsets_array.nbytes
    section_offsets = np.asarray(
        [
            metadata_bytes,
            metadata_bytes + pivot_bytes,
            metadata_bytes + pivot_bytes + centroid_bytes,
            metadata_bytes + pivot_bytes + centroid_bytes + offset_bytes,
        ],
        dtype=np.uintp,
    )

    with output.open("wb") as handle:
        handle.write(struct.pack("<ii", 4, 1))
        handle.write(section_offsets.tobytes(order="C"))
        handle.write(struct.pack("<ii", 256, dim))
        handle.write(pivot_array.tobytes(order="C"))
        handle.write(struct.pack("<ii", dim, 1))
        handle.write(center.tobytes(order="C"))
        handle.write(struct.pack("<ii", offsets_array.size, 1))
        handle.write(offsets_array.tobytes(order="C"))


def write_simple_codes(path: str | Path, codes: np.ndarray) -> None:
    """Write uint8 codes using DiskANN's two-uint32 matrix header."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    code_array = np.ascontiguousarray(codes, dtype=np.uint8)
    if code_array.ndim != 2 or not code_array.size:
        raise ValueError("codes must be a non-empty two-dimensional array")
    if code_array.shape[0] >= 2**32 or code_array.shape[1] >= 2**32:
        raise ValueError("code matrix dimensions exceed the uint32 file format")
    with output.open("wb") as handle:
        handle.write(struct.pack("<II", *code_array.shape))
        handle.write(code_array.tobytes(order="C"))


