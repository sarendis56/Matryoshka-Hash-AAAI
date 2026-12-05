from __future__ import annotations

import struct

import numpy as np

from mhr.search.leann import (analytic_mhr_pivots, faiss_pq_pivots, pruning_queries, pruning_strategy_parameters, write_diskann_pivots, write_simple_codes)


def test_pruning_strategy_matches_official_leann_parameters() -> None:
    assert pruning_strategy_parameters("global") == (False, 0.0)
    assert pruning_strategy_parameters("local") == (True, 0.0)
    assert pruning_strategy_parameters("proportional") == (False, 1.0)


def test_pruning_query_matches_loaded_codebook_dimension() -> None:
    floats = np.zeros((3, 768), dtype=np.float32)
    mhr = np.zeros((3, 256), dtype=np.float32)
    assert pruning_queries("pq_target", floats, mhr, 64) is floats
    assert pruning_queries("pq_source", floats, mhr, 64) is floats
    assert pruning_queries("mhr", floats, mhr, 64).shape == (3, 64)


def test_pivot_and_code_files_match_diskann_headers(tmp_path) -> None:
    pivots, offsets = analytic_mhr_pivots(64)
    pivot_path = tmp_path / "mhr_pivots.bin"
    code_path = tmp_path / "mhr_codes.bin"
    codes = np.arange(32, dtype=np.uint8).reshape(4, 8)
    write_diskann_pivots(pivot_path, pivots, offsets)
    write_simple_codes(code_path, codes)

    raw = pivot_path.read_bytes()
    rows, cols = struct.unpack_from("<ii", raw, 0)
    assert (rows, cols) == (4, 1)
    section_offsets = np.frombuffer(raw, dtype=np.uintp, count=4, offset=8)
    assert section_offsets[0] == 40
    assert section_offsets[-1] == len(raw)
    assert struct.unpack_from("<ii", raw, int(section_offsets[0])) == (256, 64)

    code_raw = code_path.read_bytes()
    assert struct.unpack_from("<II", code_raw, 0) == codes.shape
    np.testing.assert_array_equal(np.frombuffer(code_raw, dtype=np.uint8, offset=8), codes.ravel())


def test_faiss_pq_centroid_layout_is_chunk_major_to_row_major() -> None:
    centroids = np.arange(2 * 256 * 3, dtype=np.float32)
    pivots, offsets = faiss_pq_pivots(centroids, dim=6, chunks=2)
    source = centroids.reshape(2, 256, 3)
    np.testing.assert_array_equal(pivots[17, :3], source[0, 17])
    np.testing.assert_array_equal(pivots[17, 3:], source[1, 17])
    np.testing.assert_array_equal(offsets, np.array([0, 3, 6], dtype=np.uint32))
