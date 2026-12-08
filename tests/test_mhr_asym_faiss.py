from __future__ import annotations

import faiss  # type: ignore[import-untyped]
import numpy as np
import pytest

from mhr.search.indices import (IVFMHRIndex, build_mhr_asym_pq)


def _random_codes(
    *, n_docs: int = 4096, code_bits: int = 128, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, size=(n_docs, code_bits // 8), dtype=np.uint8)
    signs = np.unpackbits(packed, axis=1).astype(np.float32) * 2.0 - 1.0
    queries = rng.normal(size=(8, code_bits)).astype(np.float32)
    return packed, signs, queries


def test_fixed_sign_pq_exactly_matches_asymmetric_inner_product() -> None:
    packed, signs, queries = _random_codes()
    index, info = build_mhr_asym_pq(packed, 128)

    scores, indices = index.search(queries, 25)
    reference = queries @ signs.T
    expected = np.argsort(reference, axis=1)[:, -25:][:, ::-1]

    assert index.code_size == 16
    assert info.bytes_per_doc == 16.0
    assert info.total_index_bytes == packed.nbytes
    assert np.array_equal(indices, expected)
    assert np.allclose(scores, np.take_along_axis(reference, indices, axis=1), atol=1e-4)


def test_fixed_sign_pq_fastscan_preserves_code_size_and_ranking() -> None:
    faiss.omp_set_num_threads(1)
    packed, signs, queries = _random_codes()
    exact, _ = build_mhr_asym_pq(packed, 128)
    fast, info = build_mhr_asym_pq(packed, 128, fast_scan=True)

    _, exact_indices = exact.search(queries, 100)
    _, fast_indices = fast.search(queries, 100)
    overlap = np.mean(
        [
            len(set(exact_row) & set(fast_row)) / 100
            for exact_row, fast_row in zip(exact_indices, fast_indices, strict=True)
        ]
    )

    assert fast.code_size == 16
    assert info.bytes_per_doc == 16.0
    assert info.extra["fast_scan"] is True
    assert signs.shape == (4096, 128)
    assert overlap >= 0.9


def test_ivf_mhr_scans_codes_in_routed_lists_without_document_floats() -> None:
    quantizer = faiss.IndexFlatIP(2)
    quantizer.add(np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    d_float = np.asarray(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
        dtype=np.float32,
    )
    d_packed = np.asarray([[0xF0], [0x0F], [0xFF], [0x00]], dtype=np.uint8)
    index = IVFMHRIndex.build(quantizer, d_float, d_packed, 8)
    q_float = np.asarray([[1.0, 0.0]], dtype=np.float32)
    q_zb = np.asarray([[2.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0, -1.0]], dtype=np.float32)

    _, routed = index.search(q_float, q_zb, 4, nprobe=1)
    _, exhaustive = index.search(q_float, q_zb, 4, nprobe=2)
    signs = np.unpackbits(d_packed, axis=1).astype(np.float32) * 2.0 - 1.0
    expected = np.argsort(q_zb @ signs.T, axis=1)[:, ::-1]

    assert set(routed[0, :2]) == {0, 1}
    assert np.all(routed[0, 2:] == -1)
    assert np.array_equal(exhaustive, expected)
    assert not hasattr(index, "d_float")
    assert isinstance(index.scanner, faiss.IndexIVFPQ)
    assert index.scanner.by_residual is False


def test_ivf_mhr_matches_exact_scores_with_external_routing() -> None:
    rng = np.random.default_rng(19)
    n_docs = 512
    code_bits = 32
    nlist = 8
    d_float = rng.normal(size=(n_docs, 12)).astype(np.float32)
    coarse = faiss.IndexFlatIP(12)
    coarse.add(rng.normal(size=(nlist, 12)).astype(np.float32))
    packed = rng.integers(0, 256, size=(n_docs, code_bits // 8), dtype=np.uint8)
    q_float = rng.normal(size=(11, 12)).astype(np.float32)
    q_zb = rng.normal(size=(11, code_bits)).astype(np.float32)
    index = IVFMHRIndex.build(coarse, d_float, packed, code_bits)

    scores, ids = index.search(q_float, q_zb, 40, nprobe=nlist)
    signs = np.unpackbits(packed, axis=1).astype(np.float32) * 2.0 - 1.0
    reference = q_zb @ signs.T
    expected = np.argsort(reference, axis=1)[:, -40:][:, ::-1]

    assert np.array_equal(ids, expected)
    assert np.allclose(scores, np.take_along_axis(reference, ids, axis=1), atol=1e-4)


@pytest.mark.parametrize("implem", [None, 0, 15])
def test_ivf_mhr_reloads_and_searches_without_dummy_centroids(implem: int | None) -> None:
    packed, _, q_logits = _random_codes(n_docs=512, code_bits=256)
    rng = np.random.default_rng(31)
    docs = rng.normal(size=(len(packed), 12)).astype(np.float32)
    queries = rng.normal(size=(len(q_logits), 12)).astype(np.float32)
    router = faiss.IndexFlatIP(12)
    router.add(docs[:8].copy())
    index = IVFMHRIndex.build(
        router, docs, packed, 256, fast_scan=implem is not None, fast_scan_implem=implem or 0
    )
    if implem is not None:
        assert index.scanner.orig_invlists is None
    scores, ids = index.search(queries, q_logits, 10, nprobe=4)

    index.router = faiss.deserialize_index(faiss.serialize_index(index.router))
    index.scanner = faiss.deserialize_index(faiss.serialize_index(index.scanner))
    reloaded_scores, reloaded_ids = index.search(queries, q_logits, 10, nprobe=4)

    assert np.all(ids >= 0)
    np.testing.assert_array_equal(reloaded_ids, ids)
    np.testing.assert_array_equal(reloaded_scores, scores)
    assert index.scanner.quantizer.ntotal == 0


@pytest.mark.parametrize("code_bits", [0, 7, 127])
def test_fixed_sign_pq_rejects_invalid_width(code_bits: int) -> None:
    packed = np.zeros((4, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="positive multiple of 8"):
        build_mhr_asym_pq(packed, code_bits)
