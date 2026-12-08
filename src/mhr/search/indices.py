"""Index builders and per-query search wrappers for the efficiency benchmark.

Each builder returns a ``(index_object, BuildInfo)`` pair.  The ``index_object``
is whatever is needed by the matching ``search_*`` helper below it.  This keeps
the timing harness trivially simple: the caller just calls ``search_fn()`` in a
loop and knows nothing about the index internals.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import faiss  # type: ignore[import-untyped]
import numpy as np


# ---------------------------------------------------------------------------
# Metadata returned from every builder
# ---------------------------------------------------------------------------


@dataclass
class BuildInfo:
    name: str
    description: str
    bytes_per_doc: float  # theoretical / measured
    total_index_bytes: int
    build_time_s: float
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _faiss_index_bytes(idx: Any) -> int:
    return len(faiss.serialize_index(idx))


# ---------------------------------------------------------------------------
# Float-based index builders
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Binary index builders
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-query search helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Asymmetric scan (continuous query . sign(doc), 1-bit corpus)
# ---------------------------------------------------------------------------
#
# The corpus is the SAME packed binary code as the Hamming index (code_bits/8
# bytes/doc -- iso-storage). Only the SCAN differs: instead of XOR+popcount
# (sign(q).sign(d)), the query keeps full precision and we score q_zb . sign(d).
# This recovers most of the binarisation quality gap (query-side quantisation is
# undone) at NO extra storage -- but it is not a Hamming kernel, so it is slower.
# Two implementations bracket the realistic cost:
#
#   asym_lut  -- ADC-style. Per query, build a [code_bits/8, 256] table of the
#                partial dot product for every byte value, then score each doc
#                with code_bits/8 table lookups + adds, reading the PACKED bits
#                directly (true iso-storage). This is the fast, deployable asym.
#   asym_matmul -- unpack the corpus to +-1 once (code_bits bytes/doc in RAM,
#                8x the stored size) and run a BLAS GEMV q_zb @ d_pm1.T. Heavier
#                memory, but routes through an optimised kernel.
#
# sign(d) in {-1,+1}; score = 2*sum_{set bits} q_zb - sum(q_zb). The -sum(q_zb)
# term is doc-independent and does not affect the top-k ranking, so the LUT only
# accumulates the set-bit partial sums.


@dataclass
class AsymIndex:
    d_packed: np.ndarray  # [N, code_bits/8] uint8 -- the stored 1-bit corpus
    code_bits: int
    d_pm1: np.ndarray | None  # [N, code_bits] int8 in {-1,+1} for the matmul path
    bits256: np.ndarray  # [256, 8] uint8, MSB-first unpack of 0..255 (LUT builder)


def asym_lut_scores(idx: AsymIndex, q_zb: np.ndarray) -> np.ndarray:
    """Set-bit partial-sum scores for one continuous query against all docs.

    Builds the per-byte LUT then gathers + sums over the packed corpus. Ranking
    is by ``sum_{set bits} q_zb`` (the dropped -sum(q_zb) term is doc-constant)."""
    nbytes = idx.code_bits // 8
    q = q_zb[: idx.code_bits].astype(np.float32).reshape(nbytes, 8)
    # LUT[p, v] = sum_k q[p,k] * bit_k(v)  (MSB-first to match np.packbits)
    lut = idx.bits256.astype(np.float32) @ q.T  # [256, nbytes]
    lut = np.ascontiguousarray(lut.T)  # [nbytes, 256]
    # scores[n] = sum_p LUT[p, d_packed[n, p]]
    cols = np.arange(nbytes)
    return lut[cols, idx.d_packed].sum(axis=1)  # [N]


def _fixed_sign_pq_centroids(group_bits: int, n_subquantizers: int) -> np.ndarray:
    """Return the analytic PQ codebook for packed sign vectors.

    Each subquantizer covers ``group_bits`` independent MHR sign bits and has
    one centroid for every possible bit pattern.  With inner-product search,
    the resulting PQ ADC score is exactly ``q_zb @ sign(d_zb)`` before any
    optional FastScan LUT quantization.
    """
    if group_bits not in {4, 8}:
        raise ValueError(f"group_bits must be 4 or 8, got {group_bits}")
    n_centroids = 1 << group_bits
    byte_values = np.arange(n_centroids, dtype=np.uint8)[:, None]
    patterns = np.unpackbits(byte_values, axis=1)[:, -group_bits:]
    signs = patterns.astype(np.float32) * 2.0 - 1.0
    return np.tile(signs[None, :, :], (n_subquantizers, 1, 1))


def build_mhr_asym_pq(
    d_hash_packed: np.ndarray,
    code_bits: int,
    *,
    fast_scan: bool = False,
    fast_scan_block_size: int = 32,
) -> tuple[Any, BuildInfo]:
    """Build a FAISS PQ scanner for ``q_zb @ sign(document)``.

    This is an analytic, zero-shot mapping rather than a learned PQ fit.  The
    document database remains the original packed MHR code at
    ``code_bits / 8`` bytes per document.

    Exact mode groups eight sign bits into a 256-way subquantizer.  Its ADC
    lookup table is mathematically identical to :func:`asym_lut_scores`, but
    the scan runs in FAISS's native PQ kernel.

    FastScan mode groups four sign bits into a 16-way subquantizer and invokes
    ``IndexPQFastScan``.  It preserves the same code size, but FAISS quantizes
    the query lookup table, so callers must quality-check it against exact
    mode.
    """
    if code_bits <= 0 or code_bits % 8 != 0:
        raise ValueError(f"code_bits must be a positive multiple of 8, got {code_bits}")
    if d_hash_packed.ndim != 2 or d_hash_packed.shape[1] * 8 < code_bits:
        raise ValueError("d_hash_packed must be a 2-D array with at least code_bits / 8 columns")

    nbytes = code_bits // 8
    packed = np.ascontiguousarray(d_hash_packed[:, :nbytes], dtype=np.uint8)
    t0 = time.perf_counter()

    if not fast_scan:
        n_subquantizers = code_bits // 8
        idx = faiss.IndexPQ(
            code_bits,
            n_subquantizers,
            8,
            faiss.METRIC_INNER_PRODUCT,
        )
        centroids = _fixed_sign_pq_centroids(8, n_subquantizers)
        faiss.copy_array_to_vector(centroids.ravel(), idx.pq.centroids)
        idx.pq.is_trained = True
        idx.is_trained = True
        # The analytic centroid numbering matches np.packbits byte values, so
        # no document-side float expansion or code assignment is necessary.
        idx.add_sa_codes(packed)
        name = "mhr_asym_fixed_pq"
        description = f"MHR Asym fixed-codebook PQ ({code_bits}-bit, exact ADC)"
    else:
        n_subquantizers = code_bits // 4
        base = faiss.IndexPQ(
            code_bits,
            n_subquantizers,
            4,
            faiss.METRIC_INNER_PRODUCT,
        )
        centroids = _fixed_sign_pq_centroids(4, n_subquantizers)
        faiss.copy_array_to_vector(centroids.ravel(), base.pq.centroids)
        base.pq.is_trained = True
        base.is_trained = True
        # FAISS stores the first 4-bit subquantizer in the low nibble, whereas
        # np.packbits stores the first four MHR bits in the high nibble.
        fast_codes = np.ascontiguousarray((packed >> 4) | (packed << 4), dtype=np.uint8)
        base.add_sa_codes(fast_codes)
        idx = faiss.IndexPQFastScan(base, fast_scan_block_size)
        name = "mhr_asym_fixed_pq_fastscan"
        description = f"MHR Asym fixed-codebook PQ FastScan ({code_bits}-bit, LUT-quantized)"

    build_s = time.perf_counter() - t0
    return idx, BuildInfo(
        name=name,
        description=description,
        bytes_per_doc=float(nbytes),
        total_index_bytes=int(packed.nbytes),
        build_time_s=build_s,
        extra={
            "code_bits": code_bits,
            "fast_scan": fast_scan,
            "fast_scan_block_size": fast_scan_block_size if fast_scan else None,
            "analytic_codebook": True,
        },
    )


@dataclass
class IVFMHRIndex:
    """FAISS-native inverted-file index whose postings store only MHR codes.

    Routing and fine scoring intentionally use different spaces.  Full document
    embeddings are used once during :meth:`build` to assign each document with a
    source-trained coarse quantizer, then discarded.  Query floats select coarse
    cells, while ``IndexIVFPQ.search_preassigned`` scans the selected postings
    in C++ with an analytic sign-pattern codebook and continuous MHR query
    logits.  No target PQ codebook or document float is retained.
    """

    router: Any
    scanner: Any
    code_bits: int
    list_sizes: np.ndarray

    @classmethod
    def build(
        cls,
        quantizer: Any,
        d_float: np.ndarray,
        d_packed: np.ndarray,
        code_bits: int,
        *,
        fast_scan: bool = False,
        fast_scan_implem: int = 0,
    ) -> IVFMHRIndex:
        if code_bits <= 0 or code_bits % 8 != 0:
            raise ValueError(f"code_bits must be a positive multiple of 8, got {code_bits}")
        if d_float.ndim != 2 or d_packed.ndim != 2 or len(d_float) != len(d_packed):
            raise ValueError("d_float and d_packed must be aligned 2-D document arrays")
        nbytes = code_bits // 8
        if d_packed.shape[1] < nbytes:
            raise ValueError("d_packed has fewer columns than code_bits / 8")

        router = faiss.clone_index(quantizer)
        if router.ntotal <= 0:
            raise ValueError("coarse quantizer must contain trained centroids")
        d_f32 = np.ascontiguousarray(d_float, dtype=np.float32)
        _, labels = router.search(d_f32, 1)
        list_ids = np.asarray(labels[:, 0], dtype=np.int64)
        if np.any(list_ids < 0):
            raise ValueError("coarse quantizer failed to assign one or more documents")

        order = np.argsort(list_ids, kind="stable").astype(np.int64, copy=False)
        counts = np.bincount(list_ids, minlength=router.ntotal).astype(np.int64, copy=False)
        offsets = np.empty(router.ntotal + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        codes = np.ascontiguousarray(d_packed[order, :nbytes], dtype=np.uint8)
        group_bits = 4 if fast_scan else 8
        if fast_scan:  # FAISS keeps the first 4-bit subquantizer in the low nibble (see build_mhr_asym_pq)
            codes = np.ascontiguousarray((codes >> 4) | (codes << 4), dtype=np.uint8)

        # The external router supplies list IDs, so FAISS only needs an empty quantizer here.
        scanner_quantizer = faiss.IndexFlatIP(code_bits)
        scanner = faiss.IndexIVFPQ(
            scanner_quantizer,
            code_bits,
            router.ntotal,
            code_bits // group_bits,
            group_bits,
            faiss.METRIC_INNER_PRODUCT,
        )
        centroids = _fixed_sign_pq_centroids(group_bits, code_bits // group_bits)
        faiss.copy_array_to_vector(centroids.ravel(), scanner.pq.centroids)
        scanner.pq.is_trained = True
        scanner.is_trained = True
        scanner.by_residual = False

        for list_no in range(router.ntotal):
            start = int(offsets[list_no])
            end = int(offsets[list_no + 1])
            if start == end:
                continue
            ids = np.ascontiguousarray(order[start:end], dtype=np.int64)
            list_codes = np.ascontiguousarray(codes[start:end], dtype=np.uint8)
            scanner.invlists.add_entries(
                list_no,
                end - start,
                faiss.swig_ptr(ids),
                faiss.swig_ptr(list_codes),
            )
        scanner.ntotal = len(order)
        if fast_scan:
            fast = faiss.IndexIVFPQFastScan(scanner, 32)
            fast.implem = fast_scan_implem
            if fast_scan_implem not in (1, 2):
                # Only FAISS reference kernels need the unpacked postings.
                fast.orig_invlists = None
                fast.referenced_objects = [scanner_quantizer]
            scanner = fast
        return cls(router=router, scanner=scanner, code_bits=code_bits, list_sizes=counts)

    @property
    def ntotal(self) -> int:
        return int(self.scanner.ntotal)

    @property
    def nlist(self) -> int:
        return int(self.scanner.nlist)

    @property
    def total_index_bytes(self) -> int:
        return _faiss_index_bytes(self.router) + _faiss_index_bytes(self.scanner)

    @property
    def router_bytes(self) -> int:
        return _faiss_index_bytes(self.router)

    @property
    def scanner_bytes(self) -> int:
        return _faiss_index_bytes(self.scanner)

    def search(
        self,
        q_float: np.ndarray,
        q_zb: np.ndarray,
        k: int,
        *,
        nprobe: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Route with query floats and scan selected MHR postings in FAISS."""
        q_f32 = np.ascontiguousarray(q_float, dtype=np.float32)
        q_logits = np.ascontiguousarray(q_zb[:, : self.code_bits], dtype=np.float32)
        if q_f32.ndim != 2 or q_logits.ndim != 2 or len(q_f32) != len(q_logits):
            raise ValueError("q_float and q_zb must be aligned 2-D query arrays")
        k_eff = min(k, self.ntotal)
        nprobe_eff = min(nprobe, self.nlist)
        coarse_scores, query_cells = self.router.search(q_f32, nprobe_eff)
        self.scanner.nprobe = nprobe_eff
        scores, ids = self.scanner.search_preassigned(
            q_logits,
            k_eff,
            np.ascontiguousarray(query_cells, dtype=np.int64),
            np.ascontiguousarray(coarse_scores, dtype=np.float32),
        )
        return np.asarray(scores), np.asarray(ids)


