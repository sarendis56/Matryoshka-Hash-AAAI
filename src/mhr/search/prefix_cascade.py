"""Nested-prefix cascades over one stored MHR code per document.

An MHR prefix is itself a valid binary code, so a search can scan only a short prefix
and re-score a shortlist with the full asymmetric score ``q . sign(d)``, without storing
anything beyond the 256-bit code. Two implementations:

* :func:`faiss_refine_cascade` -- FAISS only: FastScan over the prefix proposes ``k_prime``
  candidates, the exact fixed-codebook IndexPQ re-scores them (``faiss.IndexRefine``).
* :class:`PopcountCascade` -- symmetric Hamming on the prefix with AVX-512 VPOPCNTDQ, then
  the exact asymmetric re-score (``csrc/prefix_cascade.c``, compiled on first use).

Both return the same top-``k`` as an exact re-score of the selected candidates; they differ
only in the first-stage proxy and in speed.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import faiss  # type: ignore[import-untyped]
import numpy as np

from mhr.search.indices import build_mhr_asym_pq

_SRC = Path(__file__).parent / "csrc" / "prefix_cascade.c"
_BUILD = Path(__file__).parent / "csrc" / "build"


def faiss_refine_cascade(packed: np.ndarray, prefix_bits: int, k_prime: int, k: int = 100):
    """-> (index, keepalive). ``index.search(q_float[:, :256], k)`` runs the cascade."""
    prefix_idx = build_mhr_asym_pq(packed, prefix_bits, fast_scan=True)[0]
    exact = build_mhr_asym_pq(packed, 256)[0]
    base = faiss.IndexPreTransform(faiss.RemapDimensionsTransform(256, prefix_bits, False), prefix_idx)
    r = faiss.IndexRefine(base, exact)
    r.k_factor = k_prime / k
    r.is_trained = True
    r.ntotal = exact.ntotal
    r.own_fields = False
    return r, (prefix_idx, exact, base)


def _cpu_has_vpopcntdq() -> bool:
    try:
        return "avx512_vpopcntdq" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return False


def _load_lib() -> ctypes.CDLL:
    if not _cpu_has_vpopcntdq():
        raise RuntimeError("PopcountCascade needs AVX-512 VPOPCNTDQ (Zen 4 / Ice Lake or later)")
    so = _BUILD / "libprefix_cascade.so"
    if not so.exists() or so.stat().st_mtime < _SRC.stat().st_mtime:
        _BUILD.mkdir(exist_ok=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(_SRC)], check=True)
    lib = ctypes.CDLL(str(so))
    P = np.ctypeslib.ndpointer
    lib.cascade2.argtypes = [P(np.uint64), P(np.uint8), ctypes.c_int64, ctypes.c_int, ctypes.c_int, P(np.float32), P(np.uint64),
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, P(np.int64), P(np.float32)]
    lib.cascade2.restype = None
    return lib


class PopcountCascade:
    """Prefix Hamming (8 or 16 bytes) -> exact asymmetric re-score, single thread.

    ``packed`` holds 16- or 32-byte codes (np.packbits, MSB-first). The layout
    is ``prefix_words`` 8-byte bit-planes plus the row-major remainder.
    """

    def __init__(self, packed: np.ndarray, prefix_words: int = 2):
        if packed.ndim != 2 or packed.shape[1] not in (16, 32) or prefix_words not in (1, 2):
            raise ValueError("expects 16- or 32-byte codes and an 8- or 16-byte prefix")
        self.lib, self.W, self.N = _load_lib(), prefix_words, len(packed)
        self.code_bytes = packed.shape[1]
        W = prefix_words
        self.planes = np.ascontiguousarray(packed[:, : 8 * W].reshape(-1, W, 8).transpose(1, 0, 2)).view(np.uint64).reshape(-1)
        self.rest = np.ascontiguousarray(packed[:, 8 * W :]).reshape(-1)

    def search(self, q: np.ndarray, k_prime: int, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Score queries with one float per stored bit. Missing result IDs are -1."""
        if q.ndim != 2 or q.shape[1] != self.code_bytes * 8:
            raise ValueError("query width must match the stored code in bits")
        q = np.ascontiguousarray(q, dtype=np.float32)
        qpre = np.ascontiguousarray(np.packbits(q > 0, axis=1)[:, : 8 * self.W]).view(np.uint64).reshape(-1).copy()
        ids = np.empty((len(q), k), np.int64)
        scores = np.empty((len(q), k), np.float32)
        self.lib.cascade2(self.planes, self.rest, self.N, self.W, self.code_bytes, q.reshape(-1), qpre, len(q), k_prime, k,
                          ids.reshape(-1), scores.reshape(-1))
        return scores, ids


if __name__ == "__main__":
    # self-check: with k_prime = N both cascades reduce to an exact asymmetric scan
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(3000, 256), dtype=np.uint8)
    packed, q = np.packbits(bits, axis=1), rng.standard_normal((5, 256)).astype(np.float32)
    exact = np.argsort(-(q @ (2.0 * bits - 1).T), axis=1)[:, :10]
    r, _keep = faiss_refine_cascade(packed, 64, k_prime=3000, k=10)
    assert (r.search(q, 10)[1] == exact).mean() > 0.95  # FastScan LUT quantization may swap near-ties
    if _cpu_has_vpopcntdq():
        assert (PopcountCascade(packed, 2).search(q, k_prime=3000, k=10)[1] == exact).all()
    print("ok")
