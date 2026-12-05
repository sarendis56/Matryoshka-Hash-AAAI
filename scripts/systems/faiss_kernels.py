"""Single-thread scan-kernel micro-benchmarks for one stored 256-bit MHR code per doc (k=100)."""
import json, sys, time
from pathlib import Path
import faiss, numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval
from mhr.search.indices import build_mhr_asym_pq, _fixed_sign_pq_centroids

D, ds = Path(sys.argv[1]), sys.argv[2]
K = 100
q = np.load(D / f"{ds}_q.npy"); packed = np.load(D / f"{ds}_packed.npy")
meta = json.loads((D / f"{ds}_meta.json").read_text())
faiss.omp_set_num_threads(1)

def ev(s, i):
    res = {qq: {meta["dids"][j]: float(x) for x, j in zip(s[n], i[n]) if j >= 0} for n, qq in enumerate(meta["qids"])}
    nd, _, rc, _ = EvaluateRetrieval.evaluate(meta["qrels"], res, [10, 100])
    return round(nd["NDCG@10"], 4), round(rc["Recall@100"], 4)

def timed(fn, trials=3):
    fn(); ts = []
    for _ in range(trials):
        t0 = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t0)
    return r, 1000 * float(np.median(ts)) / len(q)

def report(name, fn):
    (s, i), ms = timed(fn)
    print(f"{ds:10s} {name:44s} ms/q={ms:.4f} ndcg/R@100={ev(s, i)}", flush=True)

def fastscan(bits, bbs=32):
    base = faiss.IndexPQ(bits, bits // 4, 4, faiss.METRIC_INNER_PRODUCT)
    faiss.copy_array_to_vector(_fixed_sign_pq_centroids(4, bits // 4).ravel(), base.pq.centroids)
    base.pq.is_trained = base.is_trained = True
    p = packed[:, : bits // 8]
    base.add_sa_codes(np.ascontiguousarray((p >> 4) | (p << 4), dtype=np.uint8))
    return faiss.IndexPQFastScan(base, bbs)

def binflat(bits):
    b = faiss.IndexBinaryFlat(bits)
    b.add(np.packbits(np.unpackbits(packed[:, : bits // 8], axis=1), axis=1, bitorder="little"))  # FAISS bit order
    return b

qc = np.ascontiguousarray(q)
# 1) asymmetric FastScan: default and kernel variants
for bbs in (32, 64):
    for implem in (0, 12, 13, 14, 15):
        idx = fastscan(256, bbs); idx.implem = implem
        try:
            report(f"asym FastScan 32B bbs={bbs} implem={implem}", lambda: idx.search(qc, K))
        except Exception as e:
            print(ds, "implem", implem, "bbs", bbs, "failed", str(e)[:80])
# 2) symmetric Hamming, heap vs counting top-k
qb = np.packbits(qc > 0, axis=1, bitorder="little")
for bits in (256,):
    b = binflat(bits)
    for heap in (True, False):
        b.use_heap = heap
        report(f"Hamming {bits // 8}B use_heap={heap}", lambda: (lambda d, i: (-d.astype(np.float32), i))(*b.search(np.ascontiguousarray(qb[:, : bits // 8]), K)))
# 3) cascades on one stored code: prefix scan proposes K', exact asymmetric 32B re-score in FAISS C++
exact = build_mhr_asym_pq(packed, 256)[0]
def refine(base_prefix, bits, kp, ip=True):
    pre = faiss.IndexPreTransform(faiss.RemapDimensionsTransform(256, bits, False), base_prefix)
    r = faiss.IndexRefine(pre, exact); r.k_factor = kp / K; r.is_trained = True; r.ntotal = exact.ntotal; r.own_fields = False
    r.metric_type = faiss.METRIC_INNER_PRODUCT
    return pre, r
keep = []
for bits in (64, 128):
    for kp in (100, 200, 500, 1000):
        fs = fastscan(bits); pre, r = refine(fs, bits, kp); keep += [fs, pre, r]
        report(f"asym FastScan {bits // 8}B -> 32B refine K={kp}", lambda: r.search(qc, K))
        bf = binflat(bits); bf.use_heap = False
        hb = faiss.IndexBinaryFromFloat(bf); pre, r = refine(hb, bits, kp); keep += [bf, hb, pre, r]
        report(f"Hamming {bits // 8}B(count) -> 32B refine K={kp}", lambda: r.search(qc, K))
