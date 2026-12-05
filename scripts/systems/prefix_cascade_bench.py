"""Nested-prefix cascade on one stored MHR code.

Stage 1: FastScan over the first p bits (p in {64, 128}) of the stored 256-bit code.
Stage 2: exact asymmetric re-score of the top-K candidates with all 256 bits.
Storage stays 32 B/doc (the prefix is part of the code). Single-thread latency covers both
stages; flat FastScan rows at 64/128/256 bits are measured in the same process for reference.
Uses the z0 cache of mhr.fast_eval for the submitted checkpoint.
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr.fast_eval import QrelsOnly, adapt, cached_z0, frozen_fingerprint, light_trainer  # noqa: E402

from mhr.search.indices import build_mhr_asym_pq  # noqa: E402
from mhr.search.prefix_cascade import faiss_refine_cascade  # noqa: E402
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import load_config  # noqa: E402

TOPK, TRIALS = 100, 5


def evaluate(scores, idx, qids, dids, qrels):
    res = {q: {dids[j]: float(s) for s, j in zip(scores[n, :TOPK], idx[n, :TOPK]) if j >= 0} for n, q in enumerate(qids)}
    nd, _, rc, _ = EvaluateRetrieval.evaluate(qrels, res, [10, TOPK])
    return {"ndcg@10": nd["NDCG@10"], "recall@100": rc["Recall@100"]}


def cascade(index, q, packed, prefix_bits, k, block=64):
    """Exact q . sign(d) on the top-k prefix candidates: 2 q.b - sum(q), b in {0,1}."""
    _, cand = index.search(np.ascontiguousarray(q[:, :prefix_bits]), k)
    assert (cand >= 0).all()
    out_s = np.empty((len(q), TOPK), np.float32)
    out_i = np.empty((len(q), TOPK), np.int64)
    for s0 in range(0, len(q), block):
        c = cand[s0 : s0 + block]
        b = np.unpackbits(packed[c], axis=-1).astype(np.float32)  # [B, K, 256]
        qb = q[s0 : s0 + block]
        s = 2.0 * np.einsum("bkd,bd->bk", b, qb) - qb.sum(1, keepdims=True)
        top = np.argsort(-s, axis=1, kind="stable")[:, :TOPK]
        out_s[s0 : s0 + block] = np.take_along_axis(s, top, 1)
        out_i[s0 : s0 + block] = np.take_along_axis(c, top, 1)
    return out_s, out_i


def timed(fn, trials=TRIALS):
    fn()  # warm-up
    ts = []
    for _ in range(trials):
        t0 = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t0)
    return r, float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="run config; checkpoint = output_dir/model_last.pt unless --checkpoint")
    ap.add_argument("--checkpoint", default=None, help="explicit checkpoint override (must exist)")
    ap.add_argument("--datasets", nargs="+", default=["quora", "trec-covid"])
    ap.add_argument("--ks", nargs="+", type=int, default=[100, 200, 500, 1000])
    ap.add_argument("--cache-dir", default="outputs/z0_cache")
    ap.add_argument("--out", default="outputs/prefix_cascade_bench.json")
    ap.add_argument("--impl", choices=["numpy", "faiss"], default="numpy", help="re-score in numpy or in FAISS IndexRefine (C++)")
    args = ap.parse_args()
    report = {}
    for ds in args.datasets:
        cfg = load_config(args.config)
        cfg.data.dataset = ds
        cfg.output_dir = str(Path(args.cache_dir) / "_scratch")
        tr = light_trainer(cfg, "cuda:0")
        tr.load_checkpoint(resolve_eval_checkpoint(cfg.output_dir, override=args.checkpoint))
        tr.model.eval()
        tr.data = QrelsOnly(cfg.data.data_dir, ds, cfg.data.eval_split)
        fp = frozen_fingerprint(tr.model)
        qids, zq = cached_z0(tr, "query", Path(args.cache_dir), fp)
        dids, zd = cached_z0(tr, "doc", Path(args.cache_dir), fp)
        q = tr._asymmetric_query_codes(adapt(tr, zq)).cpu().numpy().astype(np.float32)
        packed = np.packbits((adapt(tr, zd) >= 0).cpu().numpy(), axis=1)
        qrels = tr.data.eval_qrels
        faiss.omp_set_num_threads(1)
        torch.set_num_threads(1)
        rows = {}
        idx = {b: build_mhr_asym_pq(packed, b, fast_scan=True)[0] for b in (64, 128, 256)}
        for b in (64, 128, 256):
            (s, i), t = timed(lambda: idx[b].search(np.ascontiguousarray(q[:, :b]), TOPK))
            rows[f"flat_{b // 8}B"] = {**evaluate(s, i, qids, dids, qrels), "ms": 1000 * t / len(q)}
            print(ds, f"flat_{b // 8}B", rows[f"flat_{b // 8}B"], flush=True)
        for p in (64, 128):
            for k in args.ks:
                if args.impl == "faiss":
                    ref, keep = faiss_refine_cascade(packed, p, k, TOPK)
                    (s, i), t = timed(lambda: ref.search(np.ascontiguousarray(q), TOPK))
                else:
                    (s, i), t = timed(lambda: cascade(idx[p], q, packed, p, k), trials=3)
                name = f"cascade_{p // 8}B_to_32B_K{k}"
                rows[name] = {**evaluate(s, i, qids, dids, qrels), "ms": 1000 * t / len(q)}
                print(ds, name, rows[name], flush=True)
        report[ds] = rows
        Path(args.out).write_text(json.dumps(report, indent=1))
        torch.set_num_threads(8)


if __name__ == "__main__":
    main()
