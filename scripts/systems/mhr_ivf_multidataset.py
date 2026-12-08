"""FAISS-native IVF-MHR vs IVF-PQ on BEIR.

Same MSMARCO-trained coarse quantizer for both methods. MHR stores packed binary
codes in posting lists and scans them through ``search_preassigned`` with an
analytic codebook; PQ stores source-fitted PQ codes. Both routing and fine scans
run in FAISS C++ at matched nprobe.

Usage:
    uv run python scripts/systems/mhr_ivf_multidataset.py --device cuda:0 \
        --datasets quora nq hotpotqa
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr.search.indices import IVFMHRIndex
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import load_config
from mhr.trainer import MHRTrainer

NPROBES = [1, 4, 16, 64, 128]
IVF_NLIST = 256
TRIALS = 5
TOPK = 100
SOURCE_CAP = 20_000
SOURCE_SEED = 42


def encode_backbone_floats(trainer, side):
    trainer.model.eval()
    bs = trainer._eval_batch_size()
    if side == "query":
        batches = trainer.data.iter_eval_query_batches(bs)
        expected_ids = list(trainer.data.eval_queries.keys())
        num_batches = math.ceil(len(trainer.data.eval_queries) / bs)
    else:
        batches = trainer.data.iter_eval_doc_batches(bs, length_bucketing=False)
        expected_ids = list(trainer.data.doc_ids)
        num_batches = math.ceil(len(trainer.data.doc_ids) / bs)
    with torch.no_grad():
        ids, floats, _ = trainer._encode_one_side(
            side=side, batches=batches, num_batches=num_batches,
            expected_ids=expected_ids, use_reference_floats=True,
            uses_cosine=True, verbose_every=10**9,
        )
    return ids, floats.float().contiguous()


def encode_mhr(trainer, side, bits):
    trainer.model.eval()
    bs = trainer._eval_batch_size()
    if side == "query":
        batches = trainer.data.iter_eval_query_batches(bs)
    else:
        batches = trainer.data.iter_eval_doc_batches(bs, length_bucketing=False)
    ids_all, z_chunks, p_chunks = [], [], []
    with torch.no_grad():
        for chunk_ids, input_ids, attention_mask in batches:
            input_ids = input_ids.to(trainer.device)
            attention_mask = attention_mask.to(trainer.device)
            with trainer._eval_autocast():
                _, z_b, _ = trainer.model.encode_with_binary_logits(input_ids, attention_mask)
            ids_all.extend(chunk_ids)
            z = z_b.float().cpu().numpy().copy()
            z_chunks.append(z[:, :bits])
            p_chunks.append(np.packbits((z[:, :bits] > 0).astype(np.uint8), axis=1))
    return ids_all, np.concatenate(z_chunks).astype(np.float32), np.concatenate(p_chunks)


def evaluate(scores, indices, qids, dids, qrels):
    results = {}
    for qi, qid in enumerate(qids):
        results[qid] = {
            dids[int(doc_idx)]: float(scores[qi, rank])
            for rank, doc_idx in enumerate(indices[qi, :TOPK]) if doc_idx >= 0
        }
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, results, [10, TOPK])
    return {"ndcg@10": float(ndcg["NDCG@10"]), f"recall@{TOPK}": float(recall[f"Recall@{TOPK}"])}


def load_source_floats(config):
    from mhr.reference_cache import load_reference_floats, reference_cache_key, reference_cache_path
    cfg = load_config(config)
    key = reference_cache_key(
        encoder_name=cfg.model.encoder_name, dataset="msmarco", split=cfg.data.eval_split,
        side="doc", prefix=cfg.data.doc_prefix, max_length=cfg.optim.max_doc_length,
        pooling=cfg.model.pooling, similarity=cfg.model.similarity,
        autocast_dtype=cfg.optim.eval_autocast_dtype,
    )
    path = reference_cache_path(cfg.eval.reference_float_cache_dir, key)
    loaded = load_reference_floats(path, key)
    _, d_f = loaded
    d_np = d_f.numpy().astype(np.float32)
    if d_np.shape[0] > SOURCE_CAP:
        rng = np.random.RandomState(SOURCE_SEED)
        d_np = d_np[rng.choice(d_np.shape[0], SOURCE_CAP, replace=False)]
    return d_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", nargs="+", default=["quora", "nq", "hotpotqa"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[32])
    parser.add_argument("--nprobes", nargs="+", type=int, default=NPROBES)
    parser.add_argument("--nlist", type=int, default=IVF_NLIST)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fast-scan", action="store_true", help="4-bit FastScan postings for both IVF-MHR and IVF-PQ")
    parser.add_argument("--source-floats", default=None, help="npy of MS MARCO doc floats for coarse/PQ fitting; default: reference cache")
    parser.add_argument("--implem", type=int, default=0, help="FastScan implem (0 = FAISS default)")
    parser.add_argument("--config", required=True, help="run config; checkpoint = output_dir/model_last.pt unless --checkpoint")
    parser.add_argument("--checkpoint", default=None, help="explicit checkpoint override (must exist)")
    parser.add_argument("--out", default="outputs/results/ivf_multidataset.json")
    args = parser.parse_args()

    # Keep source-side coarse fitting parallel; apply the requested FAISS
    # thread count only to the measured search loop.
    device = torch.device(args.device)

    print(f"[ivf] device={args.device} budgets={args.budgets} nlist={args.nlist}", flush=True)

    # ---- Fit source quantizers ONCE ----
    if args.source_floats:
        source = np.ascontiguousarray(np.load(args.source_floats), dtype=np.float32)
    else:
        source = load_source_floats(args.config)
    src_dim = source.shape[1]
    print(f"[ivf] loaded {source.shape[0]} MSMARCO source floats", flush=True)

    # Train coarse quantizer on SOURCE
    t0 = time.time()
    src_ivf = faiss.index_factory(src_dim, f"IVF{args.nlist},Flat", faiss.METRIC_INNER_PRODUCT)
    src_ivf.train(source)
    coarse = faiss.downcast_index(src_ivf.quantizer)
    print(f"[ivf] coarse quantizer trained ({time.time()-t0:.1f}s)", flush=True)

    _cfg0 = load_config(args.config)
    _meta_ckpt = resolve_eval_checkpoint(_cfg0.output_dir, override=args.checkpoint)
    report = {
        "_meta": {
            "experiment": "ivf_mhr_vs_ivfpq",
            "implementation": "faiss_native_search_preassigned",
            "config": args.config,
            "checkpoint": str(_meta_ckpt),
            "source_trained": True,
            "nlist": args.nlist,
            "threads": args.threads,
            "fast_scan": args.fast_scan,
            "implem": args.implem,
            "timing_trials": TRIALS,
            "warmup_trials": 1,
            "timing_scope": "batched coarse routing plus fine scan; median trial time / queries",
            "document_float_retained_by_ivf_mhr": False,
        },
        "datasets": {},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        t0 = time.time()
        print(f"\n[ivf] === {dataset} ===", flush=True)

        cfg = load_config(args.config)
        cfg.data.dataset = dataset
        trainer = MHRTrainer(cfg, device=str(device), for_training=False)
        resolved = resolve_eval_checkpoint(cfg.output_dir, override=args.checkpoint)
        trainer.load_checkpoint(resolved)
        dim = src_dim  # BGE float dimension (768), used for IVF/PQ indices

        # Encode target docs/queries (float)
        qids, q_float_t = encode_backbone_floats(trainer, "query")
        dids, d_float_t = encode_backbone_floats(trainer, "doc")
        qrels = trainer.data.eval_qrels
        q_float_np = (
            q_float_t.numpy() if q_float_t.is_contiguous() else q_float_t.contiguous().numpy()
        )
        d_float_np = (
            d_float_t.numpy() if d_float_t.is_contiguous() else d_float_t.contiguous().numpy()
        )
        q_float = (
            np.ascontiguousarray(q_float_np, dtype=np.float32)
            if q_float_np.dtype != np.float32
            else q_float_np
        )
        d_float = (
            np.ascontiguousarray(d_float_np, dtype=np.float32)
            if d_float_np.dtype != np.float32
            else d_float_np
        )
        nlist = coarse.ntotal  # use the source-trained nlist
        print(f"[{dataset}] n_docs={len(dids)} n_queries={len(qids)} nlist={nlist}", flush=True)

        ds_result = {"n_docs": len(dids), "n_queries": len(qids), "budgets": {}}

        for budget in args.budgets:
            bits = budget * 8
            print(f"[{dataset}] {budget}B ({bits}-bit)...", flush=True)

            # --- Encode MHR codes for this budget ---
            _, _, d_packed = encode_mhr(trainer, "doc", bits)
            _, q_zb_np, _ = encode_mhr(trainer, "query", bits)
            q_zb = np.ascontiguousarray(q_zb_np, dtype=np.float32)

            # --- IVF-MHR: use source coarse, MHR codes as payload ---
            print(f"[{dataset}] building IVF-MHR index...", flush=True)
            ivf_mhr = IVFMHRIndex.build(
                coarse, d_float, d_packed, bits,
                fast_scan=args.fast_scan, fast_scan_implem=args.implem,
            )
            print(f"[{dataset}] IVF-MHR built ({ivf_mhr.total_index_bytes}B)", flush=True)

            # --- IVF-PQ: same coarse, source-fitted PQ as payload ---
            nbits = 4 if args.fast_scan else 8
            ivf_pq = faiss.IndexIVFPQ(coarse, dim, nlist, budget * 8 // nbits, nbits, faiss.METRIC_INNER_PRODUCT)
            # Train PQ on SOURCE residuals (the coarse quantizer is already trained, so only PQ is fitted)
            ivf_pq.train(source)
            if args.fast_scan:
                ivf_pq = faiss.IndexIVFPQFastScan(ivf_pq, 32)
                ivf_pq.implem = args.implem
            # Add target docs (with source-trained PQ codebooks)
            ivf_pq.add(d_float)

            budget_res = {
                "bits": bits, "ivf_nlist": nlist,
                "ivf_mhr": {
                    "storage_bytes": ivf_mhr.total_index_bytes,
                    "router_bytes": ivf_mhr.router_bytes,
                    "scanner_bytes": ivf_mhr.scanner_bytes,
                    "nprobes": {},
                },
                "ivf_pq": {"storage_bytes": len(faiss.serialize_index(ivf_pq)), "nprobes": {}},
            }

            faiss.omp_set_num_threads(args.threads)  # single-thread for benchmarking
            for nprobe in args.nprobes:
                if nprobe > nlist:
                    continue

                # IVF-MHR
                mhr_times = []
                for _ in range(TRIALS + 1):
                    t_start = time.perf_counter()
                    mhr_s, mhr_i = ivf_mhr.search(q_float, q_zb, TOPK, nprobe=nprobe)
                    mhr_times.append(time.perf_counter() - t_start)
                mhr_ms = np.median(mhr_times[1:]) * 1000.0 / max(len(qids), 1)
                mhr_q = evaluate(np.asarray(mhr_s), np.asarray(mhr_i), qids, dids, qrels)

                # IVF-PQ
                ivf_pq.nprobe = nprobe
                pq_times = []
                for _ in range(TRIALS + 1):
                    t_start = time.perf_counter()
                    pq_s, pq_i = ivf_pq.search(q_float, TOPK)
                    pq_times.append(time.perf_counter() - t_start)
                pq_ms = np.median(pq_times[1:]) * 1000.0 / max(len(qids), 1)
                pq_q = evaluate(pq_s, pq_i, qids, dids, qrels)

                budget_res["ivf_mhr"]["nprobes"][str(nprobe)] = {
                    "ndcg@10": mhr_q["ndcg@10"], f"recall@{TOPK}": mhr_q[f"recall@{TOPK}"],
                    "median_ms": round(mhr_ms, 4),
                }
                budget_res["ivf_pq"]["nprobes"][str(nprobe)] = {
                    "ndcg@10": pq_q["ndcg@10"], f"recall@{TOPK}": pq_q[f"recall@{TOPK}"],
                    "median_ms": round(pq_ms, 4),
                }

                print(f"[{dataset}] {budget}B nprobe={nprobe}: "
                      f"MHR NDCG={mhr_q['ndcg@10']:.4f} R@100={mhr_q[f'recall@{TOPK}']:.4f} "
                      f"median={mhr_ms:.4f}ms | "
                      f"PQ NDCG={pq_q['ndcg@10']:.4f} R@100={pq_q[f'recall@{TOPK}']:.4f} "
                      f"median={pq_ms:.4f}ms", flush=True)

            ds_result["budgets"][str(budget)] = budget_res

        report["datasets"][dataset] = ds_result
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        del trainer
        torch.cuda.empty_cache()
        print(f"[{dataset}] done ({time.time()-t0:.1f}s)", flush=True)

    print(f"\n[ivf] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
