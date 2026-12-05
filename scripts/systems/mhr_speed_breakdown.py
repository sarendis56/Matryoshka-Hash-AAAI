"""Asymmetric vs Symmetric Speed Breakdown (Proposal 3) — lightweight edition.

Benchmark: MHR-asym (FastScan, 32B and 16B prefix), MHR-sym (popcount), PQ (ADC), Float flat (IP),
and matched-kernel PQ/OPQ 4-bit FastScan at 16B and 32B.
Skips HNSW (already in Table 4). Single-thread, 32B only. Runs Quora + NQ.

Usage:
    uv run python scripts/systems/mhr_speed_breakdown.py --device cuda:0 --config <run yaml> [--checkpoint <explicit .pt>]
"""

from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import faiss, numpy as np, torch
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr.search.indices import build_mhr_asym_pq
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import load_config
from mhr.trainer import MHRTrainer

DATASETS = ["quora", "trec-covid"]
BITS = 256  # 32B only
TOPK = 100
TIMING_TRIALS = 5
SOURCE_CAP = 20_000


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


IMPLEM = 0  # FastScan kernel variant (faiss implem); 0 = FAISS default


def _set_implem(index):
    if not isinstance(index, faiss.Index):  # binary indexes have no FastScan variant
        return
    idx = faiss.downcast_index(index)
    if isinstance(idx, faiss.IndexPreTransform):
        idx = faiss.downcast_index(idx.index)
    if hasattr(idx, "implem"):
        idx.implem = IMPLEM


def timed_search(index, queries, k, trials):
    _set_implem(index)
    index.search(queries, k)  # warmup
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        index.search(queries, k)
        times.append((time.perf_counter() - t0) * 1000.0 / len(queries))
    scores, indices = index.search(queries, k)
    return np.asarray(scores), np.asarray(indices), float(np.median(times))


def evaluate(scores, indices, qids, dids, qrels):
    results = {}
    for qi, qid in enumerate(qids):
        results[qid] = {
            dids[int(doc_idx)]: float(scores[qi, rank])
            for rank, doc_idx in enumerate(indices[qi, :TOPK]) if doc_idx >= 0
        }
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, results, [10, TOPK])
    return {"ndcg@10": float(ndcg["NDCG@10"]), f"recall@{TOPK}": float(recall[f"Recall@{TOPK}"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None, help="explicit checkpoint override (must exist)")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--implem", type=int, default=0, help="FastScan implem for every FastScan index (15 is fastest here)")
    parser.add_argument("--out", default="outputs/results/speed_breakdown.json")
    parser.add_argument("--source-floats", default=None, help="npy of MS MARCO doc floats for PQ/OPQ fitting; default: reference cache")
    args = parser.parse_args()
    global IMPLEM
    IMPLEM = args.implem

    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    print(f"[speed] device={args.device} bits={BITS}", flush=True)

    # ---- Fit PQ source codebook once ----
    if args.source_floats:
        src_np = np.ascontiguousarray(np.load(args.source_floats), dtype=np.float32)
    else:
        from mhr.reference_cache import load_reference_floats, reference_cache_key, reference_cache_path
        cfg = load_config(args.config)
        key = reference_cache_key(
            encoder_name=cfg.model.encoder_name, dataset="msmarco", split=cfg.data.eval_split,
            side="doc", prefix=cfg.data.doc_prefix, max_length=cfg.optim.max_doc_length,
            pooling=cfg.model.pooling, similarity=cfg.model.similarity,
            autocast_dtype=cfg.optim.eval_autocast_dtype,
        )
        path = reference_cache_path(cfg.eval.reference_float_cache_dir, key)
        loaded = load_reference_floats(path, key)
        _ids, src_f = loaded
        src_np = src_f.numpy().astype(np.float32)
        if src_np.shape[0] > SOURCE_CAP:
            rng = np.random.RandomState(42)
            src_np = src_np[rng.choice(src_np.shape[0], SOURCE_CAP, replace=False)]
    src_dim = src_np.shape[1]

    # PQ template (source-fitted, no OPQ for speed)
    pq_template = faiss.IndexPQ(src_dim, 32, 8, faiss.METRIC_INNER_PRODUCT)
    pq_template.train(src_np)
    print(f"[speed] PQ32 codebook fitted on {src_np.shape[0]} MSMARCO vectors", flush=True)

    # Matched-kernel controls: PQ/OPQ with 4-bit codes on IndexPQFastScan,
    # i.e. the same SIMD kernel and code layout as MHR FastScan at each byte budget.
    fs_templates = {}
    for nbytes in (16, 32):
        m = nbytes * 2
        pq_fs = faiss.IndexPQFastScan(src_dim, m, 4, faiss.METRIC_INNER_PRODUCT)
        pq_fs.train(src_np)
        opq = faiss.OPQMatrix(src_dim, m)
        opq_fs = faiss.IndexPreTransform(opq, faiss.IndexPQFastScan(src_dim, m, 4, faiss.METRIC_INNER_PRODUCT))
        opq_fs.train(src_np)
        fs_templates[f"pq{m}x4fs_{nbytes}B"] = pq_fs
        fs_templates[f"opq{m}x4fs_{nbytes}B"] = opq_fs
    pq16_template = faiss.IndexPQ(src_dim, 16, 8, faiss.METRIC_INNER_PRODUCT)
    pq16_template.train(src_np)

    report = {"_meta": {"experiment": "speed_breakdown", "bits": BITS, "threads": args.threads, "implem": args.implem}, "datasets": {}}

    for dataset in args.datasets:
        t0 = time.time()
        print(f"\n[speed] === {dataset} ===", flush=True)

        cfg = load_config(args.config)
        cfg.data.dataset = dataset
        trainer = MHRTrainer(cfg, device=str(device), for_training=False)
        resolved = resolve_eval_checkpoint(cfg.output_dir, override=args.checkpoint)
        trainer.load_checkpoint(resolved)

        # --- Encode MHR ---
        trainer.model.eval()
        bs = trainer._eval_batch_size()

        qids, q_zb_chunks, q_packed_chunks = [], [], []
        with torch.no_grad():
            for chunk_ids, input_ids, attention_mask in trainer.data.iter_eval_query_batches(bs):
                input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
                with trainer._eval_autocast():
                    _, z_b, _ = trainer.model.encode_with_binary_logits(input_ids, attention_mask)
                qids.extend(chunk_ids)
                z_np = z_b.float().cpu().numpy().copy()
                q_zb_chunks.append(z_np)
                q_packed_chunks.append(np.packbits((z_np > 0).astype(np.uint8), axis=1))
        q_zb = np.concatenate(q_zb_chunks).astype(np.float32)
        q_packed = np.concatenate(q_packed_chunks)
        del q_zb_chunks, q_packed_chunks

        dids, d_packed_chunks = [], []
        with torch.no_grad():
            for chunk_ids, input_ids, attention_mask in trainer.data.iter_eval_doc_batches(bs, length_bucketing=False):
                input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
                with trainer._eval_autocast():
                    _, z_b, _ = trainer.model.encode_with_binary_logits(input_ids, attention_mask)
                dids.extend(chunk_ids)
                z_np = z_b.float().cpu().numpy().copy()
                d_packed_chunks.append(np.packbits((z_np > 0).astype(np.uint8), axis=1))
        d_packed = np.concatenate(d_packed_chunks)
        del d_packed_chunks

        # --- Float embeddings ---
        fqids, q_float_t = encode_backbone_floats(trainer, "query")
        fdids, d_float_t = encode_backbone_floats(trainer, "doc")
        qrels = trainer.data.eval_qrels
        q_float_np = q_float_t.numpy() if q_float_t.is_contiguous() else q_float_t.contiguous().numpy()
        d_float_np = d_float_t.numpy() if d_float_t.is_contiguous() else d_float_t.contiguous().numpy()
        q_float = np.ascontiguousarray(q_float_np, dtype=np.float32) if q_float_np.dtype != np.float32 else q_float_np
        d_float = np.ascontiguousarray(d_float_np, dtype=np.float32) if d_float_np.dtype != np.float32 else d_float_np

        print(f"[{dataset}] n_docs={len(dids)} n_queries={len(qids)}", flush=True)

        ds_result = {}

        # 1) MHR Asymmetric FastScan
        mhr_idx, mhr_info = build_mhr_asym_pq(d_packed, BITS, fast_scan=True)
        mhr_scores, mhr_indices, mhr_ms = timed_search(mhr_idx, q_zb[:, :BITS], TOPK, TIMING_TRIALS)
        mhr_quality = evaluate(mhr_scores, mhr_indices, qids, dids, qrels)
        ds_result["mhr_asym_fastscan"] = {
            "quality": mhr_quality,
            "median_ms": round(mhr_ms, 4),
            "bytes_per_doc": round(len(faiss.serialize_index(mhr_idx)) / len(dids), 1),
        }
        print(f"[{dataset}] MHR-asym: NDCG@10={mhr_quality['ndcg@10']:.4f} R@100={mhr_quality['recall@100']:.4f} p50={mhr_ms:.4f}ms", flush=True)

        # 2) MHR Symmetric (Hamming via FAISS binary index)
        sym_idx = faiss.IndexBinaryFlat(BITS)
        sym_idx.add(d_packed[:, :BITS//8])
        sym_scores, sym_indices, sym_ms = timed_search(sym_idx, q_packed[:, :BITS//8], TOPK, TIMING_TRIALS)
        # Convert Hamming to negative distance (higher = better, for evaluation API)
        sym_neg = -sym_scores.astype(np.float32)
        sym_quality = evaluate(sym_neg, sym_indices, qids, dids, qrels)
        ds_result["mhr_sym_hamming"] = {
            "quality": sym_quality,
            "median_ms": round(sym_ms, 4),
            "bytes_per_doc": round(BITS / 8, 1),  # nominal: BITS/8 bytes
        }
        print(f"[{dataset}] MHR-sym: NDCG@10={sym_quality['ndcg@10']:.4f} R@100={sym_quality['recall@100']:.4f} p50={sym_ms:.4f}ms", flush=True)

        # 3) PQ source-fitted
        pq_idx = faiss.clone_index(pq_template)
        pq_idx.reset()
        pq_idx.add(d_float)
        pq_scores, pq_indices, pq_ms = timed_search(pq_idx, q_float, TOPK, TIMING_TRIALS)
        pq_quality = evaluate(pq_scores, pq_indices, qids, dids, qrels)
        ds_result["pq32_source"] = {
            "quality": pq_quality,
            "median_ms": round(pq_ms, 4),
            "bytes_per_doc": round(len(faiss.serialize_index(pq_idx)) / len(dids), 1),
        }
        print(f"[{dataset}] PQ32: NDCG@10={pq_quality['ndcg@10']:.4f} R@100={pq_quality['recall@100']:.4f} p50={pq_ms:.4f}ms", flush=True)

        # 4) Float flat (ceiling)
        float_idx = faiss.IndexFlatIP(src_dim)
        float_idx.add(d_float)
        float_scores, float_indices, float_ms = timed_search(float_idx, q_float, TOPK, TIMING_TRIALS)
        float_quality = evaluate(float_scores, float_indices, qids, dids, qrels)
        ds_result["float_flat"] = {
            "quality": float_quality,
            "median_ms": round(float_ms, 4),
            "bytes_per_doc": round(len(faiss.serialize_index(float_idx)) / len(dids), 1),
        }
        print(f"[{dataset}] Float: NDCG@10={float_quality['ndcg@10']:.4f} R@100={float_quality['recall@100']:.4f} p50={float_ms:.4f}ms", flush=True)

        for name, tmpl in [*fs_templates.items(), ("pq16_source", pq16_template)]:
            idx = faiss.clone_index(tmpl)
            idx.reset()
            idx.add(d_float)
            s_, i_, ms_ = timed_search(idx, q_float, TOPK, TIMING_TRIALS)
            qual = evaluate(s_, i_, qids, dids, qrels)
            ds_result[name] = {"quality": qual, "median_ms": round(ms_, 4),
                               "bytes_per_doc": round(len(faiss.serialize_index(idx)) / len(dids), 2)}
            print(f"[{dataset}] {name}: NDCG@10={qual['ndcg@10']:.4f} p50={ms_:.4f}ms", flush=True)
        for bits in (128,):
            idx, _ = build_mhr_asym_pq(d_packed, bits, fast_scan=True)
            s_, i_, ms_ = timed_search(idx, np.ascontiguousarray(q_zb[:, :bits]), TOPK, TIMING_TRIALS)
            qual = evaluate(s_, i_, qids, dids, qrels)
            ds_result[f"mhr_asym_fastscan_{bits // 8}B"] = {"quality": qual, "median_ms": round(ms_, 4),
                               "bytes_per_doc": round(len(faiss.serialize_index(idx)) / len(dids), 2)}
            print(f"[{dataset}] MHR-asym {bits}b: NDCG@10={qual['ndcg@10']:.4f} p50={ms_:.4f}ms", flush=True)

        report["datasets"][dataset] = ds_result
        del trainer
        torch.cuda.empty_cache()
        print(f"[{dataset}] done ({time.time()-t0:.1f}s)", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[speed] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
