"""Lightweight ITQ + random-rotation sign hashing baseline (P0-C).

Fits PCA + rotation on MSMARCO source, applies to 7 BEIR datasets.
Uses chunked dot-product to avoid OOM on large datasets. Records NDCG@10
and Recall@100 at 8/16/32B.

Usage:
    uv run python scripts/baselines/mhr_itq_baseline.py --device cuda:0
"""

from __future__ import annotations

import argparse, json, time
from pathlib import Path

import faiss, numpy as np, torch
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr.config import load_config
from mhr.trainer import MHRTrainer
from mhr_paper_baselines import encode_backbone_floats

CONFIG = "configs/stage2_bge.yaml"
DATASETS = ["quora", "nq", "hotpotqa", "dbpedia-entity", "fever", "trec-covid", "climate-fever"]
BUDGET_BYTES = [8, 16, 32]
TOPK = 100
SOURCE_CAP = 20_000
SEED = 42


def load_source():
    from mhr.reference_cache import load_reference_floats, reference_cache_key, reference_cache_path
    cfg = load_config(CONFIG)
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
        rng = np.random.RandomState(SEED)
        d_np = d_np[rng.choice(d_np.shape[0], SOURCE_CAP, replace=False)]
    return d_np


def fit_itq(source, b, n_iter=50):
    rng = np.random.RandomState(SEED)
    mean = source.mean(axis=0, keepdims=True)
    dc = source - mean
    cov = dc.T @ dc
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:b]
    W = eigvecs[:, order]
    V = dc @ W
    R = np.linalg.qr(rng.randn(b, b))[0]
    for _ in range(n_iter):
        Z = V @ R
        B = np.sign(Z); B[B == 0] = 1.0
        U, _, Vt = np.linalg.svd(B.T @ V)
        R = Vt.T @ U.T
    return mean, W, R


def fit_random(source, b):
    rng = np.random.RandomState(SEED + 1)
    mean = source.mean(axis=0, keepdims=True)
    dc = source - mean
    cov = dc.T @ dc
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:b]
    W = eigvecs[:, order]
    R = np.linalg.qr(rng.randn(b, b))[0]
    return mean, W, R


def apply_transform(x, mean, W, R):
    V = (x - mean) @ W
    codes = np.sign(V @ R).astype(np.float32)
    codes[codes == 0] = 1.0
    return codes


def chunked_topk(q_codes, d_codes, k, device):
    """Exact top-k on the GPU (numpy argpartition merges took hours on 5M-doc corpora)."""
    vals, idx = MHRTrainer._chunked_topk(
        torch.from_numpy(q_codes).to(device), torch.from_numpy(d_codes).to(device), k
    )
    return vals.cpu().numpy(), idx.cpu().numpy()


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
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--out", default="outputs/results/itq_baseline.json")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--source-floats", default=None, help="npy of MS MARCO doc floats; default: reference cache")
    args = parser.parse_args()

    device = torch.device(args.device)
    faiss.omp_set_num_threads(8)  # limit FAISS threads

    print(f"[itq] device={args.device}", flush=True)

    # Fit on MSMARCO source
    source = np.load(args.source_floats).astype(np.float32) if args.source_floats else load_source()
    print(f"[itq] loaded {source.shape[0]} MSMARCO source floats", flush=True)

    itq_params = {}
    random_params = {}
    for budget in BUDGET_BYTES:
        b = budget * 8
        t0 = time.time()
        itq_params[b] = fit_itq(source, b)
        print(f"[itq] ITQ-{b} fitted ({time.time()-t0:.1f}s)", flush=True)
        t0 = time.time()
        random_params[b] = fit_random(source, b)
        print(f"[itq] random-{b} fitted ({time.time()-t0:.1f}s)", flush=True)

    report = {"_meta": {"experiment": "itq_random_baseline"}, "datasets": {}}

    for dataset in args.datasets:
        t0 = time.time()
        print(f"\n[itq] === {dataset} ===", flush=True)

        cfg = load_config(args.config)
        cfg.data.dataset = dataset
        trainer = MHRTrainer(cfg, device=str(device), for_training=False)

        qids, q_float_t = encode_backbone_floats(trainer, "query")
        dids, d_float_t = encode_backbone_floats(trainer, "doc")
        qrels = trainer.data.eval_qrels
        q_np = q_float_t.numpy().astype(np.float32)
        d_np = d_float_t.numpy().astype(np.float32)

        ds_result = {"n_docs": len(dids), "n_queries": len(qids)}
        print(f"[{dataset}] n_docs={len(dids)} n_queries={len(qids)}", flush=True)

        for budget in BUDGET_BYTES:
            b = budget * 8

            for method_name, params in [("itq", itq_params), ("random", random_params)]:
                mean, W, R = params[b]
                q_codes = apply_transform(q_np, mean, W, R)
                d_codes = apply_transform(d_np, mean, W, R)

                kk = min(TOPK, len(dids))
                scores, indices = chunked_topk(q_codes, d_codes, kk, device)
                quality = evaluate(scores, indices, qids, dids, qrels)

                key = f"{method_name}_{budget}B"
                ds_result[key] = quality
                print(f"[{dataset}] {key}: NDCG@10={quality['ndcg@10']:.4f} "
                      f"R@100={quality['recall@100']:.4f}", flush=True)

        report["datasets"][dataset] = ds_result
        del trainer
        torch.cuda.empty_cache()
        print(f"[{dataset}] done ({time.time()-t0:.1f}s)", flush=True)

    # Macro
    macros = {}
    for prefix in ["itq", "random"]:
        for budget in BUDGET_BYTES:
            ndcgs, recalls = [], []
            for ds in args.datasets:
                q = report["datasets"][ds].get(f"{prefix}_{budget}B", {})
                if q:
                    ndcgs.append(q["ndcg@10"])
                    recalls.append(q["recall@100"])
            if ndcgs:
                macros[f"{prefix}_{budget}B"] = {
                    "ndcg@10": round(sum(ndcgs)/len(ndcgs), 4),
                    "recall@100": round(sum(recalls)/len(recalls), 4),
                }
    report["macro"] = macros

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[itq] saved -> {out_path.resolve()}", flush=True)

    print("\n=== MACRO ===")
    for k, v in sorted(macros.items()):
        print(f"{k}: NDCG@10={v['ndcg@10']:.4f} Recall@100={v['recall@100']:.4f}")


if __name__ == "__main__":
    main()
