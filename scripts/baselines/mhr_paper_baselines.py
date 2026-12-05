"""Paper baseline evaluation: PQ, OPQ, ITQ, SRP-LSH, and Super-Bit LSH.

All methods are evaluated zero-shot on seven BEIR datasets with NDCG@10 and Recall@100.

PQ/OPQ: codebooks fitted on 20K MS MARCO source embeddings, per the paper
protocol. ITQ is fitted on MS MARCO; SRP-LSH and Super-Bit are data-independent.

Usage:
    uv run python scripts/baselines/mhr_paper_baselines.py \
        --config configs/stage2_bge.yaml --device cuda:0
    uv run python scripts/baselines/mhr_paper_baselines.py \
        --config configs/stage2_bge.yaml \
        --device cuda:0 --methods pq,opq
    uv run python scripts/baselines/mhr_paper_baselines.py \
        --config configs/stage2_bge.yaml \
        --device cuda:0 --methods itq,lsh
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from beir.retrieval.evaluation import EvaluateRetrieval
from torch import Tensor

from mhr.config import load_config
from mhr.reference_cache import (
    load_reference_floats,
    reference_cache_key,
    reference_cache_path,
    rows_for_ids,
)
from mhr.source_data import load_source_floats
from mhr.trainer import MHRTrainer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CONFIG = "configs/stage2_bge.yaml"
PAPER_DATASETS = [
    "quora",
    "nq",
    "hotpotqa",
    "dbpedia-entity",
    "fever",
    "trec-covid",
    "climate-fever",
]
BUDGET_BYTES = [8, 16, 32]  # bytes per document
MSMARCO_TRAIN_CAP = 20_000
SUBSAMPLE_SEED = 42
TOPK = 100
GPU_SCAN = None  # set by --gpu-scan  # retrieve top-100 for NDCG@10 + Recall@100
BINARY_ENCODE_CHUNK_SIZE = 131_072


# ---------------------------------------------------------------------------
# MS MARCO source float loading
# ---------------------------------------------------------------------------
def load_msmarco_doc_floats(
    config_path: str,
    source_floats_path: str | None = None,
) -> np.ndarray:
    if source_floats_path:
        values = load_source_floats(
            source_floats_path,
            expected_rows=MSMARCO_TRAIN_CAP,
        )
        print(f"[baselines] loaded source floats from {source_floats_path}", flush=True)
        return values
    cfg = load_config(config_path)
    key = reference_cache_key(
        encoder_name=cfg.model.encoder_name,
        dataset="msmarco",
        split=cfg.data.eval_split,
        side="doc",
        prefix=cfg.data.doc_prefix,
        max_length=cfg.optim.max_doc_length,
        pooling=cfg.model.pooling,
        similarity=cfg.model.similarity,
        autocast_dtype=cfg.optim.eval_autocast_dtype,
    )
    path = reference_cache_path(cfg.eval.reference_float_cache_dir, key)
    loaded = load_reference_floats(path, key)
    if loaded is None:
        raise FileNotFoundError(f"MSMARCO doc reference-float cache missing at {path}")
    _ids, d_f = loaded
    d_np = d_f.numpy().astype(np.float32)
    if d_np.shape[0] > MSMARCO_TRAIN_CAP:
        rng = np.random.RandomState(SUBSAMPLE_SEED)
        sel = rng.choice(d_np.shape[0], size=MSMARCO_TRAIN_CAP, replace=False)
        d_np = d_np[sel]
    print(f"[baselines] loaded {d_np.shape[0]} MSMARCO source doc floats", flush=True)
    return d_np


# ---------------------------------------------------------------------------
# Backbone float extraction
# ---------------------------------------------------------------------------
def encode_backbone_floats(trainer: MHRTrainer, side: str) -> tuple[list[str], Tensor]:
    # A cache hit inside _encode_one_side still runs the hash model over every doc; skip it.
    try:
        return load_cached_backbone_floats(trainer, side)
    except (FileNotFoundError, ValueError) as exc:  # cold or stale cache: recompute, but say why
        print(f"[baselines] backbone float cache miss for {side}: {exc}; encoding", flush=True)
    trainer.model.eval()
    bs = trainer._eval_batch_size()
    if side == "query":
        batches = trainer.data.iter_eval_query_batches(bs)
        expected_ids = list(trainer.data.eval_queries.keys())
        num_batches = math.ceil(len(trainer.data.eval_queries) / bs)
    else:
        batches = trainer.data.iter_eval_doc_batches(
            bs, length_bucketing=trainer.cfg.optim.eval_doc_length_bucketing
        )
        expected_ids = list(trainer.data.doc_ids)
        num_batches = math.ceil(len(trainer.data.doc_ids) / bs)
    with torch.no_grad():
        ids, floats, _hashes = trainer._encode_one_side(
            side=side,
            batches=batches,
            num_batches=num_batches,
            expected_ids=expected_ids,
            use_reference_floats=True,
            uses_cosine=True,
            verbose_every=10**9,
        )
    return ids, floats.float().contiguous()


def load_cached_backbone_floats(trainer: MHRTrainer, side: str) -> tuple[list[str], Tensor]:
    """Load reference floats without running the unrelated hash model."""
    cfg = trainer.cfg
    ids = list(trainer.data.eval_queries if side == "query" else trainer.data.doc_ids)
    key = reference_cache_key(
        encoder_name=cfg.model.encoder_name,
        dataset=cfg.data.dataset,
        split=cfg.data.eval_split,
        side=side,
        prefix=cfg.data.query_prefix if side == "query" else cfg.data.doc_prefix,
        max_length=(
            cfg.optim.max_query_length if side == "query" else cfg.optim.max_doc_length
        ),
        pooling=cfg.model.pooling,
        similarity=cfg.model.similarity,
        autocast_dtype=cfg.optim.eval_autocast_dtype,
    )
    path = reference_cache_path(cfg.eval.reference_float_cache_dir, key)
    loaded = load_reference_floats(path, key)
    if loaded is None:
        raise FileNotFoundError(f"Reference-float cache missing at {path}")
    cached_ids, floats = loaded
    ordered = rows_for_ids(cached_ids, floats, ids)
    if ordered is None:
        raise ValueError(f"Reference-float cache ID mismatch at {path}")
    return ids, ordered.float().contiguous()


# ---------------------------------------------------------------------------
# NDCG + Recall helpers
# ---------------------------------------------------------------------------
def evaluate_topk(
    scores: np.ndarray,
    indices: np.ndarray,
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 100,
) -> dict[str, float]:
    results: dict[str, dict[str, float]] = {}
    for qi, qid in enumerate(qids):
        results[qid] = {
            dids[int(doc_idx)]: float(scores[qi, rank])
            for rank, doc_idx in enumerate(indices[qi, :k])
            if doc_idx >= 0
        }
    ndcg, _map, recall, _precision = EvaluateRetrieval.evaluate(qrels, results, [10, k])
    return {
        "ndcg@10": float(ndcg["NDCG@10"]),
        f"recall@{k}": float(recall[f"Recall@{k}"]),
    }


# ---------------------------------------------------------------------------
# PQ / OPQ (source-fitted, zero-shot)
# ---------------------------------------------------------------------------
def build_source_pq_opq(
    source_floats: np.ndarray,
    dim: int,
    m: int,
    nbits: int = 8,
) -> tuple[faiss.IndexPQ, faiss.Index]:
    """Fit PQ and OPQ on source_floats. Returns (pq_index, opq_index)."""
    # PQ
    pq = faiss.IndexPQ(dim, m, nbits, faiss.METRIC_INNER_PRODUCT)
    pq.train(source_floats)
    # OPQ
    opq = faiss.index_factory(dim, f"OPQ{m},PQ{m}", faiss.METRIC_INNER_PRODUCT)
    opq.train(source_floats)
    return pq, opq


def eval_pq_opq_dataset(
    pq_template: faiss.IndexPQ,
    opq_template: faiss.Index,
    d_np: np.ndarray,
    q_np: np.ndarray,
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, dict[str, float]]:
    """Evaluate source-fitted PQ/OPQ on one target dataset."""
    import copy

    pq_idx = copy.deepcopy(pq_template)
    pq_idx.reset()
    pq_idx.add(d_np)
    opq_idx = copy.deepcopy(opq_template)
    opq_idx.reset()
    opq_idx.add(d_np)

    results: dict[str, dict[str, float]] = {}
    for name, idx in [("pq", pq_idx), ("opq", opq_idx)]:
        kk = min(TOPK, idx.ntotal)
        if GPU_SCAN is None:
            scores, indices = idx.search(q_np, kk)
        else:
            # inner-product ADC equals q . decode(code) (OPQ's rotation is orthogonal),
            # so a GPU matmul over the decoded codes gives the same ranking as idx.search
            recon = torch.from_numpy(idx.reconstruct_n(0, idx.ntotal)).to(GPU_SCAN)
            vals, ids_t = MHRTrainer._chunked_topk(torch.from_numpy(q_np).to(GPU_SCAN), recon, kk)
            scores, indices = vals.cpu().numpy(), ids_t.cpu().numpy()
            del recon
        results[name] = evaluate_topk(scores, indices, qids, dids, qrels, k=TOPK)
    return results


# ---------------------------------------------------------------------------
# ITQ (classic, source-fitted)
# ---------------------------------------------------------------------------
def fit_source_itq(
    source_floats: np.ndarray, b: int, n_iter: int = 50, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ITQ on source: returns (mean, W, R) where W=[dim,b] PCA, R=[b,b] rotation."""
    rng = np.random.RandomState(seed)
    mean = source_floats.mean(axis=0, keepdims=True)
    dc = source_floats - mean
    cov = dc.T @ dc
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:b]
    W = eigvecs[:, order]  # [dim, b]
    V = dc @ W  # [N, b]
    R = np.linalg.qr(rng.randn(b, b))[0]
    for _ in range(n_iter):
        Z = V @ R
        B = np.sign(Z)
        B[B == 0] = 1.0
        U, _s, Vt = np.linalg.svd(B.T @ V)
        R = Vt.T @ U.T
    return mean, W, R


def apply_itq(x: np.ndarray, mean: np.ndarray, W: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Apply source-fitted ITQ to target embeddings."""
    V = (x - mean) @ W  # [N, b]
    codes = np.sign(V @ R).astype(np.float32)
    codes[codes == 0] = 1.0
    return codes


def pack_binary_codes(
    x: np.ndarray,
    mean: np.ndarray,
    W: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    """Project one bounded chunk and pack signs to one bit per dimension."""
    projected = ((x - mean) @ W) @ R
    return np.ascontiguousarray(np.packbits(projected > 0, axis=1))


def eval_binary_hash(
    d_np: np.ndarray,
    q_np: np.ndarray,
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, int]],
    params: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Exact Hamming search without materializing the full Q-by-D score matrix."""
    mean, W, R = params
    bits = int(W.shape[1])
    if bits % 8:
        raise ValueError(f"Binary dimension must be byte-aligned, got {bits}")
    index = faiss.IndexBinaryFlat(bits)
    for start in range(0, len(d_np), BINARY_ENCODE_CHUNK_SIZE):
        stop = min(start + BINARY_ENCODE_CHUNK_SIZE, len(d_np))
        index.add(pack_binary_codes(d_np[start:stop], mean, W, R))
    query_codes = pack_binary_codes(q_np, mean, W, R)
    kk = min(TOPK, index.ntotal)
    distances, indices = index.search(query_codes, kk)
    return evaluate_topk(
        -distances.astype(np.float64),
        indices.astype(np.int64),
        qids,
        dids,
        qrels,
        k=TOPK,
    )


def eval_itq_lsh_dataset(
    d_np: np.ndarray,
    q_np: np.ndarray,
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, int]],
    itq_params: dict[int, tuple],
    lsh_params: dict[int, tuple],
    superbit_params: dict[int, tuple],
    budgets: list[int],
) -> dict[str, dict[str, float]]:
    """Evaluate binary hashing baselines at multiple bit budgets."""
    results: dict[str, dict[str, float]] = {}
    for budget in budgets:
        b = budget * 8
        if b in itq_params:
            results[f"itq_{budget}B"] = eval_binary_hash(
                d_np,
                q_np,
                qids,
                dids,
                qrels,
                itq_params[b],
            )

        if b in lsh_params:
            results[f"lsh_{budget}B"] = eval_binary_hash(
                d_np,
                q_np,
                qids,
                dids,
                qrels,
                lsh_params[b],
            )

        if b in superbit_params:
            results[f"superbit_{budget}B"] = eval_binary_hash(
                d_np,
                q_np,
                qids,
                dids,
                qrels,
                superbit_params[b],
            )
    return results


def build_srp_lsh_params(
    dimension: int, budgets: list[int], seed: int = 123
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build nested signed-random-projection hashes for angular distance."""
    rng = np.random.default_rng(seed)
    max_bits = max(budgets) * 8
    projection = rng.standard_normal((dimension, max_bits), dtype=np.float32)
    mean = np.zeros((1, dimension), dtype=np.float32)
    return {
        budget * 8: (
            mean,
            projection[:, : budget * 8],
            np.eye(budget * 8, dtype=np.float32),
        )
        for budget in budgets
    }


def build_superbit_params(
    dimension: int, budgets: list[int], seed: int = 123
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build nested Super-Bit hashes from one random orthonormal frame."""
    max_bits = max(budgets) * 8
    if max_bits > dimension:
        raise ValueError(f"Super-Bit requires bits <= dimension, got {max_bits} > {dimension}")
    rng = np.random.default_rng(seed)
    projection, _ = np.linalg.qr(
        rng.standard_normal((dimension, max_bits), dtype=np.float32), mode="reduced"
    )
    mean = np.zeros((1, dimension), dtype=np.float32)
    return {
        budget * 8: (
            mean,
            projection[:, : budget * 8],
            np.eye(budget * 8, dtype=np.float32),
        )
        for budget in budgets
    }


# ---------------------------------------------------------------------------
# Per-dataset evaluation
# ---------------------------------------------------------------------------
def eval_dataset(
    dataset: str,
    device: torch.device,
    config_path: str,
    pq_templates: dict[int, tuple[faiss.IndexPQ, faiss.Index]] | None,
    itq_params: dict[int, tuple] | None,
    methods: set[str],
) -> dict[str, Any]:
    cfg = load_config(config_path)
    cfg.data.dataset = dataset
    trainer = MHRTrainer(cfg, device=str(device), for_training=False)

    if methods <= {"lsh", "superbit"}:
        qids, q_f = load_cached_backbone_floats(trainer, "query")
        dids, d_f = load_cached_backbone_floats(trainer, "doc")
    else:
        qids, q_f = encode_backbone_floats(trainer, "query")
        dids, d_f = encode_backbone_floats(trainer, "doc")
    qrels = trainer.data.eval_qrels
    q_np = q_f.numpy().astype(np.float32)
    d_np = d_f.numpy().astype(np.float32)

    out: dict[str, Any] = {
        "dataset": dataset,
        "n_docs": len(dids),
        "n_queries": len(qids),
        "embedding_dimension": int(q_f.shape[1]),
    }

    if not methods <= {"lsh", "superbit"}:
        q_gpu = q_f.to(device)
        d_gpu = d_f.to(device)
        kk = min(TOPK, d_gpu.shape[0])
        vals, idx = MHRTrainer._chunked_topk(q_gpu, d_gpu, kk)
        float_metrics = evaluate_topk(
            vals.cpu().numpy(), idx.cpu().numpy(), qids, dids, qrels, k=TOPK
        )
        out["float"] = float_metrics
        print(
            f"  [{dataset}] float: NDCG@10={float_metrics['ndcg@10']:.4f} "
            f"Recall@100={float_metrics['recall@100']:.4f}",
            flush=True,
        )
        del q_gpu, d_gpu

    # PQ/OPQ
    if {"pq", "opq"} & methods and pq_templates:
        out["pq_opq"] = {}
        for m_byte in BUDGET_BYTES:
            m_sub = m_byte  # 8 bits per subquantizer, 1 byte each
            if m_sub not in pq_templates:
                continue
            pq_t, opq_t = pq_templates[m_sub]
            m_results = eval_pq_opq_dataset(pq_t, opq_t, d_np, q_np, qids, dids, qrels)
            out["pq_opq"][str(m_byte)] = m_results
            print(
                f"  [{dataset}] {m_byte}B PQ: NDCG@10={m_results['pq']['ndcg@10']:.4f} "
                f"R@100={m_results['pq']['recall@100']:.4f}  "
                f"OPQ: NDCG@10={m_results['opq']['ndcg@10']:.4f} "
                f"R@100={m_results['opq']['recall@100']:.4f}",
                flush=True,
            )

    # Binary hashing baselines
    if {"itq", "lsh", "superbit"} & methods:
        out["binary"] = eval_itq_lsh_dataset(
            d_np,
            q_np,
            qids,
            dids,
            qrels,
            itq_params=itq_params or {},
            lsh_params=(
                build_srp_lsh_params(d_np.shape[1], BUDGET_BYTES)
                if "lsh" in methods
                else {}
            ),
            superbit_params=(
                build_superbit_params(d_np.shape[1], BUDGET_BYTES)
                if "superbit" in methods
                else {}
            ),
            budgets=BUDGET_BYTES,
        )
        for k, v in out["binary"].items():
            print(
                f"  [{dataset}] {k}: NDCG@10={v['ndcg@10']:.4f} R@100={v['recall@100']:.4f}",
                flush=True,
            )

    del trainer, q_f, d_f
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--source-floats")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    parser.add_argument(
        "--methods",
        default="pq,opq,itq,lsh,superbit",
        help="Comma-separated: pq,opq,itq,lsh,superbit",
    )
    parser.add_argument("--out", default="outputs/results/paper_baselines.json")
    parser.add_argument("--gpu-scan", action="store_true", help="score PQ/OPQ by GPU matmul over decoded codes")
    args = parser.parse_args()
    global GPU_SCAN
    GPU_SCAN = torch.device(args.device) if args.gpu_scan else None

    device = torch.device(args.device)
    methods = set(args.methods.split(","))
    print(
        f"[baselines] device={args.device} methods={methods} datasets={args.datasets}", flush=True
    )

    # ---- Fit source models ----
    pq_templates: dict[int, tuple[faiss.IndexPQ, faiss.Index]] | None = None
    itq_params: dict[int, tuple] | None = None

    source_floats = None
    need_source = bool({"pq", "opq", "itq"} & methods)
    if need_source:
        source_floats = load_msmarco_doc_floats(args.config, args.source_floats)
        dim = source_floats.shape[1]

    if {"pq", "opq"} & methods:
        pq_templates = {}
        for m_byte in BUDGET_BYTES:
            if dim % m_byte != 0:
                continue
            t0 = time.time()
            pq_t, opq_t = build_source_pq_opq(source_floats, dim, m_byte)
            pq_templates[m_byte] = (pq_t, opq_t)
            print(
                f"[baselines] fitted PQ{m_byte}/OPQ{m_byte} on "
                f"{source_floats.shape[0]} MSMARCO vectors "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    if "itq" in methods:
        itq_params = {}
        for m_byte in BUDGET_BYTES:
            b = m_byte * 8
            t0 = time.time()
            mean, W, R = fit_source_itq(source_floats, b)
            itq_params[b] = (mean, W, R)
            print(
                f"[baselines] fitted ITQ-{b} on MSMARCO ({time.time() - t0:.1f}s)",
                flush=True,
            )

    # ---- Per-dataset evaluation ----
    per_dataset: list[dict[str, Any]] = []
    for ds in args.datasets:
        t0 = time.time()
        ds_result = eval_dataset(ds, device, args.config, pq_templates, itq_params, methods)
        per_dataset.append(ds_result)
        print(f"  [{ds}] done ({time.time() - t0:.1f}s)", flush=True)

    # ---- Aggregate macros ----
    report: dict[str, Any] = {
        "_meta": {
            "experiment": "paper_baselines",
            "config": args.config,
            "encoder_name": load_config(args.config).model.encoder_name,
            "methods": sorted(methods),
            "datasets": args.datasets,
            "protocol": (
                "PQ/OPQ/ITQ source-fitted on 20K MSMARCO; "
                "SRP-LSH/Super-Bit data-independent; zero-shot on BEIR"
            ),
            "budgets_bytes": BUDGET_BYTES,
        },
        "per_dataset": per_dataset,
    }

    # Compute macro averages
    macros: dict[str, dict[str, float]] = {}

    # Float ceiling
    if all("float" in d for d in per_dataset):
        float_ndcg = [d["float"]["ndcg@10"] for d in per_dataset]
        float_recall = [d["float"]["recall@100"] for d in per_dataset]
        macros["float"] = {
            "ndcg@10": round(sum(float_ndcg) / len(float_ndcg), 4),
            "recall@100": round(sum(float_recall) / len(float_recall), 4),
        }

    # PQ/OPQ per budget
    if {"pq", "opq"} & methods:
        for m_byte in BUDGET_BYTES:
            for name in ["pq", "opq"]:
                ndcgs = []
                recalls = []
                for d in per_dataset:
                    entry = d.get("pq_opq", {}).get(str(m_byte), {}).get(name)
                    if entry:
                        ndcgs.append(entry["ndcg@10"])
                        recalls.append(entry["recall@100"])
                if ndcgs:
                    macros[f"{name}_{m_byte}B"] = {
                        "ndcg@10": round(sum(ndcgs) / len(ndcgs), 4),
                        "recall@100": round(sum(recalls) / len(recalls), 4),
                    }

    # Binary hashing baselines
    for prefix in ["itq", "lsh", "superbit"]:
        if prefix in methods:
            for m_byte in BUDGET_BYTES:
                ndcgs = []
                recalls = []
                for d in per_dataset:
                    entry = d.get("binary", {}).get(f"{prefix}_{m_byte}B")
                    if entry:
                        ndcgs.append(entry["ndcg@10"])
                        recalls.append(entry["recall@100"])
                if ndcgs:
                    macros[f"{prefix}_{m_byte}B"] = {
                        "ndcg@10": round(sum(ndcgs) / len(ndcgs), 4),
                        "recall@100": round(sum(recalls) / len(recalls), 4),
                    }

    report["macro"] = macros

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[baselines] saved -> {out_path.resolve()}", flush=True)

    # Print summary table
    print("\n" + "=" * 90)
    print("PAPER BASELINES SUMMARY (NDCG@10 / Recall@100)")
    print("=" * 90)
    header = f"{'Method':<18} {'Bytes':>6}"
    for ds in args.datasets:
        header += f" {ds:>11}"
    header += f" {'MacroNDCG':>10} {'MacroR@100':>10}"
    print(header)
    print("-" * 90)

    if "float" in macros:
        float_parts = [f"{d['float']['ndcg@10']:.4f}" for d in per_dataset]
        embedding_dimensions = {int(d["embedding_dimension"]) for d in per_dataset}
        if len(embedding_dimensions) != 1:
            raise ValueError(
                f"Datasets produced inconsistent embedding dimensions: {embedding_dimensions}"
            )
        float_bytes = embedding_dimensions.pop() * 4
        print(
            f"{'Float':<18} {float_bytes:>6} "
            + " ".join(f"{v:>11}" for v in float_parts)
            + f" {macros['float']['ndcg@10']:>10.4f} {macros['float']['recall@100']:>10.4f}"
        )

    for prefix in ["pq", "opq", "itq", "lsh"]:
        for m_byte in BUDGET_BYTES:
            key = f"{prefix}_{m_byte}B"
            if key not in macros:
                continue
            parts = []
            for d in per_dataset:
                if prefix in ["pq", "opq"]:
                    entry = d.get("pq_opq", {}).get(str(m_byte), {}).get(prefix)
                else:
                    entry = d.get("binary", {}).get(f"{prefix}_{m_byte}B")
                parts.append(f"{entry['ndcg@10']:.4f}" if entry else "       N/A")
            print(
                f"{key:<18} {m_byte:>6} "
                + " ".join(f"{v:>11}" for v in parts)
                + f" {macros[key]['ndcg@10']:>10.4f} {macros[key]['recall@100']:>10.4f}"
            )

    print("=" * 90)


if __name__ == "__main__":
    main()
