"""Extended coarse-filter + float-rerank sweep for paper line charts.

Compares MHR nested codes (8B/16B/32B) vs PQ source-fitted codes as first-stage
coarse filters. For each budget, scans ALL documents with the compact signal,
takes the top K candidates (swept from 50 to 5000), and reranks them with the
original frozen backbone float embeddings. Reports NDCG@10 and Recall@100 at
each coarse depth.

Output: per-dataset JSON + a summary suitable for line chart plotting.

Usage:
    uv run python scripts/systems/mhr_rerank_sweep.py --device cuda:0 \
        --config configs/direct_nested_bge.yaml \
        --datasets quora nq hotpotqa dbpedia-entity fever trec-covid climate-fever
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

from mhr.search.indices import build_mhr_asym_pq
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import load_config
from mhr.trainer import MHRTrainer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PAPER_DATASETS = [
    "quora", "nq", "hotpotqa", "dbpedia-entity",
    "fever", "trec-covid", "climate-fever",
]
BUDGET_BYTES = [8, 16, 32]
# Dense sweep for line chart, plus key depths
COARSE_DEPTHS = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]
MSMARCO_TRAIN_CAP = 20_000
SUBSAMPLE_SEED = 42


# ---------------------------------------------------------------------------
# Backbone float extraction
# ---------------------------------------------------------------------------
def encode_backbone_floats(
    trainer: MHRTrainer, side: str
) -> tuple[list[str], Tensor]:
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


# ---------------------------------------------------------------------------
# MHR encoding (binary logits + packed codes)
# ---------------------------------------------------------------------------
def encode_mhr_side(
    trainer: MHRTrainer, side: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (ids, z_b_logits [N, 256], packed_codes [N, 32])."""
    trainer.model.eval()
    bs = trainer._eval_batch_size()
    if side == "query":
        batches = trainer.data.iter_eval_query_batches(bs)
    else:
        batches = trainer.data.iter_eval_doc_batches(
            bs, length_bucketing=trainer.cfg.optim.eval_doc_length_bucketing
        )
    ids_all, logits_chunks, codes_chunks = [], [], []
    with torch.no_grad():
        for chunk_ids, input_ids, attention_mask in batches:
            input_ids = input_ids.to(trainer.device)
            attention_mask = attention_mask.to(trainer.device)
            with trainer._eval_autocast():
                _emb, z_b, _z_f = trainer.model.encode_with_binary_logits(
                    input_ids, attention_mask
                )
            ids_all.extend(chunk_ids)
            z_np = z_b.float().cpu().numpy().copy()
            logits_chunks.append(z_np)
            codes_chunks.append(np.packbits((z_np > 0).astype(np.uint8), axis=1))
    return (
        ids_all,
        np.concatenate(logits_chunks),
        np.concatenate(codes_chunks),
    )


# ---------------------------------------------------------------------------
# PQ source-fitted codebook
# ---------------------------------------------------------------------------
def build_source_pq(
    source_floats: np.ndarray, dim: int, m: int
) -> faiss.IndexPQ:
    pq = faiss.IndexPQ(dim, m, 8, faiss.METRIC_INNER_PRODUCT)
    pq.train(source_floats)
    return pq


def load_source_floats(trainer: MHRTrainer) -> np.ndarray:
    """Load MSMARCO doc floats from reference cache for PQ codebook fitting."""
    from mhr.reference_cache import (
        load_reference_floats,
        reference_cache_key,
        reference_cache_path,
    )
    cfg = trainer.cfg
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
        raise FileNotFoundError(f"MSMARCO reference floats missing at {path}")
    _ids, d_f = loaded
    d_np = d_f.numpy().astype(np.float32)
    if d_np.shape[0] > MSMARCO_TRAIN_CAP:
        rng = np.random.RandomState(SUBSAMPLE_SEED)
        sel = rng.choice(d_np.shape[0], size=MSMARCO_TRAIN_CAP, replace=False)
        d_np = d_np[sel]
    return d_np


# ---------------------------------------------------------------------------
# Rerank curve
# ---------------------------------------------------------------------------
def evaluate_rerank_curve(
    q_float: np.ndarray,
    d_float: np.ndarray,
    coarse_indices: np.ndarray,  # [Nq, max_depth]
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, int]],
    depths: list[int],
) -> dict[str, dict[str, float]]:
    """For each depth, rerank top-K candidates with float embeddings."""
    # Precompute exact float scores for all candidates (up to max depth)
    max_k = coarse_indices.shape[1]
    exact_scores = np.empty((len(qids), max_k), dtype=np.float32)
    for qi in range(len(qids)):
        exact_scores[qi] = d_float[coarse_indices[qi]] @ q_float[qi]

    output: dict[str, dict[str, float]] = {}
    for depth in depths:
        k = min(depth, max_k)
        scores_k = exact_scores[:, :k]
        cands_k = coarse_indices[:, :k]
        # Top-10 from reranked set
        n_out = min(10, k)
        local = np.argpartition(scores_k, -n_out, axis=1)[:, -n_out:]
        top_scores = np.take_along_axis(scores_k, local, axis=1)
        order = np.argsort(top_scores, axis=1)[:, ::-1]
        local = np.take_along_axis(local, order, axis=1)
        reranked_ids = np.take_along_axis(cands_k, local, axis=1)
        reranked_scores = np.take_along_axis(scores_k, local, axis=1)

        results: dict[str, dict[str, float]] = {}
        for qi, qid in enumerate(qids):
            results[qid] = {
                dids[int(doc_idx)]: float(reranked_scores[qi, rank])
                for rank, doc_idx in enumerate(reranked_ids[qi, :10])
                if doc_idx >= 0
            }
        ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(
            qrels, results, [10, 100]
        )
        output[str(depth)] = {
            "ndcg@10": float(ndcg["NDCG@10"]),
            "recall@10": float(recall["Recall@10"]),
            "recall@100": float(recall["Recall@100"]),
        }
    return output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="run config; checkpoint = output_dir/model_last.pt unless --checkpoint")
    parser.add_argument("--checkpoint", default=None, help="explicit checkpoint override (must exist)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGET_BYTES)
    parser.add_argument("--depths", nargs="+", type=int, default=COARSE_DEPTHS)
    parser.add_argument("--source-floats", default=None, help="npy of MS MARCO doc floats for PQ fitting; default: reference cache")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default="outputs/results/rerank_sweep.json")
    args = parser.parse_args()

    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    max_depth = max(args.depths)

    print(f"[rerank_sweep] device={args.device} budgets={args.budgets} "
          f"depths={args.depths} datasets={args.datasets}", flush=True)

    _cfg0 = load_config(args.config)
    _meta_ckpt = resolve_eval_checkpoint(_cfg0.output_dir, override=args.checkpoint)
    report: dict[str, Any] = {
        "_meta": {
            "experiment": "mhr_coarse_filter_rerank_sweep",
            "config": args.config,
            "checkpoint": str(_meta_ckpt),
            "budgets_bytes": args.budgets,
            "depths": args.depths,
            "scope": "MHR nested codes vs PQ as first-stage filter + float rerank",
        },
        "datasets": {},
    }

    # Fit PQ codebooks once on MSMARCO source
    source_floats = None
    pq_templates: dict[int, faiss.IndexPQ] = {}
    cfg = load_config(args.config)
    cfg.data.dataset = "msmarco"  # dummy for source loading
    if args.source_floats:
        source_floats = np.ascontiguousarray(np.load(args.source_floats), dtype=np.float32)
    else:
        source_floats = load_source_floats(MHRTrainer(cfg, device=str(device), for_training=False))
    dim = source_floats.shape[1]
    print(f"[rerank_sweep] loaded {source_floats.shape[0]} MSMARCO source floats",
          flush=True)
    for budget in args.budgets:
        t0 = time.time()
        pq_templates[budget] = build_source_pq(source_floats, dim, budget)
        print(f"[rerank_sweep] fitted PQ-{budget}B ({time.time()-t0:.1f}s)",
              flush=True)
    torch.cuda.empty_cache()

    for dataset in args.datasets:
        t0 = time.time()
        print(f"\n[rerank_sweep] === {dataset} ===", flush=True)

        # Load trainer for this dataset
        cfg = load_config(args.config)
        cfg.data.dataset = dataset
        trainer = MHRTrainer(cfg, device=str(device), for_training=False)
        resolved = resolve_eval_checkpoint(
            cfg.output_dir,
            override=args.checkpoint,
        )
        trainer.load_checkpoint(resolved)

        # Encode
        print(f"[{dataset}] encoding queries and documents...", flush=True)
        qids, q_zb, _ = encode_mhr_side(trainer, "query")
        dids, d_zb, d_packed = encode_mhr_side(trainer, "doc")
        fqids, q_float_t = encode_backbone_floats(trainer, "query")
        fdids, d_float_t = encode_backbone_floats(trainer, "doc")
        qrels = trainer.data.eval_qrels

        q_float = np.ascontiguousarray(q_float_t.numpy(), dtype=np.float32)
        d_float = np.ascontiguousarray(d_float_t.numpy(), dtype=np.float32)
        q_zb_np = np.ascontiguousarray(q_zb, dtype=np.float32)

        # Float ceiling
        from mhr.containment import blockwise_topk
        q_float_gpu = q_float_t.to(device)
        d_float_gpu = d_float_t.to(device)
        exact_scores, exact_top10 = blockwise_topk(
            q_float_gpu, d_float_gpu, 10,
            query_chunk_size=64, document_chunk_size=131_072,
        )
        float_ndcg, _, float_recall, _ = EvaluateRetrieval.evaluate(
            qrels,
            {
                qid: {dids[int(idx)]: float(score)
                      for score, idx in zip(exact_scores[qi, :10].cpu().numpy(),
                                           exact_top10[qi, :10].cpu().numpy())
                      if idx >= 0}
                for qi, qid in enumerate(qids)
            },
            [10, 100],
        )
        float_ndcg_val = float(float_ndcg["NDCG@10"])
        float_recall_val = float(float_recall["Recall@100"])
        print(f"[{dataset}] float ceiling: NDCG@10={float_ndcg_val:.4f} "
              f"Recall@100={float_recall_val:.4f}", flush=True)
        del q_float_gpu, d_float_gpu
        torch.cuda.empty_cache()

        ds_result: dict[str, Any] = {
            "n_docs": len(dids),
            "n_queries": len(qids),
            "float_ceiling": {
                "ndcg@10": float_ndcg_val,
                "recall@100": float_recall_val,
            },
            "budgets": {},
        }

        for budget in args.budgets:
            bits = budget * 8
            print(f"[{dataset}] {budget}B ({bits}-bit) sweep...", flush=True)

            # MHR: build asymmetric index, scan all docs
            mhr_idx, _ = build_mhr_asym_pq(d_packed, bits)
            t0_search = time.time()
            mhr_scores, mhr_indices = mhr_idx.search(
                q_zb_np[:, :bits].astype(np.float32), max_depth
            )
            mhr_search_ms = (time.time() - t0_search) * 1000.0 / len(qids)

            # MHR compact-only quality (top-100, no rerank)
            mhr_compact_scores = np.asarray(mhr_scores)
            mhr_compact_idx = np.asarray(mhr_indices)
            mhr_compact: dict[str, dict[str, float]] = {}
            for qi, qid in enumerate(qids):
                mhr_compact[qid] = {
                    dids[int(doc_idx)]: float(mhr_compact_scores[qi, rank])
                    for rank, doc_idx in enumerate(mhr_compact_idx[qi, :100])
                    if doc_idx >= 0
                }
            compact_ndcg, _, compact_recall, _ = EvaluateRetrieval.evaluate(
                qrels, mhr_compact, [10, 100]
            )

            # MHR rerank curve
            mhr_rerank = evaluate_rerank_curve(
                q_float, d_float, mhr_indices, qids, dids, qrels, args.depths
            )

            # PQ: build source-fitted index, scan all docs
            pq_idx = faiss.clone_index(pq_templates[budget])
            pq_idx.reset()
            pq_idx.add(d_float)
            t0_search = time.time()
            pq_scores, pq_indices = pq_idx.search(q_float, max_depth)
            pq_search_ms = (time.time() - t0_search) * 1000.0 / len(qids)

            # PQ compact-only quality
            pq_compact: dict[str, dict[str, float]] = {}
            for qi, qid in enumerate(qids):
                pq_compact[qid] = {
                    dids[int(doc_idx)]: float(pq_scores[qi, rank])
                    for rank, doc_idx in enumerate(pq_indices[qi, :100])
                    if doc_idx >= 0
                }
            pq_c_ndcg, _, pq_c_recall, _ = EvaluateRetrieval.evaluate(
                qrels, pq_compact, [10, 100]
            )

            # PQ rerank curve
            pq_rerank = evaluate_rerank_curve(
                q_float, d_float, pq_indices, qids, dids, qrels, args.depths
            )

            ds_result["budgets"][str(budget)] = {
                "bits": bits,
                "mhr": {
                    "compact_ndcg@10": float(compact_ndcg["NDCG@10"]),
                    "compact_recall@100": float(compact_recall["Recall@100"]),
                    "search_ms_per_query": round(mhr_search_ms, 4),
                    "rerank_curve": mhr_rerank,
                },
                "pq": {
                    "compact_ndcg@10": float(pq_c_ndcg["NDCG@10"]),
                    "compact_recall@100": float(pq_c_recall["Recall@100"]),
                    "search_ms_per_query": round(pq_search_ms, 4),
                    "rerank_curve": pq_rerank,
                },
            }

            deepest = str(max(args.depths))
            print(
                f"[{dataset}] {budget}B: "
                f"MHR compact={float(compact_ndcg['NDCG@10']):.4f} "
                f"rerank@{deepest}={mhr_rerank[deepest]['ndcg@10']:.4f} "
                f"| PQ compact={float(pq_c_ndcg['NDCG@10']):.4f} "
                f"rerank@{deepest}={pq_rerank[deepest]['ndcg@10']:.4f} "
                f"| ceiling={float_ndcg_val:.4f}",
                flush=True,
            )

        report["datasets"][dataset] = ds_result
        del trainer
        torch.cuda.empty_cache()
        print(f"[{dataset}] done ({time.time()-t0:.1f}s)", flush=True)

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[rerank_sweep] saved -> {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
