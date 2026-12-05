"""Compare target/source PQ and MHR inside LEANN's HNSW pruning loop.

The patched LEANN backend receives two query vectors: the frozen 768-d vector
for exact HNSW distances and a separate PQ/MHR vector used only by the compact
neighbor-selection LUT. Both methods share the exact graph and all search
parameters. Exact document vectors remain in memory in this controlled
algorithmic benchmark, so the reported latency excludes encoder/ZMQ
recomputation while the backend's exact-distance counter gives recomputations.

Apply ``patches/leann_hnsw_dual_query.patch`` to LEANN commit 7a34d885
(Faiss submodule f7082dc4), build its HNSW backend, and provide the Python
installation through ``--leann-install`` or ``LEANN_HNSW_INSTALL``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

import faiss
import numpy as np
import torch
from beir.retrieval.evaluation import EvaluateRetrieval
from mhr_ivf_multidataset import load_source_floats

from mhr.search.leann import (
    analytic_mhr_pivots,
    faiss_pq_pivots,
    pruning_queries,
    pruning_strategy_parameters,
    write_diskann_pivots,
    write_simple_codes,
)
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import load_config
from mhr.reference_cache import (
    load_reference_floats,
    reference_cache_key,
    reference_cache_path,
    rows_for_ids,
)
from mhr.trainer import MHRTrainer


def _load_leann_faiss(install_root: Path) -> Any:
    sys.path.insert(0, str(install_root))
    from leann_backend_hnsw import faiss as leann_faiss  # pyright: ignore[reportMissingImports]

    return leann_faiss


def _evaluate(
    scores: np.ndarray,
    indices: np.ndarray,
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    results = {
        qid: {
            dids[int(doc_idx)]: float(scores[qi, rank])
            for rank, doc_idx in enumerate(indices[qi])
            if doc_idx >= 0
        }
        for qi, qid in enumerate(qids)
    }
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, results, [10, 100])
    return {
        "ndcg@10": float(ndcg["NDCG@10"]),
        "recall@100": float(recall["Recall@100"]),
    }


def _encode_mhr(
    trainer: MHRTrainer,
    side: str,
    bits: int,
) -> tuple[list[str], np.ndarray]:
    trainer.model.eval()
    batch_size = trainer._eval_batch_size()
    if side == "query":
        batches = trainer.data.iter_eval_query_batches(batch_size)
        total = len(trainer.data.eval_queries)
        expected_ids = list(trainer.data.eval_queries)
    else:
        batches = trainer.data.iter_eval_doc_batches(
            batch_size,
            length_bucketing=trainer.cfg.optim.eval_doc_length_bucketing,
        )
        total = len(trainer.data.doc_ids)
        expected_ids = list(trainer.data.doc_ids)
    positions = {item_id: index for index, item_id in enumerate(expected_ids)}
    seen = np.zeros(total, dtype=np.bool_)
    if side == "query":
        output = np.empty((total, bits), dtype=np.float32)
    else:
        output = np.empty((total, bits // 8), dtype=np.uint8)
    encoded = 0
    with torch.no_grad():
        for batch_index, (batch_ids, input_ids, attention_mask) in enumerate(batches):
            input_ids = input_ids.to(trainer.device)
            attention_mask = attention_mask.to(trainer.device)
            with trainer._eval_autocast():
                _, logits, _ = trainer.model.encode_with_binary_logits(input_ids, attention_mask)
            values = logits[:, :bits].float().cpu().numpy()
            count = len(batch_ids)
            rows = np.fromiter((positions[item_id] for item_id in batch_ids), dtype=np.int64)
            if seen[rows].any():
                raise RuntimeError(f"duplicate {side} IDs encountered during encoding")
            seen[rows] = True
            if side == "query":
                output[rows] = values
            else:
                output[rows] = np.packbits(
                    (values > 0).astype(np.uint8),
                    axis=1,
                )
            encoded += count
            if batch_index and batch_index % 50 == 0:
                print(f"[encode:{side}] {encoded}/{total}", flush=True)
    if encoded != total or not seen.all():
        raise RuntimeError(f"encoded {encoded} {side} rows, expected {total}")
    return expected_ids, np.ascontiguousarray(output)


def _load_cached_backbone_floats(
    trainer: MHRTrainer,
    side: str,
) -> tuple[list[str], torch.Tensor]:
    if side == "query":
        expected_ids = list(trainer.data.eval_queries)
        prefix = trainer.cfg.data.query_prefix
        max_length = trainer.cfg.optim.max_query_length
    else:
        expected_ids = list(trainer.data.doc_ids)
        prefix = trainer.cfg.data.doc_prefix
        max_length = trainer.cfg.optim.max_doc_length
    key = reference_cache_key(
        encoder_name=trainer.cfg.model.encoder_name,
        dataset=trainer.cfg.data.dataset,
        split=trainer.cfg.data.eval_split,
        side=side,
        prefix=prefix,
        max_length=max_length,
        pooling=trainer.cfg.model.pooling,
        similarity=trainer.cfg.model.similarity,
        autocast_dtype=trainer.cfg.optim.eval_autocast_dtype,
    )
    path = reference_cache_path(trainer.cfg.eval.reference_float_cache_dir, key)
    loaded = load_reference_floats(path, key)
    if loaded is None:
        raise FileNotFoundError(
            f"required frozen-backbone cache is missing or invalid: {path}"
        )
    cached_ids, floats = loaded
    ordered = rows_for_ids(cached_ids, floats, expected_ids)
    if ordered is None:
        raise RuntimeError(f"frozen-backbone cache has an ID mismatch: {path}")
    print(f"[reference_cache] direct {side} load: {path}", flush=True)
    return expected_ids, ordered.float().contiguous()


def _dataset_cache_paths(cache_root: Path, dataset: str, bits: int) -> dict[str, Path]:
    root = cache_root / dataset / f"{bits}bit"
    return {
        "query": root / "mhr_queries.npy",
        "doc": root / "mhr_doc_codes.npy",
        "meta": root / "mhr_meta.json",
    }


def _load_or_encode_mhr(
    trainer: MHRTrainer,
    dataset: str,
    bits: int,
    checkpoint: Path,
    cache_root: Path,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    paths = _dataset_cache_paths(cache_root, dataset, bits)
    expected = {
        "dataset": dataset,
        "bits": bits,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
    }
    if all(paths[key].exists() for key in ("query", "doc", "meta")):
        metadata = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if all(metadata.get(key) == value for key, value in expected.items()):
            print(f"[{dataset}] loading cached MHR queries/codes", flush=True)
            return (
                list(trainer.data.eval_queries),
                list(trainer.data.doc_ids),
                np.load(paths["query"], mmap_mode="r"),
                np.load(paths["doc"], mmap_mode="r"),
            )

    qids, queries = _encode_mhr(trainer, "query", bits)
    dids, codes = _encode_mhr(trainer, "doc", bits)
    paths["query"].parent.mkdir(parents=True, exist_ok=True)
    np.save(paths["query"], queries)
    np.save(paths["doc"], codes)
    paths["meta"].write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return qids, dids, queries, codes


def _load_or_train_pq(
    training_vectors: np.ndarray,
    budget: int,
    path: Path,
) -> faiss.ProductQuantizer:
    if path.exists():
        print(f"[pq] loading {path}", flush=True)
        return faiss.read_ProductQuantizer(str(path))
    pq = faiss.ProductQuantizer(training_vectors.shape[1], budget, 8)
    cast(Any, pq).train(training_vectors)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_ProductQuantizer(pq, str(path))
    return pq


def _pq_codes_batched(
    pq: faiss.ProductQuantizer,
    documents: np.ndarray,
    output_path: Path,
    batch_size: int = 100_000,
) -> np.ndarray:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    codes = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.uint8,
        shape=(len(documents), pq.M),
    )
    for start in range(0, len(documents), batch_size):
        stop = min(start + batch_size, len(documents))
        codes[start:stop] = cast(Any, pq).compute_codes(
            np.ascontiguousarray(documents[start:stop])
        )
        if start and start % 500_000 == 0:
            print(f"[pq-code] {start}/{len(documents)}", flush=True)
    codes.flush()
    return codes


def _load_or_build_graph(
    leann_faiss: Any,
    documents: np.ndarray,
    graph_path: Path,
    *,
    hnsw_m: int,
    ef_construction: int,
) -> Any:
    if graph_path.exists():
        print(f"[graph] loading {graph_path}", flush=True)
        return leann_faiss.read_index(str(graph_path))
    print(f"[graph] building n={len(documents)} d={documents.shape[1]}", flush=True)
    started = time.perf_counter()
    index = leann_faiss.IndexHNSWFlat(
        documents.shape[1],
        hnsw_m,
        leann_faiss.METRIC_INNER_PRODUCT,
    )
    index.hnsw.efConstruction = ef_construction
    index.add(len(documents), leann_faiss.swig_ptr(documents))
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    leann_faiss.write_index(index, str(graph_path))
    print(f"[graph] built in {time.perf_counter() - started:.1f}s", flush=True)
    return index


def _search_chunks(
    leann_faiss: Any,
    index: Any,
    exact_queries: np.ndarray,
    approximate_queries: np.ndarray,
    *,
    top_k: int,
    ef_search: int,
    prune_ratio: float,
    pruning_strategy: str,
    chunk_size: int,
    timing_trials: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    params = leann_faiss.SearchParametersHNSW()
    params.efSearch = ef_search
    params.pq_pruning_ratio = prune_ratio
    params.check_relative_distance = True
    params.local_prune, params.send_neigh_times_ratio = pruning_strategy_parameters(
        pruning_strategy
    )
    params.batch_size = 0
    scores = np.empty((len(exact_queries), top_k), dtype=np.float32)
    labels = np.empty((len(exact_queries), top_k), dtype=np.int64)
    trial_ms: list[float] = []
    trial_exact_counts: list[float] = []
    for trial in range(timing_trials + 1):
        elapsed_total = 0.0
        exact_total = 0
        for start in range(0, len(exact_queries), chunk_size):
            stop = min(start + chunk_size, len(exact_queries))
            exact_chunk = np.ascontiguousarray(exact_queries[start:stop], dtype=np.float32)
            approx_chunk = np.ascontiguousarray(
                approximate_queries[start:stop], dtype=np.float32
            )
            started = time.perf_counter()
            index.search_with_approx(
                len(exact_chunk),
                leann_faiss.swig_ptr(exact_chunk),
                leann_faiss.swig_ptr(approx_chunk),
                approx_chunk.shape[1],
                top_k,
                leann_faiss.swig_ptr(scores[start:stop]),
                leann_faiss.swig_ptr(labels[start:stop]),
                params,
            )
            elapsed_total += time.perf_counter() - started
            exact_total += index.get_last_total_distance_count()
        if trial:
            trial_ms.append((elapsed_total * 1000.0) / len(exact_queries))
            trial_exact_counts.append(exact_total / len(exact_queries))
    timing = {
        "mean_ms_per_query": float(np.mean(trial_ms)),
        "median_ms_per_query": float(np.median(trial_ms)),
        "p95_trial_ms_per_query": float(np.percentile(trial_ms, 95)),
        "mean_exact_distance_computations": float(np.mean(trial_exact_counts)),
    }
    return scores, labels, timing


def _prepare_pruning_files(
    *,
    method: str,
    budget: int,
    documents: np.ndarray,
    mhr_codes: np.ndarray,
    pq: faiss.ProductQuantizer | None,
    artifact_root: Path,
) -> tuple[Path, Path]:
    method_root = artifact_root / f"{method}_{budget}B"
    pivot_path = method_root / "pivots.bin"
    code_path = method_root / "codes.bin"
    if method == "mhr":
        pivots, offsets = analytic_mhr_pivots(budget * 8)
        codes = mhr_codes[:, :budget]
    elif method in {"pq_source", "pq_target"}:
        if pq is None:
            raise ValueError(f"{method} requires a trained ProductQuantizer")
        pivots, offsets = faiss_pq_pivots(
            faiss.vector_to_array(pq.centroids),
            dim=documents.shape[1],
            chunks=budget,
        )
        codes = _pq_codes_batched(pq, documents, method_root / "codes.npy")
    else:
        raise ValueError(f"unknown method: {method}")
    write_diskann_pivots(pivot_path, pivots, offsets)
    write_simple_codes(code_path, codes)
    return pivot_path, code_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["trec-covid", "quora", "nq"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", nargs="+", type=int, default=[64, 128])
    parser.add_argument(
        "--prune-ratios",
        nargs="+",
        type=float,
        default=[0.5, 0.75, 0.875, 0.9375],
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--query-chunk-size", type=int, default=64)
    parser.add_argument("--timing-trials", type=int, default=3)
    parser.add_argument(
        "--pruning-strategy",
        choices=["global", "local", "proportional"],
        default="global",
    )
    parser.add_argument("--config", required=True, help="run config; checkpoint = output_dir/model_last.pt unless --checkpoint")
    parser.add_argument("--checkpoint", default=None, help="explicit checkpoint override (must exist)")
    parser.add_argument(
        "--leann-install",
        default=os.environ.get("LEANN_HNSW_INSTALL", "third_party/leann-hnsw-install"),
    )
    parser.add_argument(
        "--cache-root",
        default=os.environ.get("MHR_LEANN_CACHE", "outputs/leann_hnsw"),
    )
    parser.add_argument("--source-floats", help="npy of MS MARCO doc floats for source PQ; default: reference cache")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.timing_trials <= 0:
        parser.error("--timing-trials must be positive")

    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)

    cache_root = Path(args.cache_root)
    source = np.ascontiguousarray(
        np.load(args.source_floats) if args.source_floats else load_source_floats(args.config),
        dtype=np.float32,
    )
    tag = f"_{Path(args.source_floats).stem}" if args.source_floats else ""
    source_pqs = {
        budget: _load_or_train_pq(
            source,
            budget,
            cache_root / "source" / f"source_pq_{budget}B{tag}.faiss",
        )
        for budget in args.budgets
    }
    # Load all stock-FAISS PQ objects before importing the isolated LEANN
    # build. Both SWIG modules register similarly named C++ types globally;
    # deserializing a stock PQ after the second module is imported can return
    # the raw LEANN wrapper instead of the NumPy-friendly stock wrapper.
    leann_faiss = _load_leann_faiss(Path(args.leann_install))
    leann_faiss.omp_set_num_threads(args.threads)
    report: dict[str, Any] = {
        "_meta": {
            "experiment": "leann_hnsw_compact_pruner_mhr_vs_source_pq",
            "scope": "actual LEANN HNSW pruning loop with in-memory exact vectors",
            "latency_excludes": "document encoder and ZMQ transport",
            "exact_query": "frozen BGE float embedding",
            "approximate_query": "MHR adapted logits or frozen BGE float embedding",
            "graph_space": "frozen BGE float embedding",
            "compact_pruners": {
                "mhr": "MSMARCO-trained raw-query cascade",
                "pq_source": "PQ trained on MSMARCO source embeddings",
                "pq_target": "official-style PQ trained on target embeddings",
            },
            "target_fit": {"mhr": False, "pq_source": False, "pq_target": True},
            "budgets_bytes": args.budgets,
            "hnsw_m": args.hnsw_m,
            "ef_construction": args.ef_construction,
            "threads": args.threads,
            "pruning_strategy": args.pruning_strategy,
            "timing_trials": args.timing_trials,
            "timing_warmup_trials": 1,
        },
        "datasets": {},
    }
    output_path = (
        Path(args.out)
        if args.out is not None
        else cache_root / "mhr_vs_pq_8_16_32B.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n=== {dataset} ===", flush=True)
        cfg = load_config(args.config)
        cfg.data.dataset = dataset
        if args.eval_batch_size is not None:
            cfg.optim.eval_batch_size = args.eval_batch_size
        trainer = MHRTrainer(cfg, device=args.device, for_training=False)
        resolved = resolve_eval_checkpoint(
            cfg.output_dir,
            override=args.checkpoint,
        )
        checkpoint = Path(resolved)
        trainer.load_checkpoint(checkpoint)
        qids, q_float_tensor = _load_cached_backbone_floats(trainer, "query")
        dids, d_float_tensor = _load_cached_backbone_floats(trainer, "doc")
        q_float = np.ascontiguousarray(q_float_tensor.numpy(), dtype=np.float32)
        d_float = np.ascontiguousarray(d_float_tensor.numpy(), dtype=np.float32)
        mhr_qids, mhr_dids, q_mhr, d_mhr = _load_or_encode_mhr(
            trainer,
            dataset,
            max(args.budgets) * 8,
            checkpoint,
            cache_root / "encoded",
        )
        if qids != mhr_qids or dids != mhr_dids:
            raise RuntimeError("float and MHR ID orders differ")
        qrels = trainer.data.eval_qrels
        del trainer, q_float_tensor, d_float_tensor
        torch.cuda.empty_cache()

        dataset_root = cache_root / dataset
        graph = _load_or_build_graph(
            leann_faiss,
            d_float,
            dataset_root / f"hnsw_M{args.hnsw_m}_efc{args.ef_construction}.faiss",
            hnsw_m=args.hnsw_m,
            ef_construction=args.ef_construction,
        )
        target_pqs = {
            budget: _load_or_train_pq(
                d_float,
                budget,
                dataset_root / "target" / f"target_pq_{budget}B.faiss",
            )
            for budget in args.budgets
        }
        dataset_result: dict[str, Any] = {
            "n_docs": len(dids),
            "n_queries": len(qids),
            "shared_unpruned": {},
            "budgets": {},
        }
        for ef_search in args.ef_search:
            scores, labels, timing = _search_chunks(
                leann_faiss,
                graph,
                q_float,
                q_float,
                top_k=args.top_k,
                ef_search=ef_search,
                prune_ratio=0.0,
                pruning_strategy=args.pruning_strategy,
                chunk_size=args.query_chunk_size,
                timing_trials=args.timing_trials,
            )
            key = f"ef{ef_search}"
            dataset_result["shared_unpruned"][key] = {
                "quality": _evaluate(scores, labels, qids, dids, qrels),
                "timing": timing,
                "parameters": {
                    "ef_search": ef_search,
                    "prune_ratio": 0.0,
                    "selected_ratio": 1.0,
                },
            }
            print(
                f"[{dataset} shared unpruned {key}] "
                f"{dataset_result['shared_unpruned'][key]}",
                flush=True,
            )
        for budget in args.budgets:
            budget_result: dict[str, Any] = {}
            for method in ("pq_target", "pq_source", "mhr"):
                pq = (
                    target_pqs[budget]
                    if method == "pq_target"
                    else source_pqs[budget] if method == "pq_source" else None
                )
                pivots, codes = _prepare_pruning_files(
                    method=method,
                    budget=budget,
                    documents=d_float,
                    mhr_codes=d_mhr,
                    pq=pq,
                    # source PQ depends on the fitting sample; keep each sample's codes apart
                    artifact_root=dataset_root / "pruning" / (tag.lstrip("_") if method == "pq_source" else ""),
                )
                if not graph.hnsw.load_pq_pruning_data(str(pivots), str(codes)):
                    raise RuntimeError(f"failed to load {method} pruning data")
                approximate = pruning_queries(method, q_float, q_mhr, budget * 8)
                method_result: dict[str, Any] = {}
                for ef_search in args.ef_search:
                    for prune_ratio in args.prune_ratios:
                        scores, labels, timing = _search_chunks(
                            leann_faiss,
                            graph,
                            q_float,
                            approximate,
                            top_k=args.top_k,
                            ef_search=ef_search,
                            prune_ratio=prune_ratio,
                            pruning_strategy=args.pruning_strategy,
                            chunk_size=args.query_chunk_size,
                            timing_trials=args.timing_trials,
                        )
                        key = f"ef{ef_search}_prune{prune_ratio:g}"
                        method_result[key] = {
                            "quality": _evaluate(scores, labels, qids, dids, qrels),
                            "timing": timing,
                            "parameters": {
                                "ef_search": ef_search,
                                "prune_ratio": prune_ratio,
                                "selected_ratio": 1.0 - prune_ratio,
                            },
                        }
                        print(
                            f"[{dataset} {budget}B {method} {key}] {method_result[key]}",
                            flush=True,
                        )
                budget_result[method] = method_result
            dataset_result["budgets"][str(budget)] = budget_result
            report["datasets"][dataset] = dataset_result
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        del graph, q_float, d_float, q_mhr, d_mhr
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
