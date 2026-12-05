"""Zero-shot RaBitQ quality at approximately aligned storage levels.

RaBitQ uses one sign bit per input dimension plus eight persisted factor bytes
per document. The native 768-D BGE representation therefore costs 104 B/doc.
To obtain points near the MHR 16/32/64 B budgets, this benchmark learns PCA
only on MSMARCO source vectors, truncates to 64/192/448 dimensions, and then
applies a fixed random orthogonal rotation as required by RaBitQ. Target-corpus
vectors and qrels never fit a transform, quantizer, or checkpoint.

The large-corpus default uses the official FAISS IndexRaBitQFastScan with an
8-bit quantized query. Use ``--search-impl standard`` for the float-query
reference implementation on a smaller correctness workload.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr_paper_baselines import (
    MSMARCO_TRAIN_CAP,
    SUBSAMPLE_SEED,
    encode_backbone_floats,
    load_msmarco_doc_floats,
)

from mhr.config import load_config
from mhr.rabitq import rabitq_code_bytes
from mhr.source_data import load_source_floats
from mhr.trainer import MHRTrainer

CONFIG = "configs/stage2_bge.yaml"
DATASETS = ["quora", "nq", "hotpotqa", "dbpedia-entity", "fever"]
PROJECTED_DIMS = [64, 192, 448, 768]
ROTATION_SEED = 42
SEARCH_K = 100


def _linear_parameters(
    transform: Any, output_dim: int, input_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    matrix = faiss.vector_to_array(transform.A).reshape(output_dim, input_dim)
    bias = faiss.vector_to_array(transform.b)
    if bias.size == 0:
        bias = np.zeros(output_dim, dtype=np.float32)
    return matrix.astype(np.float32, copy=False), bias.astype(np.float32, copy=False)


def _combined_transform(
    pca: Any | None,
    rotation: Any,
    input_dim: int,
    output_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    rotation_matrix, rotation_bias = _linear_parameters(rotation, output_dim, output_dim)
    if pca is None:
        pca_matrix = np.eye(input_dim, dtype=np.float32)
        pca_bias = np.zeros(input_dim, dtype=np.float32)
    else:
        pca_matrix, pca_bias = _linear_parameters(pca, output_dim, input_dim)
    matrix = rotation_matrix @ pca_matrix
    bias = rotation_matrix @ pca_bias + rotation_bias
    return np.ascontiguousarray(matrix), np.ascontiguousarray(bias)


def _apply_transform(
    x: np.ndarray,
    matrix: torch.Tensor,
    bias: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        values = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
        transformed = torch.nn.functional.linear(values, matrix, bias)
        transformed = torch.nn.functional.normalize(transformed, dim=1)
        return transformed.float().cpu().numpy()


def _quality(
    index: Any,
    queries: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    k = min(SEARCH_K, int(index.ntotal))
    scores, indices = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    results = {
        qid: {
            doc_ids[int(doc_idx)]: float(score)
            for doc_idx, score in zip(indices[row], scores[row], strict=True)
            if int(doc_idx) >= 0
        }
        for row, qid in enumerate(query_ids)
    }
    ndcg, _map, recall, _precision = EvaluateRetrieval.evaluate(qrels, results, [10, 100])
    return {
        "ndcg@10": round(float(ndcg["NDCG@10"]), 6),
        "recall@100": round(float(recall["Recall@100"]), 6),
    }


def _train_source_artifacts(
    source: np.ndarray,
    projected_dims: list[int],
    rotation_seed: int,
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    import faiss

    input_dim = int(source.shape[1])
    artifacts: dict[int, dict[str, Any]] = {}
    for dim in projected_dims:
        if dim > input_dim:
            raise ValueError(f"Projected dimension {dim} exceeds input dimension {input_dim}")
        started = time.time()
        pca = None
        if dim < input_dim:
            pca = faiss.PCAMatrix(input_dim, dim)
            pca.train(source)
            if not pca.is_trained:
                raise RuntimeError(f"PCA {input_dim}->{dim} did not train")
        rotation = faiss.RandomRotationMatrix(dim, dim)
        rotation.init(rotation_seed + dim)
        matrix_np, bias_np = _combined_transform(pca, rotation, input_dim, dim)
        matrix = torch.from_numpy(matrix_np).to(device)
        bias = torch.from_numpy(bias_np).to(device)
        source_transformed = _apply_transform(source, matrix, bias, device)
        index = faiss.IndexRaBitQ(dim, faiss.METRIC_INNER_PRODUCT, 1)
        index.train(source_transformed)
        if not index.is_trained:
            raise RuntimeError(f"RaBitQ d={dim} did not train")
        if int(index.code_size) != rabitq_code_bytes(dim):
            raise RuntimeError(
                f"Unexpected RaBitQ d={dim} code size: {index.code_size} vs "
                f"{rabitq_code_bytes(dim)}"
            )
        empty_index_bytes = len(faiss.serialize_index(index))
        # Minimal materialized transform needed at deployment: PCA A+b and
        # random-rotation A+b. The rotation may instead be regenerated by seed;
        # both accounting choices are reported and never hidden in code bytes.
        pca_bytes = 0 if pca is None else 4 * (input_dim * dim + dim)
        rotation_bytes = 4 * (dim * dim + dim)
        artifacts[dim] = {
            "uses_pca": pca is not None,
            "matrix": matrix,
            "bias": bias,
            "index": index,
            "empty_index_bytes": empty_index_bytes,
            "pca_materialized_bytes": pca_bytes,
            "rotation_materialized_bytes": rotation_bytes,
        }
        print(
            f"[source] d={dim} code={index.code_size} B/doc trained in "
            f"{time.time() - started:.1f}s",
            flush=True,
        )
        del source_transformed
        gc.collect()
    return artifacts


def _add_transformed_documents(
    index: Any,
    documents: np.ndarray,
    matrix: torch.Tensor,
    bias: torch.Tensor,
    device: torch.device,
    chunk_size: int,
) -> None:
    for start in range(0, len(documents), chunk_size):
        stop = min(start + chunk_size, len(documents))
        transformed = _apply_transform(documents[start:stop], matrix, bias, device)
        index.add(transformed)
        del transformed


def _search_index(base_index: Any, implementation: str, query_bits: int) -> Any:
    import faiss

    if implementation == "standard":
        base_index.qb = 0
        return base_index
    base_index.qb = query_bits
    return faiss.IndexRaBitQFastScan(base_index)


def _storage(
    base_index: Any,
    search_index: Any,
    artifact: dict[str, Any],
    n_docs: int,
    implementation: str,
) -> dict[str, object]:
    code_bytes = int(base_index.code_size)
    shared_regenerated = int(artifact["empty_index_bytes"] + artifact["pca_materialized_bytes"])
    shared_materialized = shared_regenerated + int(artifact["rotation_materialized_bytes"])
    result: dict[str, object] = {
        "logical_code_bytes_per_doc": code_bytes,
        "sign_bytes_per_doc": code_bytes - 8,
        "factor_bytes_per_doc": 8,
        "document_float_persisted": False,
        "implicit_sequential_ids": True,
        "shared_bytes_rotation_regenerated_from_seed": shared_regenerated,
        "shared_bytes_all_transforms_materialized": shared_materialized,
        "amortized_bytes_per_doc_rotation_regenerated": round(
            code_bytes + shared_regenerated / n_docs, 6
        ),
        "amortized_bytes_per_doc_all_materialized": round(
            code_bytes + shared_materialized / n_docs, 6
        ),
    }
    if implementation == "fastscan":
        sign_storage = int(search_index.codes.size())
        factor_storage = int(search_index.flat_storage.size())
        result.update(
            {
                "fastscan_packed_sign_total_bytes": sign_storage,
                "fastscan_factor_total_bytes": factor_storage,
                "fastscan_arrays_bytes_per_doc": round((sign_storage + factor_storage) / n_docs, 6),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--source-floats")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--projected-dims", nargs="+", type=int, default=PROJECTED_DIMS)
    parser.add_argument("--rotation-seed", type=int, default=ROTATION_SEED)
    parser.add_argument("--document-chunk-size", type=int, default=131_072)
    parser.add_argument("--search-impl", choices=["standard", "fastscan"], default="fastscan")
    parser.add_argument("--query-bits", type=int, default=8)
    parser.add_argument("--faiss-threads", type=int, default=0)
    parser.add_argument("--out", default="outputs/results/rabitq_zero_shot_quality_large.json")
    args = parser.parse_args()
    if args.search_impl == "fastscan" and args.query_bits <= 0:
        raise ValueError("RaBitQ FastScan requires --query-bits > 0")
    if len(set(args.projected_dims)) != len(args.projected_dims):
        raise ValueError("--projected-dims must not contain duplicates")

    import faiss

    if args.faiss_threads > 0:
        faiss.omp_set_num_threads(args.faiss_threads)
    device = torch.device(args.device)
    source = (
        load_source_floats(args.source_floats, expected_rows=MSMARCO_TRAIN_CAP)
        if args.source_floats
        else load_msmarco_doc_floats(args.config)
    )
    artifacts = _train_source_artifacts(source, args.projected_dims, args.rotation_seed, device)
    input_dim = int(source.shape[1])
    del source
    gc.collect()

    report: dict[str, object] = {
        "_meta": {
            "schema_version": 1,
            "experiment": "zero_shot_rabitq_approximately_aligned_storage_quality",
            "fit_scope": "source_msmarco_only",
            "source_sample_count": MSMARCO_TRAIN_CAP,
            "source_subsample_seed": SUBSAMPLE_SEED,
            "input_dimension": input_dim,
            "projected_dimensions": args.projected_dims,
            "rotation_seed": args.rotation_seed,
            "search_implementation": args.search_impl,
            "query_quantization_bits": args.query_bits if args.search_impl == "fastscan" else 0,
            "metrics": ["NDCG@10", "Recall@100"],
            "storage_note": (
                "1-bit signs plus 8 factor bytes per document; shared transforms "
                "reported separately"
            ),
            "target_corpus_fit": False,
        },
        "datasets": {},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        started = time.time()
        cfg = load_config(args.config)
        cfg.data.dataset = dataset
        trainer = MHRTrainer(cfg, device=str(device), for_training=False)
        query_ids, query_floats = encode_backbone_floats(trainer, "query")
        doc_ids, doc_floats = encode_backbone_floats(trainer, "doc")
        query_np = query_floats.numpy().astype(np.float32, copy=False)
        doc_np = doc_floats.numpy().astype(np.float32, copy=False)
        dataset_result: dict[str, object] = {
            "status": "running",
            "n_queries": len(query_ids),
            "n_docs": len(doc_ids),
            "points": {},
        }
        datasets = report["datasets"]
        assert isinstance(datasets, dict)
        datasets[dataset] = dataset_result

        for dim in args.projected_dims:
            point_started = time.time()
            artifact = artifacts[dim]
            base_index = artifact["index"]
            base_index.reset()
            _add_transformed_documents(
                base_index,
                doc_np,
                artifact["matrix"],
                artifact["bias"],
                device,
                args.document_chunk_size,
            )
            query_transformed = _apply_transform(
                query_np, artifact["matrix"], artifact["bias"], device
            )
            search_index = _search_index(base_index, args.search_impl, args.query_bits)
            quality = _quality(
                search_index,
                query_transformed,
                query_ids,
                doc_ids,
                trainer.data.eval_qrels,
            )
            storage = _storage(
                base_index,
                search_index,
                artifact,
                len(doc_ids),
                args.search_impl,
            )
            points = dataset_result["points"]
            assert isinstance(points, dict)
            points[str(dim)] = {
                "projected_dimension": dim,
                "source_fixed_pca": dim < input_dim,
                "fixed_random_rotation": True,
                "quality": quality,
                "storage": storage,
                "elapsed_seconds": round(time.time() - point_started, 3),
            }
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"[{dataset}] d={dim} {storage['logical_code_bytes_per_doc']} B/doc "
                f"NDCG@10={quality['ndcg@10']:.5f} Recall@100={quality['recall@100']:.5f}",
                flush=True,
            )
            if search_index is not base_index:
                del search_index
            base_index.reset()
            del query_transformed
            gc.collect()

        dataset_result["status"] = "complete"
        dataset_result["elapsed_seconds"] = round(time.time() - started, 3)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[{dataset}] done in {time.time() - started:.1f}s -> {out_path}", flush=True)
        del trainer, query_floats, doc_floats, query_np, doc_np
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
