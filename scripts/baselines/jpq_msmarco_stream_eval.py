"""JPQ multibudget eval on MS MARCO dev with streamed document embeddings.

`mhr_jpq_baseline.py eval-truncated/nested-eval` loads the full eval data module (36 GB token
cache + corpus text) plus fp32 reference floats: >100 GiB on 8.8M passages. JPQ's document side
is the frozen BGE encoder, so this reuses the fp16 BGE document embeddings written by
`scripts/baselines/mrl_sign_baseline.py --model bge --datasets msmarco` (cosine to JPQ's own bf16
reference floats: mean 0.99999, min 0.9987 on TREC-COVID) and assigns PQ codes chunk by chunk.
Peak RAM ~ one chunk + 280 MB of codes. Same metrics/format as evaluate_multibudget_dataset,
minus the exact-float containment diagnostic.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

import faiss
import numpy as np
import torch
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from mhr_jpq_baseline import _build_pq_index_from_codes, _encode_texts, _per_query_metrics  # noqa: E402

from mhr.jpq import JPQQueryEncoder, coarsen_nested_codes, load_jpq_config, remap_pq_codes  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=["literal", "nested"], required=True)
    ap.add_argument("--dataset", default="msmarco")
    ap.add_argument("--emb-dir", default="outputs/baseline_emb/bge")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=500_000)
    args = ap.parse_args()
    config = load_jpq_config(args.config)
    device = torch.device(args.device)
    out = Path(config.output_dir)
    ckpt = torch.load(out / "model_last.pt", map_location=device, weights_only=False)
    qdir = Path(cast(str, config.nested.source_output_dir)) if args.mode == "nested" else out
    quantizer = np.load(qdir / "initial_quantizer.npz")
    rotation = quantizer["rotation"].astype(np.float32)

    enc = JPQQueryEncoder(
        config.model.encoder_name, pooling=config.model.pooling, similarity=config.model.similarity,
        encoder_tuning=config.model.encoder_tuning, lora_r=config.model.lora_r,
        lora_alpha=config.model.lora_alpha, lora_dropout=config.model.lora_dropout,
        lora_target_modules=config.model.lora_target_modules, hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    enc.load_state_dict(ckpt["query_encoder"])
    enc.eval()

    loader = GenericDataLoader(data_folder=f"{config.eval.data_dir}/{args.dataset}")
    loader.qrels_file = f"{loader.qrels_folder}/{config.eval.split}.tsv"
    loader._load_qrels()
    qrels = loader.qrels
    qrows = [r for r in map(json.loads, open(f"{config.eval.data_dir}/{args.dataset}/queries.jsonl"))
             if r["_id"] in qrels]
    query_ids = [r["_id"] for r in qrows]
    queries = _encode_texts(
        [r["text"] for r in qrows], prefix=config.model.query_prefix,
        max_length=config.model.max_query_length, batch_size=config.eval.batch_size,
        tokenizer=AutoTokenizer.from_pretrained(config.model.encoder_name), encoder=enc,
        device=device, autocast_dtype=config.train.autocast_dtype,
    ) @ rotation.T

    doc_ids = json.loads((Path(args.emb_dir) / f"{args.dataset}_doc.ids.json").read_text())
    docs = np.load(Path(args.emb_dir) / f"{args.dataset}_doc.npy", mmap_mode="r")
    assert len(doc_ids) == docs.shape[0]
    dim, m = enc.dimension, config.quantizer.subquantizers
    dsub = dim // m
    assign = faiss.IndexPQ(dim, m, 8, faiss.METRIC_INNER_PRODUCT)
    faiss.copy_array_to_vector(quantizer["assignment_centroids"].astype(np.float32).ravel(), assign.pq.centroids)
    assign.is_trained = True
    for s in range(0, len(doc_ids), args.chunk):
        x = np.asarray(docs[s : s + args.chunk], dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)  # JPQ reference floats are unit-norm (cosine)
        assign.add(np.ascontiguousarray(x @ rotation.T))
    codes = torch.from_numpy(faiss.vector_to_array(assign.codes).reshape(assign.ntotal, assign.code_size).copy())
    del assign

    if args.mode == "nested":
        hier = np.load(out / "nested_hierarchy.npz")
        codes = remap_pq_codes(codes.to(device), torch.from_numpy(hier["old_to_new"].astype(np.int64)).to(device)).cpu()
        state = ckpt["nested_centroid_model"]
        specs = [(m * b // 8, m, b, coarsen_nested_codes(codes, b), state[f"scoring_centroids.{b}"].float(), queries)
                 for b in config.nested.bits_per_subquantizer]
    else:
        cent = ckpt["centroid_model"]["scoring_centroids"].float()
        specs = [(a, a, 8, codes[:, :a], cent[:a], queries[:, : a * dsub]) for a in (8, 16, 32)]

    per_budget = {}
    for width, active, bits, c, centroids, q in specs:
        index = _build_pq_index_from_codes(dimension=active * dsub, codes=c.cpu().numpy(),
                                           centroids=centroids, bits_per_subquantizer=bits)
        scores, idx = index.search(np.ascontiguousarray(q, dtype=np.float32), config.eval.top_k)
        results = {qid: {doc_ids[int(j)]: float(s) for s, j in zip(scores[r], idx[r]) if j >= 0}
                   for r, qid in enumerate(query_ids)}
        ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, results, [10, config.eval.top_k])
        pq = _per_query_metrics(qrels, results)
        per_budget[str(width)] = {
            "per_query": pq, "bytes_per_document": width, "subquantizers": active, "bits_per_subquantizer": bits,
            "ndcg@10": float(ndcg["NDCG@10"]), f"recall@{config.eval.top_k}": float(recall[f"Recall@{config.eval.top_k}"]),
            "mrr@10": float(np.mean([v["mrr@10"] for v in pq.values()])),
        }
        print(f"[stream-eval-{args.mode}:{args.dataset}] {width}B NDCG@10={ndcg['NDCG@10']:.5f} "
              f"MRR@10={per_budget[str(width)]['mrr@10']:.5f}", flush=True)
    (out / f"eval_multibudget_metrics_{args.dataset}_{config.eval.split}.json").write_text(json.dumps({
        "dataset": args.dataset, "split": config.eval.split, "method": f"JPQ-{args.mode}-multibudget",
        "doc_embeddings": "bge fp16 (streamed)", "num_documents": len(doc_ids), "num_queries": len(query_ids),
        "per_budget": per_budget}, indent=1))


if __name__ == "__main__":
    main()
