"""Off-the-shelf Matryoshka (MRL) encoders with sign binarization at matched bytes.

A truncated m-dim prefix of an MRL embedding, signed, is an m-bit (m/8-byte) document code.
Scoring modes used in the paper's comparison:
  hamming : sign(query prefix) . sign(doc prefix)
  asym    : continuous query prefix . sign(doc prefix)   (MHR's deployment protocol)
  centered: sign(x - mu) with mu the mean of source (MS MARCO) documents (see ``source_mean``)
Document embeddings are cached as fp16 .npy; large corpora stay in CPU RAM and stream to GPU.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr.source_data import iter_corpus

MODELS = {
    # name: (hf id, query prefix, doc prefix, layer-norm before truncation per model card)
    "nomic": ("nomic-ai/nomic-embed-text-v1.5", "search_query: ", "search_document: ", True),
    "mxbai": (
        "mixedbread-ai/mxbai-embed-large-v1",
        "Represent this sentence for searching relevant passages: ",
        "",
        False,
    ),
    # MHR's backbone (not MRL-trained): float cache for PQ/OPQ baselines + truncate-and-sign control
    "bge": (
        "BAAI/bge-base-en-v1.5",
        "Represent this sentence for searching relevant passages: ",
        "",
        False,
    ),
}
DATASETS = ["quora", "nq", "hotpotqa", "dbpedia-entity", "fever", "trec-covid", "climate-fever"]


def encode(model, rows, path: Path, bs: int, chunk: int = 200_000) -> tuple[list[str], np.ndarray]:
    """Encode (id, text) rows in streamed chunks and cache them as fp16 plus an id list."""
    ids_path = path.with_suffix(".ids.json")
    if path.exists() and ids_path.exists():
        return json.loads(ids_path.read_text()), np.load(path)
    ids, parts = [], []
    for block in iter(lambda: list(itertools.islice(rows, chunk)), []):
        ids += [i for i, _ in block]
        parts.append(
            model.encode(
                [t for _, t in block],
                batch_size=bs,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,
            ).astype(np.float16)
        )
    emb = np.concatenate(parts)
    np.save(path, emb)
    ids_path.write_text(json.dumps(ids))
    return ids, emb


@torch.no_grad()
def topk(q: torch.Tensor, d: torch.Tensor, k: int = 100, chunk: int = 1_000_000):
    best_v = best_i = None
    for s in range(0, d.shape[0], chunk):
        sc = q @ d[s : s + chunk].to(q.device, non_blocking=True).T
        v, i = sc.float().topk(min(k, sc.shape[1]), dim=1)
        i = i + s
        if best_v is not None:
            v, j = torch.cat([best_v, v], 1).topk(k, dim=1)
            i = torch.cat([best_i, i], 1).gather(1, j)
        best_v, best_i = v, i
    return best_v.cpu().numpy(), best_i.cpu().numpy()


def evaluate(q, d, qids, dids, qrels, chunk_q=256, per_query=False):
    vals, idx = [], []
    for s in range(0, q.shape[0], chunk_q):
        v, i = topk(q[s : s + chunk_q], d)
        vals.append(v), idx.append(i)
    vals, idx = np.concatenate(vals), np.concatenate(idx)
    results = {
        qid: {dids[j]: float(v) for v, j in zip(vals[n], idx[n], strict=True)}
        for n, qid in enumerate(qids)
    }
    ndcg, _, recall, _ = EvaluateRetrieval.evaluate(qrels, results, [10, 100])
    mrr = EvaluateRetrieval.evaluate_custom(qrels, results, [10], metric="mrr")
    out = {"ndcg@10": ndcg["NDCG@10"], "recall@100": recall["Recall@100"], "mrr@10": mrr["MRR@10"]}
    if per_query:  # for paired bootstrap; same identical-id filtering as EvaluateRetrieval.evaluate
        import pytrec_eval

        results = {q: {d: s for d, s in r.items() if d != q} for q, r in results.items()}
        pq = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"}).evaluate(results)
        out["per_query"] = {
            q: {"ndcg@10": m["ndcg_cut_10"], "recall@100": m["recall_100"]} for q, m in pq.items()
        }
    return out


def chunked(fn, x: torch.Tensor, chunk: int = 500_000) -> torch.Tensor:
    """Row-wise fp32 op on GPU in chunks; result is fp16 on x's device (docs stay in CPU RAM)."""
    return torch.cat(
        [
            fn(x[i : i + chunk].cuda().float()).half().to(x.device)
            for i in range(0, x.shape[0], chunk)
        ]
    )


def source_mean(model_key: str, emb_dir: Path, n: int = 20_000) -> torch.Tensor:
    path = emb_dir / "msmarco_source_mean.npy"
    if not path.exists():
        hf_id, _qp, dp, layer_norm = MODELS[model_key]
        rng = random.Random(42)
        sample: list[str] = []
        for i, (_id, text) in enumerate(iter_corpus(Path("data/beir/msmarco/corpus.jsonl"))):
            if len(sample) < n:
                sample.append(text)
            elif (j := rng.randint(0, i)) < n:  # reservoir sample
                sample[j] = text
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(hf_id, trust_remote_code=True, device="cuda").half()
        model.max_seq_length = 512
        x = torch.from_numpy(
            model.encode([dp + t for t in sample], batch_size=256, convert_to_numpy=True)
        ).float()
        if layer_norm:
            x = F.layer_norm(x, (x.shape[1],))
        np.save(path, x.mean(0).numpy())
        del model
    return torch.from_numpy(np.load(path)).cuda()


def load_qrels(ds: str, data_dir: str = "data/beir") -> dict:
    loader = GenericDataLoader(data_folder=f"{data_dir}/{ds}")
    loader.qrels_file = f"{loader.qrels_folder}/test.tsv"
    loader._load_qrels()
    return loader.qrels
