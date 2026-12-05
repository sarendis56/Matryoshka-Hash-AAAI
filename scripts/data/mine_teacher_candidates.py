"""Cache the frozen teacher's top neighbours per training query (needed by Stage I).

``--corpus-scope train-positives`` searches the union of all training positives
instead of the whole corpus, which is what the paper does on MS MARCO:

    uv run python scripts/data/mine_teacher_candidates.py \
        --config configs/stage1_bge.yaml --device cuda:0 \
        --start-rank 0 --end-rank 128 --corpus-scope train-positives \
        --out outputs/teacher_candidates/msmarco_bge-base_train-positives_ranks0-128.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import torch
from torch import Tensor
from transformers import AutoModel

from mhr.base.hf import load_transformers_component
from mhr.config import MHRConfig, load_config
from mhr.data import MHRDataModule


def _pool(last_hidden_state: Tensor, attention_mask: Tensor, pooling: str) -> Tensor:
    if pooling == "cls":
        return last_hidden_state[:, 0]
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


@torch.inference_mode()
def _encode_texts(
    *,
    texts: list[str],
    prefix: str,
    max_length: int,
    batch_size: int,
    data: MHRDataModule,
    model: torch.nn.Module,
    config: MHRConfig,
    device: torch.device,
) -> Tensor:
    chunks: list[Tensor] = []
    use_bf16 = device.type == "cuda" and config.optim.eval_autocast_dtype == "bf16"
    use_fp16 = device.type == "cuda" and config.optim.eval_autocast_dtype == "fp16"
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    for start in range(0, len(texts), batch_size):
        batch = [f"{prefix}{text}" for text in texts[start : start + batch_size]]
        input_ids, attention_mask = data._tokenize(batch, max_length)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        autocast = (
            torch.autocast(device_type="cuda", dtype=dtype)
            if use_bf16 or use_fp16
            else nullcontext()
        )
        with autocast:
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            pooled = _pool(
                cast(Tensor, output.last_hidden_state), attention_mask, config.model.pooling
            )
            if config.model.similarity.strip().lower() != "dot":
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        chunks.append(pooled.float().cpu())
        print(
            f"[encode] {min(start + batch_size, len(texts))}/{len(texts)}",
            flush=True,
        )
    return torch.cat(chunks, dim=0)


def _build_data(config: MHRConfig) -> MHRDataModule:
    return MHRDataModule(
        dataset=config.data.dataset,
        data_dir=config.data.data_dir,
        train_split=config.data.split,
        eval_split=config.data.eval_split,
        encoder_name=config.model.encoder_name,
        max_query_length=config.optim.max_query_length,
        max_doc_length=config.optim.max_doc_length,
        hard_negative_pool_size=1,
        negatives_per_step=1,
        negative_mining="random",
        bm25_pool_size=32,
        bm25_k1=config.data.bm25_k1,
        bm25_b=config.data.bm25_b,
        reranker_name=config.data.reranker_name,
        reranker_type=config.data.reranker_type,
        reranker_pool_size=config.data.reranker_pool_size,
        reranker_batch_size=config.data.reranker_batch_size,
        reranker_device="cpu",
        query_prefix=config.data.query_prefix,
        doc_prefix=config.data.doc_prefix,
        seed=config.seed,
        require_train=True,
        require_eval=False,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    )


def _candidate_doc_ids(data: MHRDataModule, corpus_scope: str) -> list[str]:
    if corpus_scope == "all":
        return list(data.doc_ids)
    if corpus_scope != "train-positives":
        raise ValueError(f"Unsupported corpus scope: {corpus_scope!r}")

    selected: list[str] = []
    seen: set[str] = set()
    for qid in data.train_qids:
        for did in data.train_positives[qid]:
            if did in seen:
                continue
            seen.add(did)
            selected.append(did)
    if not selected:
        raise ValueError("train-positives corpus scope produced an empty candidate universe")
    return selected


def _write_cache(
    *,
    path: Path,
    metadata: dict[str, object],
    qids: list[str],
    doc_ids: list[str],
    query_floats: Tensor,
    doc_floats: Tensor,
    positive_sets: dict[str, set[str]],
    start_rank: int,
    end_rank: int,
    query_chunk_size: int,
    device: torch.device,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    docs = doc_floats.to(device)
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": metadata}) + "\n")
        for start in range(0, len(qids), query_chunk_size):
            chunk_qids = qids[start : start + query_chunk_size]
            queries = query_floats[start : start + query_chunk_size].to(device)
            scores = queries @ docs.T
            top_scores, top_indices = torch.topk(scores, k=min(end_rank, len(doc_ids)), dim=1)
            for row, qid in enumerate(chunk_qids):
                positives = positive_sets[qid]
                selected_ids: list[str] = []
                selected_scores: list[float] = []
                for rank in range(start_rank, top_indices.shape[1]):
                    did = doc_ids[int(top_indices[row, rank])]
                    if did in positives:
                        continue
                    selected_ids.append(did)
                    selected_scores.append(round(float(top_scores[row, rank]), 6))
                fh.write(
                    json.dumps({"qid": qid, "doc_ids": selected_ids, "scores": selected_scores})
                    + "\n"
                )
            print(f"[mine] {min(start + query_chunk_size, len(qids))}/{len(qids)}", flush=True)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--start-rank", type=int, default=10)
    parser.add_argument("--end-rank", type=int, default=74)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--query-chunk-size", type=int, default=256)
    parser.add_argument(
        "--corpus-scope",
        choices=("all", "train-positives"),
        default="all",
        help="Candidate universe used for exact teacher retrieval.",
    )
    args = parser.parse_args()
    if args.start_rank < 0 or args.end_rank <= args.start_rank:
        raise ValueError("Require 0 <= start-rank < end-rank.")

    config = load_config(args.config)
    device = torch.device(args.device)
    data = _build_data(config)
    model = load_transformers_component(
        AutoModel.from_pretrained,
        config.model.encoder_name,
        cache_dir=config.hf_cache_dir,
        local_files_only=config.hf_local_files_only,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    qids = list(data.train_qids)
    doc_ids = _candidate_doc_ids(data, args.corpus_scope)
    query_floats = _encode_texts(
        texts=[data.train_queries[qid] for qid in qids],
        prefix=config.data.query_prefix,
        max_length=config.optim.max_query_length,
        batch_size=args.batch_size,
        data=data,
        model=model,
        config=config,
        device=device,
    )
    doc_floats = _encode_texts(
        texts=[data.doc_texts[did] for did in doc_ids],
        prefix=config.data.doc_prefix,
        max_length=config.optim.max_doc_length,
        batch_size=args.batch_size,
        data=data,
        model=model,
        config=config,
        device=device,
    )
    metadata: dict[str, object] = {
        "version": 1,
        "dataset": config.data.dataset,
        "split": config.data.split,
        "encoder_name": config.model.encoder_name,
        "pooling": config.model.pooling,
        "similarity": config.model.similarity,
        "query_prefix": config.data.query_prefix,
        "doc_prefix": config.data.doc_prefix,
        "start_rank": args.start_rank,
        "end_rank": args.end_rank,
        "corpus_scope": args.corpus_scope,
        "full_corpus_num_docs": len(data.doc_ids),
        "num_queries": len(qids),
        "num_docs": len(doc_ids),
    }
    _write_cache(
        path=Path(args.out),
        metadata=metadata,
        qids=qids,
        doc_ids=doc_ids,
        query_floats=query_floats,
        doc_floats=doc_floats,
        positive_sets=data.train_positive_sets,
        start_rank=args.start_rank,
        end_rank=args.end_rank,
        query_chunk_size=args.query_chunk_size,
        device=device,
    )
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
