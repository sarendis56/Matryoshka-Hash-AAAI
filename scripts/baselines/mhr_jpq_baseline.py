"""Prepare, train, and evaluate the source-only 32 B JPQ baseline.

The three stages are deliberately explicit so GPU-heavy document encoding can
be scheduled after the current MHR variants finish::

    uv run python scripts/baselines/mhr_jpq_baseline.py prepare --config ... --device cuda:0
    uv run python scripts/baselines/mhr_jpq_baseline.py train   --config ... --device cuda:0 --resume
    uv run python scripts/baselines/mhr_jpq_baseline.py eval    --config ... --device cuda:0

No target corpus, target qrels, or target checkpoint selection is used during
``prepare`` or ``train``. Target documents are assigned with the frozen source
quantizer and scored with the learned JPQ centroids.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import faiss  # type: ignore[import-untyped]
import numpy as np
import torch
from beir.retrieval.evaluation import EvaluateRetrieval
from torch import Tensor
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from mhr.base.hf import load_transformers_component
from mhr.base.inference import eval_autocast
from mhr.containment import blockwise_topk, summarize_ranking_containment
from mhr.data import MHRDataModule
from mhr.jpq import (
    JPQCentroids,
    JPQConfig,
    JPQNestedCentroids,
    JPQQueryEncoder,
    build_balanced_jpq_hierarchy,
    coarsen_nested_codes,
    initialize_nested_centroids,
    jpq_storage_bytes,
    jpq_weighted_pairwise_loss,
    load_jpq_config,
    permute_leaf_centroids,
    remap_pq_codes,
)
from mhr.reference_cache import (
    load_reference_floats,
    reference_cache_key,
    reference_cache_path,
    rows_for_ids,
    save_reference_floats,
)
from mhr.source_data import dataset_dir, iter_corpus


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reservoir_sample_texts(path: Path, size: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    sample: list[str] = []
    for index, (_doc_id, text) in enumerate(iter_corpus(path)):
        if index < size:
            sample.append(text)
        else:
            selected = rng.randrange(index + 1)
            if selected < size:
                sample[selected] = text
        if (index + 1) % 1_000_000 == 0:
            print(f"[sample] scanned {index + 1:,} source documents", flush=True)
    if len(sample) < size:
        raise ValueError(f"Corpus only supplied {len(sample)} rows; requested sample={size}")
    return sample


def _batched(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


@torch.inference_mode()
def _encode_texts(
    texts: list[str],
    *,
    prefix: str,
    max_length: int,
    batch_size: int,
    tokenizer: Any,
    encoder: JPQQueryEncoder,
    device: torch.device,
    autocast_dtype: str,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    encoder.eval()
    for batch in _batched(texts, batch_size):
        tokens = tokenizer(
            [f"{prefix}{text}" for text in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = cast(Tensor, tokens["input_ids"]).to(device)
        attention_mask = cast(Tensor, tokens["attention_mask"]).to(device)
        with eval_autocast(device, autocast_dtype):
            embeddings = encoder(input_ids, attention_mask)
        chunks.append(embeddings.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _unwrap_opq_index(index: faiss.Index) -> tuple[Any, Any]:
    transformed = faiss.downcast_index(index)
    if not isinstance(transformed, faiss.IndexPreTransform):
        raise TypeError(f"Expected IndexPreTransform, got {type(transformed).__name__}")
    rotation = faiss.downcast_VectorTransform(transformed.chain.at(0))
    inner = faiss.downcast_index(transformed.index)
    if not isinstance(inner, faiss.IndexPQ):
        raise TypeError(f"Expected inner IndexPQ, got {type(inner).__name__}")
    return rotation, inner


def _atomic_write_index(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    faiss.write_index(index, str(tmp))
    tmp.replace(path)


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    tmp.replace(path)


def _copy_centroids_to_index(index: faiss.Index, centroids: Tensor) -> None:
    _rotation, inner = _unwrap_opq_index(index)
    array = centroids.detach().float().cpu().numpy()
    faiss.copy_array_to_vector(array.ravel(), inner.pq.centroids)
    sync = getattr(inner.pq, "sync_transposed_centroids", None)
    if callable(sync):
        sync()


def _copy_centroids_to_pq_index(index: faiss.IndexPQ, centroids: Tensor) -> None:
    array = centroids.detach().float().cpu().numpy()
    faiss.copy_array_to_vector(array.ravel(), index.pq.centroids)
    sync = getattr(index.pq, "sync_transposed_centroids", None)
    if callable(sync):
        sync()


def _build_pq_index_from_codes(
    *,
    dimension: int,
    codes: np.ndarray,
    centroids: Tensor | np.ndarray,
    bits_per_subquantizer: int,
) -> faiss.IndexPQ:
    if codes.ndim != 2:
        raise ValueError("Expected unpacked PQ codes [N,M]")
    subquantizers = codes.shape[1]
    index = faiss.IndexPQ(
        dimension,
        subquantizers,
        bits_per_subquantizer,
        faiss.METRIC_INNER_PRODUCT,
    )
    centroid_array = (
        centroids.detach().float().cpu().numpy()
        if isinstance(centroids, Tensor)
        else np.asarray(centroids, dtype=np.float32)
    )
    expected = (
        subquantizers,
        1 << bits_per_subquantizer,
        dimension // subquantizers,
    )
    if centroid_array.shape != expected:
        raise ValueError(
            f"Centroid shape {centroid_array.shape} does not match expected {expected}"
        )
    faiss.copy_array_to_vector(centroid_array.ravel(), index.pq.centroids)
    index.is_trained = True
    packed = faiss.pack_bitstrings(np.ascontiguousarray(codes), bits_per_subquantizer)
    index.add_sa_codes(packed)
    return index


def _extract_initial_quantizer(index: faiss.Index) -> tuple[np.ndarray, np.ndarray]:
    rotation, inner = _unwrap_opq_index(index)
    matrix = faiss.vector_to_array(rotation.A).reshape(rotation.d_out, rotation.d_in)
    centroids = faiss.vector_to_array(inner.pq.centroids).reshape(
        inner.pq.M, inner.pq.ksub, inner.pq.dsub
    )
    return matrix.astype(np.float32, copy=True), centroids.astype(np.float32, copy=True)


def _write_source_training_rows(config: JPQConfig, corpus_path: Path, output: Path) -> int:
    qrels_path = (
        dataset_dir(config.train.data_dir, config.train.dataset)
        / "qrels"
        / (f"{config.train.split}.tsv")
    )
    by_query: dict[str, list[str]] = defaultdict(list)
    with qrels_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if int(row["score"]) > 0:
                by_query[str(row["query-id"])].append(str(row["corpus-id"]))
    wanted_docs = {doc_id for ids in by_query.values() for doc_id in ids}
    offsets: dict[str, int] = {}
    for offset, (doc_id, _text) in enumerate(iter_corpus(corpus_path)):
        if doc_id in wanted_docs:
            offsets[doc_id] = offset
    missing_docs = wanted_docs.difference(offsets)
    if missing_docs:
        raise ValueError(f"Source corpus misses {len(missing_docs)} positive document ids")

    queries_path = dataset_dir(config.train.data_dir, config.train.dataset) / "queries.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with queries_path.open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as sink:
        for line in source:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid not in by_query:
                continue
            positives = [offsets[doc_id] for doc_id in by_query[qid]]
            sink.write(
                json.dumps(
                    {"qid": qid, "text": str(row.get("text", "")), "positive_offsets": positives}
                )
                + "\n"
            )
            count += 1
    return count


def prepare(config: JPQConfig, device: torch.device) -> None:
    """Build the frozen source OPQ assignments and compact search index."""
    _seed_everything(config.seed)
    faiss.omp_set_num_threads(config.quantizer.faiss_threads)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source_index_path = out / "source_initial.index"
    quantizer_path = out / "initial_quantizer.npz"
    metadata_path = out / "prepare_metadata.json"
    train_rows_path = out / "source_train_queries.jsonl"
    corpus_path = dataset_dir(config.train.data_dir, config.train.dataset) / "corpus.jsonl"

    tokenizer = load_transformers_component(
        AutoTokenizer.from_pretrained,
        config.model.encoder_name,
        cache_dir=config.hf_cache_dir,
        local_files_only=config.hf_local_files_only,
    )
    encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    dimension = encoder.dimension
    if dimension % config.quantizer.subquantizers != 0:
        raise ValueError(
            f"Encoder dimension {dimension} is not divisible by M={config.quantizer.subquantizers}"
        )

    if source_index_path.exists():
        index = faiss.read_index(str(source_index_path))
        print(f"[prepare] resume compact index at ntotal={index.ntotal:,}")
    else:
        sample_texts = _reservoir_sample_texts(
            corpus_path, config.quantizer.train_sample_size, config.seed
        )
        sample_embeddings = _encode_texts(
            sample_texts,
            prefix=config.model.doc_prefix,
            max_length=config.model.max_doc_length,
            batch_size=config.quantizer.encode_batch_size,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            autocast_dtype=config.train.autocast_dtype,
        )
        factory = (
            f"OPQ{config.quantizer.subquantizers},"
            f"PQ{config.quantizer.subquantizers}x{config.quantizer.bits_per_code}"
        )
        index = faiss.index_factory(dimension, factory, faiss.METRIC_INNER_PRODUCT)
        print(f"[prepare] training source quantizer {factory} on {len(sample_embeddings):,} docs")
        index.train(sample_embeddings)
        rotation, centroids = _extract_initial_quantizer(index)
        np.savez(quantizer_path, rotation=rotation, assignment_centroids=centroids)
        _atomic_write_index(index, source_index_path)

    start_offset = int(index.ntotal)
    batch_texts: list[str] = []
    checkpoint_docs = 1_000_000
    last_checkpoint = start_offset

    def flush() -> None:
        nonlocal last_checkpoint
        if not batch_texts:
            return
        embeddings = _encode_texts(
            batch_texts,
            prefix=config.model.doc_prefix,
            max_length=config.model.max_doc_length,
            batch_size=config.quantizer.encode_batch_size,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            autocast_dtype=config.train.autocast_dtype,
        )
        index.add(embeddings)
        batch_texts.clear()
        if index.ntotal - last_checkpoint >= checkpoint_docs:
            _atomic_write_index(index, source_index_path)
            last_checkpoint = int(index.ntotal)
            print(f"[prepare] encoded/indexed {index.ntotal:,} source documents", flush=True)

    for offset, (_doc_id, text) in enumerate(iter_corpus(corpus_path)):
        if offset < start_offset:
            continue
        batch_texts.append(text)
        if len(batch_texts) >= config.quantizer.encode_batch_size:
            flush()
    flush()
    _atomic_write_index(index, source_index_path)
    rotation, centroids = _extract_initial_quantizer(index)
    np.savez(quantizer_path, rotation=rotation, assignment_centroids=centroids)
    num_queries = _write_source_training_rows(config, corpus_path, train_rows_path)
    metadata = {
        "protocol": "jpq-source-only-fixed-assignments",
        "dataset": config.train.dataset,
        "split": config.train.split,
        "encoder_name": config.model.encoder_name,
        "dimension": dimension,
        "subquantizers": config.quantizer.subquantizers,
        "bits_per_code": config.quantizer.bits_per_code,
        "num_documents": int(index.ntotal),
        "num_train_queries": num_queries,
        "target_fitting": False,
        "config": config.model_dump(mode="json"),
        "storage": jpq_storage_bytes(
            num_documents=int(index.ntotal),
            dimension=dimension,
            subquantizers=config.quantizer.subquantizers,
            bits_per_code=config.quantizer.bits_per_code,
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare] complete: docs={index.ntotal:,} queries={num_queries:,}")


def _load_training_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Invalid training row in {path}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No JPQ training rows in {path}")
    return rows


def _save_training_checkpoint(
    *,
    path: Path,
    index_path: Path,
    config: JPQConfig,
    query_encoder: JPQQueryEncoder,
    centroid_model: JPQCentroids,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    global_step: int,
    epoch: int,
    next_offset: int,
    order: np.ndarray,
    index: faiss.Index,
) -> None:
    payload = {
        "protocol": "jpq-source-only-fixed-assignments",
        "config": config.model_dump(mode="json"),
        "query_encoder": query_encoder.state_dict(),
        "centroid_model": centroid_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "next_offset": next_offset,
        "order": order,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    _atomic_torch_save(payload, path)
    _atomic_write_index(index, index_path)


def train(config: JPQConfig, device: torch.device, *, resume: bool) -> None:
    _seed_everything(config.seed)
    faiss.omp_set_num_threads(config.quantizer.faiss_threads)
    out = Path(config.output_dir)
    initial_index_path = out / "source_initial.index"
    initial_quantizer_path = out / "initial_quantizer.npz"
    train_rows_path = out / "source_train_queries.jsonl"
    checkpoint_path = out / "model_last.pt"
    trained_index_path = out / "source_trained.index"
    metrics_path = out / "train_metrics.jsonl"
    for required in (initial_index_path, initial_quantizer_path, train_rows_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing {required}; run the prepare stage first")

    tokenizer = load_transformers_component(
        AutoTokenizer.from_pretrained,
        config.model.encoder_name,
        cache_dir=config.hf_cache_dir,
        local_files_only=config.hf_local_files_only,
    )
    query_encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        encoder_tuning=config.model.encoder_tuning,
        lora_r=config.model.lora_r,
        lora_alpha=config.model.lora_alpha,
        lora_dropout=config.model.lora_dropout,
        lora_target_modules=config.model.lora_target_modules,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    quantizer = np.load(initial_quantizer_path)
    rotation = torch.from_numpy(quantizer["rotation"]).float().to(device)
    initial_centroids = torch.from_numpy(quantizer["assignment_centroids"]).float().to(device)
    centroid_model = JPQCentroids(initial_centroids).to(device)
    index_source = (
        trained_index_path if resume and trained_index_path.exists() else initial_index_path
    )
    index = faiss.read_index(str(index_source))
    _rotation, inner = _unwrap_opq_index(index)
    raw_codes = faiss.vector_to_array(inner.codes).reshape(index.ntotal, inner.code_size)
    document_codes = torch.from_numpy(raw_codes.copy()).to(device=device, dtype=torch.uint8)
    rows = _load_training_rows(train_rows_path)

    encoder_decay: list[Tensor] = []
    encoder_no_decay: list[Tensor] = []
    for name, parameter in query_encoder.named_parameters():
        if not parameter.requires_grad:
            continue
        target = (
            encoder_no_decay
            if name.endswith("bias") or "LayerNorm.weight" in name
            else encoder_decay
        )
        target.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_decay,
                "lr": config.train.encoder_lr,
                "weight_decay": config.train.weight_decay,
            },
            {"params": encoder_no_decay, "lr": config.train.encoder_lr, "weight_decay": 0.0},
            {
                "params": [centroid_model.scoring_centroids],
                "lr": config.train.centroid_lr,
                "weight_decay": config.train.centroid_weight_decay,
            },
        ]
    )
    steps_per_epoch = math.ceil(len(rows) / config.train.batch_size)
    total_steps = min(config.train.max_steps, steps_per_epoch * config.train.num_epochs)
    scheduler = get_linear_schedule_with_warmup(  # type: ignore[no-untyped-call]
        optimizer,
        num_warmup_steps=min(config.train.warmup_steps, total_steps),
        num_training_steps=total_steps,
    )

    global_step = 0
    start_epoch = 0
    next_offset = 0
    order = np.random.default_rng(config.seed).permutation(len(rows)).astype(np.int64)
    if resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"--resume requested but {checkpoint_path} does not exist")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        query_encoder.load_state_dict(checkpoint["query_encoder"])
        centroid_model.load_state_dict(checkpoint["centroid_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = int(checkpoint["global_step"])
        start_epoch = int(checkpoint["epoch"])
        next_offset = int(checkpoint["next_offset"])
        order = np.asarray(checkpoint["order"], dtype=np.int64)
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        _copy_centroids_to_index(index, centroid_model.scoring_centroids)
        print(f"[train] resume epoch={start_epoch + 1} offset={next_offset} step={global_step}")
    elif metrics_path.exists():
        metrics_path.unlink()

    query_encoder.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = config.train.gradient_accumulation_steps
    epoch = start_epoch
    while epoch < config.train.num_epochs and global_step < total_steps:
        epoch_start = time.perf_counter()
        running_loss = 0.0
        running_mrr = 0.0
        running_batches = 0
        for offset in range(next_offset, len(order), config.train.batch_size):
            selected = order[offset : offset + config.train.batch_size]
            batch_rows = [rows[int(i)] for i in selected]
            texts = [str(row["text"]) for row in batch_rows]
            positives = [
                [int(value) for value in cast(list[Any], row["positive_offsets"])]
                for row in batch_rows
            ]
            tokens = tokenizer(
                [f"{config.model.query_prefix}{text}" for text in texts],
                padding=True,
                truncation=True,
                max_length=config.model.max_query_length,
                return_tensors="pt",
            )
            input_ids = cast(Tensor, tokens["input_ids"]).to(device)
            attention_mask = cast(Tensor, tokens["attention_mask"]).to(device)
            with eval_autocast(device, config.train.autocast_dtype):
                query = query_encoder(input_ids, attention_mask)
            neighbors_np = index.search(
                query.detach().float().cpu().numpy(), config.train.negative_top_k
            )[1]
            neighbors = torch.from_numpy(neighbors_np).to(device=device, dtype=torch.long)
            rotated_query = query.float() @ rotation.T
            loss_output = jpq_weighted_pairwise_loss(
                rotated_query,
                neighbors,
                positives,
                document_codes,
                centroid_model.scoring_centroids,
                lambda_cut=config.train.lambda_cut,
            )
            loss = loss_output.loss / accumulation
            loss.backward()  # type: ignore[no-untyped-call]
            running_loss += float(loss_output.loss.detach())
            running_mrr += loss_output.mrr_at_10
            running_batches += 1

            batch_number = offset // config.train.batch_size + 1
            if batch_number % accumulation != 0:
                continue
            torch.nn.utils.clip_grad_norm_(
                [*query_encoder.parameters(), centroid_model.scoring_centroids],
                config.train.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            _copy_centroids_to_index(index, centroid_model.scoring_centroids)
            next_batch_offset = min(offset + config.train.batch_size, len(order))

            if global_step % config.train.log_every_steps == 0:
                metric = {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "offset": next_batch_offset,
                    "loss": running_loss / running_batches,
                    "mrr@10": running_mrr / running_batches,
                    "encoder_lr": scheduler.get_last_lr()[0],
                    "centroid_lr": scheduler.get_last_lr()[-1],
                    "elapsed_seconds": time.perf_counter() - epoch_start,
                }
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metric) + "\n")
                print(
                    f"[train] epoch={epoch + 1} step={global_step}/{total_steps} "
                    f"loss={metric['loss']:.5f} mrr@10={metric['mrr@10']:.4f}",
                    flush=True,
                )
                running_loss = 0.0
                running_mrr = 0.0
                running_batches = 0
            if global_step % config.train.checkpoint_every_steps == 0:
                _save_training_checkpoint(
                    path=checkpoint_path,
                    index_path=trained_index_path,
                    config=config,
                    query_encoder=query_encoder,
                    centroid_model=centroid_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch,
                    next_offset=next_batch_offset,
                    order=order,
                    index=index,
                )
            if global_step >= total_steps:
                next_offset = next_batch_offset
                break

        if global_step >= total_steps and next_offset < len(order):
            break
        epoch += 1
        next_offset = 0
        order = np.random.default_rng(config.seed + epoch).permutation(len(rows)).astype(np.int64)
        _save_training_checkpoint(
            path=checkpoint_path,
            index_path=trained_index_path,
            config=config,
            query_encoder=query_encoder,
            centroid_model=centroid_model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            epoch=epoch,
            next_offset=0,
            order=order,
            index=index,
        )
        print(f"[train] completed epoch={epoch}/{config.train.num_epochs}", flush=True)

    # Always persist the terminal state, including a max_steps stop mid-epoch.
    _save_training_checkpoint(
        path=checkpoint_path,
        index_path=trained_index_path,
        config=config,
        query_encoder=query_encoder,
        centroid_model=centroid_model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=global_step,
        epoch=epoch,
        next_offset=next_offset,
        order=order,
        index=index,
    )
    print(f"[train] complete at step={global_step}")


def _save_nested_training_checkpoint(
    *,
    path: Path,
    config: JPQConfig,
    query_encoder: JPQQueryEncoder,
    centroid_model: JPQNestedCentroids,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    global_step: int,
    epoch: int,
    next_offset: int,
    order: np.ndarray,
) -> None:
    payload = {
        "protocol": "jpq-source-only-fixed-assignments-nested-bitplanes",
        "config": config.model_dump(mode="json"),
        "query_encoder": query_encoder.state_dict(),
        "nested_centroid_model": centroid_model.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "next_offset": next_offset,
        "order": order,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    _atomic_torch_save(payload, path)


def train_nested(config: JPQConfig, device: torch.device, *, resume: bool) -> None:
    """Jointly train hierarchical 8/16/32 B JPQ scores without curriculum."""
    if not config.nested.enabled or not config.nested.source_output_dir:
        raise ValueError("nested training requires nested.enabled and source_output_dir")
    _seed_everything(config.seed)
    faiss.omp_set_num_threads(config.quantizer.faiss_threads)
    out = Path(config.output_dir)
    source = Path(config.nested.source_output_dir)
    out.mkdir(parents=True, exist_ok=True)
    initial_index_path = source / "source_initial.index"
    initial_quantizer_path = source / "initial_quantizer.npz"
    train_rows_path = source / "source_train_queries.jsonl"
    checkpoint_path = out / "model_last.pt"
    hierarchy_path = out / "nested_hierarchy.npz"
    metrics_path = out / "train_metrics.jsonl"
    for required in (initial_index_path, initial_quantizer_path, train_rows_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing prepared JPQ source artifact: {required}")

    tokenizer = load_transformers_component(
        AutoTokenizer.from_pretrained,
        config.model.encoder_name,
        cache_dir=config.hf_cache_dir,
        local_files_only=config.hf_local_files_only,
    )
    query_encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        encoder_tuning=config.model.encoder_tuning,
        lora_r=config.model.lora_r,
        lora_alpha=config.model.lora_alpha,
        lora_dropout=config.model.lora_dropout,
        lora_target_modules=config.model.lora_target_modules,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    quantizer = np.load(initial_quantizer_path)
    rotation = torch.from_numpy(quantizer["rotation"]).float().to(device)
    assignment_np = quantizer["assignment_centroids"].astype(np.float32)
    source_index = faiss.read_index(str(initial_index_path))
    _source_rotation, source_inner = _unwrap_opq_index(source_index)
    raw_codes = faiss.vector_to_array(source_inner.codes).reshape(
        source_index.ntotal, source_inner.code_size
    )
    if hierarchy_path.exists():
        old_to_new_np = np.load(hierarchy_path)["old_to_new"].astype(np.uint8)
    else:
        old_to_new_np = build_balanced_jpq_hierarchy(
            assignment_np, seed=config.nested.hierarchy_seed
        )
        np.savez(hierarchy_path, old_to_new=old_to_new_np)
    old_to_new_cpu = torch.from_numpy(old_to_new_np.astype(np.int64))
    remapped_codes_cpu = remap_pq_codes(
        torch.from_numpy(raw_codes.copy()).to(torch.uint8), old_to_new_cpu
    )
    old_to_new = old_to_new_cpu.to(device)
    remapped_codes = remapped_codes_cpu.to(device)
    initial_leaf = permute_leaf_centroids(
        torch.from_numpy(assignment_np).float().to(device), old_to_new
    )
    initialized = initialize_nested_centroids(
        initial_leaf,
        remapped_codes,
        config.nested.bits_per_subquantizer,
    )
    centroid_model = JPQNestedCentroids(initialized).to(device)
    codes_by_bits: dict[int, Tensor] = {}
    indexes: dict[int, faiss.IndexPQ] = {}
    dimension = query_encoder.dimension
    for bits in config.nested.bits_per_subquantizer:
        coarse_cpu = coarsen_nested_codes(remapped_codes_cpu, bits)
        codes_by_bits[bits] = coarse_cpu.to(device)
        indexes[bits] = _build_pq_index_from_codes(
            dimension=dimension,
            codes=coarse_cpu.numpy(),
            centroids=centroid_model.for_bits(bits),
            bits_per_subquantizer=bits,
        )
    del raw_codes, source_index, source_inner, remapped_codes_cpu
    rows = _load_training_rows(train_rows_path)

    encoder_decay: list[Tensor] = []
    encoder_no_decay: list[Tensor] = []
    for name, parameter in query_encoder.named_parameters():
        if not parameter.requires_grad:
            continue
        target = (
            encoder_no_decay
            if name.endswith("bias") or "LayerNorm.weight" in name
            else encoder_decay
        )
        target.append(parameter)
    centroid_parameters = list(centroid_model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_decay,
                "lr": config.train.encoder_lr,
                "weight_decay": config.train.weight_decay,
            },
            {"params": encoder_no_decay, "lr": config.train.encoder_lr, "weight_decay": 0.0},
            {
                "params": centroid_parameters,
                "lr": config.train.centroid_lr,
                "weight_decay": config.train.centroid_weight_decay,
            },
        ]
    )
    steps_per_epoch = math.ceil(len(rows) / config.train.batch_size)
    total_steps = min(config.train.max_steps, steps_per_epoch * config.train.num_epochs)
    scheduler = get_linear_schedule_with_warmup(  # type: ignore[no-untyped-call]
        optimizer,
        num_warmup_steps=min(config.train.warmup_steps, total_steps),
        num_training_steps=total_steps,
    )
    global_step = 0
    start_epoch = 0
    next_offset = 0
    order = np.random.default_rng(config.seed).permutation(len(rows)).astype(np.int64)
    if resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"--resume requested but {checkpoint_path} does not exist")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        query_encoder.load_state_dict(checkpoint["query_encoder"])
        centroid_model.load_state_dict(checkpoint["nested_centroid_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = int(checkpoint["global_step"])
        start_epoch = int(checkpoint["epoch"])
        next_offset = int(checkpoint["next_offset"])
        order = np.asarray(checkpoint["order"], dtype=np.int64)
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        print(
            f"[nested-train] resume epoch={start_epoch + 1} offset={next_offset} step={global_step}"
        )
    elif metrics_path.exists():
        metrics_path.unlink()
    for bits, index in indexes.items():
        _copy_centroids_to_pq_index(index, centroid_model.for_bits(bits))

    weights = dict(
        zip(
            config.nested.bits_per_subquantizer,
            config.nested.loss_weights,
            strict=True,
        )
    )
    query_encoder.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = config.train.gradient_accumulation_steps
    epoch = start_epoch
    while epoch < config.train.num_epochs and global_step < total_steps:
        epoch_start = time.perf_counter()
        running_loss = 0.0
        running_mrr = dict.fromkeys(config.nested.bits_per_subquantizer, 0.0)
        running_batches = 0
        for offset in range(next_offset, len(order), config.train.batch_size):
            selected = order[offset : offset + config.train.batch_size]
            batch_rows = [rows[int(i)] for i in selected]
            texts = [str(row["text"]) for row in batch_rows]
            positives = [
                [int(value) for value in cast(list[Any], row["positive_offsets"])]
                for row in batch_rows
            ]
            tokens = tokenizer(
                [f"{config.model.query_prefix}{text}" for text in texts],
                padding=True,
                truncation=True,
                max_length=config.model.max_query_length,
                return_tensors="pt",
            )
            input_ids = cast(Tensor, tokens["input_ids"]).to(device)
            attention_mask = cast(Tensor, tokens["attention_mask"]).to(device)
            with eval_autocast(device, config.train.autocast_dtype):
                query = query_encoder(input_ids, attention_mask)
            rotated_query = query.float() @ rotation.T
            total_loss = rotated_query.sum() * 0.0
            for bits in config.nested.bits_per_subquantizer:
                neighbors_np = indexes[bits].search(
                    rotated_query.detach().cpu().numpy(),
                    config.train.negative_top_k,
                )[1]
                neighbors = torch.from_numpy(neighbors_np).to(device=device, dtype=torch.long)
                normalized_query = rotated_query * math.sqrt(8.0 / bits)
                loss_output = jpq_weighted_pairwise_loss(
                    normalized_query,
                    neighbors,
                    positives,
                    codes_by_bits[bits],
                    centroid_model.for_bits(bits),
                    lambda_cut=config.train.lambda_cut,
                )
                total_loss = total_loss + weights[bits] * loss_output.loss
                running_mrr[bits] += loss_output.mrr_at_10
            (total_loss / accumulation).backward()  # type: ignore[no-untyped-call]
            running_loss += float(total_loss.detach())
            running_batches += 1

            batch_number = offset // config.train.batch_size + 1
            if batch_number % accumulation != 0:
                continue
            torch.nn.utils.clip_grad_norm_(
                [*query_encoder.parameters(), *centroid_parameters],
                config.train.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            for bits, index in indexes.items():
                _copy_centroids_to_pq_index(index, centroid_model.for_bits(bits))
            next_batch_offset = min(offset + config.train.batch_size, len(order))

            if global_step % config.train.log_every_steps == 0:
                metric: dict[str, float | int] = {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "offset": next_batch_offset,
                    "loss": running_loss / running_batches,
                    "encoder_lr": scheduler.get_last_lr()[0],
                    "centroid_lr": scheduler.get_last_lr()[-1],
                    "elapsed_seconds": time.perf_counter() - epoch_start,
                }
                for bits in config.nested.bits_per_subquantizer:
                    byte_width = config.quantizer.subquantizers * bits // 8
                    metric[f"mrr@10_{byte_width}B"] = running_mrr[bits] / running_batches
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metric) + "\n")
                mrr_text = " ".join(
                    f"{config.quantizer.subquantizers * bits // 8}B="
                    f"{metric[f'mrr@10_{config.quantizer.subquantizers * bits // 8}B']:.4f}"
                    for bits in config.nested.bits_per_subquantizer
                )
                print(
                    f"[nested-train] epoch={epoch + 1} step={global_step}/{total_steps} "
                    f"loss={metric['loss']:.5f} {mrr_text}",
                    flush=True,
                )
                running_loss = 0.0
                running_mrr = dict.fromkeys(config.nested.bits_per_subquantizer, 0.0)
                running_batches = 0
            if global_step % config.train.checkpoint_every_steps == 0:
                _save_nested_training_checkpoint(
                    path=checkpoint_path,
                    config=config,
                    query_encoder=query_encoder,
                    centroid_model=centroid_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch,
                    next_offset=next_batch_offset,
                    order=order,
                )
            if global_step >= total_steps:
                next_offset = next_batch_offset
                break

        if global_step >= total_steps and next_offset < len(order):
            break
        epoch += 1
        next_offset = 0
        order = np.random.default_rng(config.seed + epoch).permutation(len(rows)).astype(np.int64)
        _save_nested_training_checkpoint(
            path=checkpoint_path,
            config=config,
            query_encoder=query_encoder,
            centroid_model=centroid_model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            epoch=epoch,
            next_offset=0,
            order=order,
        )
        print(f"[nested-train] completed epoch={epoch}/{config.train.num_epochs}", flush=True)

    _save_nested_training_checkpoint(
        path=checkpoint_path,
        config=config,
        query_encoder=query_encoder,
        centroid_model=centroid_model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=global_step,
        epoch=epoch,
        next_offset=next_offset,
        order=order,
    )
    print(f"[nested-train] complete at step={global_step}")


def _build_eval_data(config: JPQConfig, dataset: str) -> MHRDataModule:
    return MHRDataModule(
        dataset=dataset,
        data_dir=config.eval.data_dir,
        train_split="train",
        eval_split=config.eval.split,
        encoder_name=config.model.encoder_name,
        max_query_length=config.model.max_query_length,
        max_doc_length=config.model.max_doc_length,
        hard_negative_pool_size=1,
        negatives_per_step=1,
        negative_mining="random",
        bm25_pool_size=32,
        bm25_k1=0.9,
        bm25_b=0.4,
        reranker_name="cross-encoder/ms-marco-MiniLM-L6-v2",
        reranker_type="cross_encoder",
        reranker_pool_size=32,
        reranker_batch_size=32,
        reranker_device="cpu",
        query_prefix=config.model.query_prefix,
        doc_prefix=config.model.doc_prefix,
        seed=config.seed,
        require_train=False,
        require_eval=True,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    )


@torch.inference_mode()
def _load_or_encode_reference_side(
    *,
    config: JPQConfig,
    data: MHRDataModule,
    dataset: str,
    side: str,
    encoder: JPQQueryEncoder,
    device: torch.device,
) -> tuple[list[str], Tensor]:
    if side == "query":
        expected = list(data.eval_queries)
        prefix = config.model.query_prefix
        max_length = config.model.max_query_length
        batches = data.iter_eval_query_batches(config.eval.batch_size)
    elif side == "doc":
        expected = list(data.doc_ids)
        prefix = config.model.doc_prefix
        max_length = config.model.max_doc_length
        batches = data.iter_eval_doc_batches(config.eval.batch_size, length_bucketing=True)
    else:
        raise ValueError(f"Unsupported reference side: {side}")
    key = reference_cache_key(
        encoder_name=config.model.encoder_name,
        dataset=dataset,
        split=config.eval.split,
        side=side,
        prefix=prefix,
        max_length=max_length,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        autocast_dtype=config.train.autocast_dtype,
    )
    path = reference_cache_path(config.eval.reference_float_cache_dir, key)
    loaded = load_reference_floats(path, key)
    if loaded is not None and set(loaded[0]) == set(expected):
        print(f"[eval:{dataset}] reference {side} cache hit: {path.name}")
        return loaded

    ids: list[str] = []
    floats: Tensor | None = None  # preallocated: list+cat doubles the peak (2x27 GB on MS MARCO)
    encoder.eval()
    for batch_no, (batch_ids, input_ids, attention_mask) in enumerate(batches, start=1):
        with eval_autocast(device, config.train.autocast_dtype):
            vectors = encoder(input_ids.to(device), attention_mask.to(device))
        if floats is None:
            floats = torch.empty((len(expected), vectors.shape[1]), dtype=torch.float32)
        floats[len(ids) : len(ids) + len(batch_ids)] = vectors.float().cpu()
        ids.extend(batch_ids)
        if side == "doc" and batch_no % 2_000 == 0:
            print(f"[eval:{dataset}] reference-encoded {len(ids):,} documents", flush=True)
    assert floats is not None and len(ids) == floats.shape[0]
    save_reference_floats(path, key, ids, floats)
    return ids, floats


@torch.inference_mode()
def evaluate_dataset(config: JPQConfig, dataset: str, device: torch.device) -> dict[str, object]:
    out = Path(config.output_dir)
    checkpoint = torch.load(out / "model_last.pt", map_location=device, weights_only=False)
    quantizer = np.load(out / "initial_quantizer.npz")
    rotation_np = quantizer["rotation"].astype(np.float32)
    assignment_np = quantizer["assignment_centroids"].astype(np.float32)
    scoring_np = checkpoint["centroid_model"]["scoring_centroids"].detach().float().cpu().numpy()

    query_encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        encoder_tuning=config.model.encoder_tuning,
        lora_r=config.model.lora_r,
        lora_alpha=config.model.lora_alpha,
        lora_dropout=config.model.lora_dropout,
        lora_target_modules=config.model.lora_target_modules,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    query_encoder.load_state_dict(checkpoint["query_encoder"])
    query_encoder.eval()
    reference_encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    reference_encoder.eval()
    data = _build_eval_data(config, dataset)
    reference_query_ids, reference_queries = _load_or_encode_reference_side(
        config=config,
        data=data,
        dataset=dataset,
        side="query",
        encoder=reference_encoder,
        device=device,
    )
    doc_ids, reference_docs = _load_or_encode_reference_side(
        config=config,
        data=data,
        dataset=dataset,
        side="doc",
        encoder=reference_encoder,
        device=device,
    )
    dimension = query_encoder.dimension
    index = faiss.IndexPQ(
        dimension,
        config.quantizer.subquantizers,
        config.quantizer.bits_per_code,
        faiss.METRIC_INNER_PRODUCT,
    )
    faiss.copy_array_to_vector(assignment_np.ravel(), index.pq.centroids)
    index.is_trained = True

    for start in range(0, len(doc_ids), config.eval.batch_size):
        vectors = reference_docs[start : start + config.eval.batch_size]
        rotated = vectors.numpy() @ rotation_np.T
        index.add(rotated)
        if start > 0 and start % (config.eval.batch_size * 2_000) == 0:
            print(f"[eval:{dataset}] indexed {start:,} documents", flush=True)

    # Fixed assignments were made with the initial codebook; search uses learned centroids.
    faiss.copy_array_to_vector(scoring_np.ravel(), index.pq.centroids)
    sync = getattr(index.pq, "sync_transposed_centroids", None)
    if callable(sync):
        sync()
    query_ids: list[str] = []
    query_vectors: list[np.ndarray] = []
    for ids, input_ids, attention_mask in data.iter_eval_query_batches(config.eval.batch_size):
        with eval_autocast(device, config.train.autocast_dtype):
            vectors = query_encoder(input_ids.to(device), attention_mask.to(device))
        query_ids.extend(ids)
        query_vectors.append(vectors.float().cpu().numpy() @ rotation_np.T)
    queries = np.concatenate(query_vectors, axis=0)
    reference_queries_aligned = rows_for_ids(reference_query_ids, reference_queries, query_ids)
    if reference_queries_aligned is None:
        raise RuntimeError(f"Could not align reference queries for {dataset}")
    reference_doc_gpu = reference_docs.to(device)
    _exact_scores, exact_top10 = blockwise_topk(
        reference_queries_aligned.to(device),
        reference_doc_gpu,
        10,
        query_chunk_size=64,
        document_chunk_size=131_072,
    )
    del reference_doc_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    search_k = min(max(config.eval.top_k, config.eval.containment_k_max), len(doc_ids))
    scores, indices = index.search(queries, search_k)
    results: dict[str, dict[str, float]] = {}
    for row, query_id in enumerate(query_ids):
        results[query_id] = {
            doc_ids[int(doc_offset)]: float(score)
            for score, doc_offset in zip(
                scores[row, : config.eval.top_k],
                indices[row, : config.eval.top_k],
                strict=True,
            )
            if doc_offset >= 0
        }
    k_values = sorted({10, config.eval.top_k})
    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(data.eval_qrels, results, k_values)
    serialized = faiss.serialize_index(index)
    storage = jpq_storage_bytes(
        num_documents=len(doc_ids),
        dimension=dimension,
        subquantizers=config.quantizer.subquantizers,
        bits_per_code=config.quantizer.bits_per_code,
    )
    storage["faiss_serialized_bytes"] = len(serialized)
    storage["faiss_serialized_bytes_per_doc"] = len(serialized) / len(doc_ids)
    containment = summarize_ranking_containment(torch.from_numpy(indices.copy()), exact_top10.cpu())
    metrics: dict[str, object] = {
        "dataset": dataset,
        "method": "JPQ-source-32B",
        "checkpoint": str(out / "model_last.pt"),
        "checkpoint_step": int(checkpoint["global_step"]),
        "target_fitting": False,
        "num_documents": len(doc_ids),
        "num_queries": len(query_ids),
        "ndcg@10": float(ndcg["NDCG@10"]),
        f"recall@{config.eval.top_k}": float(recall[f"Recall@{config.eval.top_k}"]),
        f"precision@{config.eval.top_k}": float(precision[f"P@{config.eval.top_k}"]),
        "exact_float_top10_containment": containment,
        "storage": storage,
    }
    result_path = out / f"eval_metrics_{dataset}.json"
    result_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"[eval:{dataset}] NDCG@10={metrics['ndcg@10']:.5f} "
        f"Recall@{config.eval.top_k}={metrics[f'recall@{config.eval.top_k}']:.5f} "
        f"serialized={storage['faiss_serialized_bytes_per_doc']:.2f} B/doc"
    )
    return metrics


def evaluate(config: JPQConfig, device: torch.device, datasets: list[str] | None) -> None:
    selected = datasets or config.eval.datasets
    metrics = [evaluate_dataset(config, dataset, device) for dataset in selected]
    summary = {
        "method": "JPQ-source-32B",
        "datasets": selected,
        "ndcg@10_macro": sum(cast(float, row["ndcg@10"]) for row in metrics) / len(metrics),
        f"recall@{config.eval.top_k}_macro": sum(
            cast(float, row[f"recall@{config.eval.top_k}"]) for row in metrics
        )
        / len(metrics),
        "per_dataset": metrics,
    }
    path = Path(config.output_dir) / "eval_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset"}, indent=2))


def aggregate_evaluation(config: JPQConfig) -> None:
    """Rebuild the full summary after safely sharded per-dataset evaluation."""
    out = Path(config.output_dir)
    metrics = [
        cast(
            dict[str, object],
            json.loads((out / f"eval_metrics_{dataset}.json").read_text(encoding="utf-8")),
        )
        for dataset in config.eval.datasets
    ]
    summary = {
        "method": "JPQ-source-32B",
        "datasets": config.eval.datasets,
        "ndcg@10_macro": sum(cast(float, row["ndcg@10"]) for row in metrics) / len(metrics),
        f"recall@{config.eval.top_k}_macro": sum(
            cast(float, row[f"recall@{config.eval.top_k}"]) for row in metrics
        )
        / len(metrics),
        "per_dataset": metrics,
    }
    path = out / "eval_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset"}, indent=2))


def _multibudget_storage(
    *,
    num_documents: int,
    total_dimension: int,
    total_subquantizers: int,
    active_subquantizers: int,
    bits_per_subquantizer: int,
) -> dict[str, float | int]:
    dsub = total_dimension // total_subquantizers
    payload = num_documents * active_subquantizers * bits_per_subquantizer // 8
    centroids = active_subquantizers * (1 << bits_per_subquantizer) * dsub * 4
    rotation = total_dimension * total_dimension * 4
    ids = num_documents * 8
    total = payload + centroids + rotation + ids
    return {
        "code_payload_bytes_per_doc": active_subquantizers * bits_per_subquantizer // 8,
        "codes_bytes": payload,
        "centroids_bytes": centroids,
        "rotation_bytes": rotation,
        "ids_bytes": ids,
        "total_logical_bytes": total,
        "logical_bytes_per_doc": total / num_documents,
    }


@torch.inference_mode()
def _per_query_metrics(
    qrels: dict[str, dict[str, int]], results: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Per-query NDCG@10 / Recall@100 (BEIR's identical-id filtering) for paired tests."""
    import pytrec_eval

    results = {q: {d: s for d, s in r.items() if d != q} for q, r in results.items()}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
    top10 = {q: dict(sorted(r.items(), key=lambda x: -x[1])[:10]) for q, r in results.items()}
    rr = pytrec_eval.RelevanceEvaluator(qrels, {"recip_rank"}).evaluate(top10)  # MRR@10
    return {
        q: {"ndcg@10": v["ndcg_cut_10"], "recall@100": v["recall_100"], "mrr@10": rr[q]["recip_rank"]}
        for q, v in evaluator.evaluate(results).items()
    }


@torch.no_grad()
def evaluate_multibudget_dataset(
    config: JPQConfig,
    dataset: str,
    device: torch.device,
    *,
    mode: str,
) -> dict[str, object]:
    if mode not in {"literal", "nested"}:
        raise ValueError(f"Unsupported JPQ multibudget mode: {mode}")
    out = Path(config.output_dir)
    checkpoint = torch.load(out / "model_last.pt", map_location=device, weights_only=False)
    quantizer_dir = Path(cast(str, config.nested.source_output_dir)) if mode == "nested" else out
    quantizer = np.load(quantizer_dir / "initial_quantizer.npz")
    rotation_np = quantizer["rotation"].astype(np.float32)
    assignment_np = quantizer["assignment_centroids"].astype(np.float32)
    query_encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        encoder_tuning=config.model.encoder_tuning,
        lora_r=config.model.lora_r,
        lora_alpha=config.model.lora_alpha,
        lora_dropout=config.model.lora_dropout,
        lora_target_modules=config.model.lora_target_modules,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    query_encoder.load_state_dict(checkpoint["query_encoder"])
    query_encoder.eval()
    if mode == "nested":
        hierarchy = np.load(out / "nested_hierarchy.npz")
        old_to_new = torch.from_numpy(hierarchy["old_to_new"].astype(np.int64)).to(device)
        state = cast(dict[str, Tensor], checkpoint["nested_centroid_model"])
        centroids_by_bits = {
            bits: state[f"scoring_centroids.{bits}"].detach().float().to(device)
            for bits in config.nested.bits_per_subquantizer
        }
    else:
        old_to_new = None
        centroids_by_bits = {
            8: checkpoint["centroid_model"]["scoring_centroids"].detach().float().to(device)
        }

    reference_encoder = JPQQueryEncoder(
        config.model.encoder_name,
        pooling=config.model.pooling,
        similarity=config.model.similarity,
        hf_cache_dir=config.hf_cache_dir,
        hf_local_files_only=config.hf_local_files_only,
    ).to(device)
    reference_encoder.eval()
    data = _build_eval_data(config, dataset)
    reference_query_ids, reference_queries = _load_or_encode_reference_side(
        config=config,
        data=data,
        dataset=dataset,
        side="query",
        encoder=reference_encoder,
        device=device,
    )
    doc_ids, reference_docs = _load_or_encode_reference_side(
        config=config,
        data=data,
        dataset=dataset,
        side="doc",
        encoder=reference_encoder,
        device=device,
    )
    dimension = query_encoder.dimension
    subquantizers = config.quantizer.subquantizers
    dsub = dimension // subquantizers
    assignment_index = faiss.IndexPQ(
        dimension,
        subquantizers,
        8,
        faiss.METRIC_INNER_PRODUCT,
    )
    faiss.copy_array_to_vector(assignment_np.ravel(), assignment_index.pq.centroids)
    assignment_index.is_trained = True
    for start in range(0, len(doc_ids), config.eval.batch_size):
        rotated = reference_docs[start : start + config.eval.batch_size].numpy() @ rotation_np.T
        assignment_index.add(rotated)
    raw_codes = faiss.vector_to_array(assignment_index.codes).reshape(
        assignment_index.ntotal, assignment_index.code_size
    )
    document_codes = torch.from_numpy(raw_codes.copy()).to(device=device, dtype=torch.uint8)
    if old_to_new is not None:
        document_codes = remap_pq_codes(document_codes, old_to_new)
    del assignment_index, raw_codes

    query_ids: list[str] = []
    query_vectors: list[np.ndarray] = []
    for ids, input_ids, attention_mask in data.iter_eval_query_batches(config.eval.batch_size):
        with eval_autocast(device, config.train.autocast_dtype):
            vectors = query_encoder(input_ids.to(device), attention_mask.to(device))
        query_ids.extend(ids)
        query_vectors.append(vectors.float().cpu().numpy() @ rotation_np.T)
    queries = np.concatenate(query_vectors, axis=0)
    reference_queries_aligned = rows_for_ids(reference_query_ids, reference_queries, query_ids)
    if reference_queries_aligned is None:
        raise RuntimeError(f"Could not align reference queries for {dataset}")
    reference_doc_gpu = reference_docs.to(device)
    _exact_scores, exact_top10 = blockwise_topk(
        reference_queries_aligned.to(device),
        reference_doc_gpu,
        10,
        query_chunk_size=64,
        document_chunk_size=131_072,
    )
    del reference_doc_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if mode == "nested":
        specs = [
            (
                subquantizers * bits // 8,
                subquantizers,
                bits,
                coarsen_nested_codes(document_codes, bits),
                centroids_by_bits[bits],
                queries,
            )
            for bits in config.nested.bits_per_subquantizer
        ]
    else:
        specs = [
            (
                active,
                active,
                8,
                document_codes[:, :active],
                centroids_by_bits[8][:active],
                queries[:, : active * dsub],
            )
            for active in (8, 16, 32)
        ]
    search_k = min(max(config.eval.top_k, config.eval.containment_k_max), len(doc_ids))
    per_budget: dict[str, object] = {}
    for byte_width, active_m, bits, codes, centroids, budget_queries in specs:
        index = _build_pq_index_from_codes(
            dimension=active_m * dsub,
            codes=codes.cpu().numpy(),
            centroids=centroids,
            bits_per_subquantizer=bits,
        )
        scores, indices = index.search(budget_queries, search_k)
        results: dict[str, dict[str, float]] = {}
        for row, query_id in enumerate(query_ids):
            results[query_id] = {
                doc_ids[int(doc_offset)]: float(score)
                for score, doc_offset in zip(
                    scores[row, : config.eval.top_k],
                    indices[row, : config.eval.top_k],
                    strict=True,
                )
                if doc_offset >= 0
            }
        k_values = sorted({10, config.eval.top_k})
        ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(
            data.eval_qrels, results, k_values
        )
        per_budget[str(byte_width)] = {
            "per_query": _per_query_metrics(data.eval_qrels, results),
            "bytes_per_document": byte_width,
            "subquantizers": active_m,
            "bits_per_subquantizer": bits,
            "ndcg@10": float(ndcg["NDCG@10"]),
            f"recall@{config.eval.top_k}": float(recall[f"Recall@{config.eval.top_k}"]),
            f"precision@{config.eval.top_k}": float(precision[f"P@{config.eval.top_k}"]),
            "exact_float_top10_containment": summarize_ranking_containment(
                torch.from_numpy(indices.copy()), exact_top10.cpu()
            ),
            "storage": _multibudget_storage(
                num_documents=len(doc_ids),
                total_dimension=dimension,
                total_subquantizers=subquantizers,
                active_subquantizers=active_m,
                bits_per_subquantizer=bits,
            ),
        }
        print(
            f"[eval-{mode}:{dataset}] {byte_width}B "
            f"NDCG@10={ndcg['NDCG@10']:.5f} "
            f"Recall@{config.eval.top_k}={recall[f'Recall@{config.eval.top_k}']:.5f}",
            flush=True,
        )
    metrics: dict[str, object] = {
        "dataset": dataset,
        "method": f"JPQ-{mode}-multibudget",
        "checkpoint": str(out / "model_last.pt"),
        "checkpoint_step": int(checkpoint["global_step"]),
        "target_fitting": False,
        "num_documents": len(doc_ids),
        "num_queries": len(query_ids),
        "per_budget": per_budget,
    }
    result_path = out / f"eval_multibudget_metrics_{dataset}.json"
    result_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def evaluate_multibudget(
    config: JPQConfig,
    device: torch.device,
    datasets: list[str] | None,
    *,
    mode: str,
) -> None:
    selected = datasets or config.eval.datasets
    metrics = [
        evaluate_multibudget_dataset(config, dataset, device, mode=mode) for dataset in selected
    ]
    widths = sorted(int(width) for width in cast(dict[str, object], metrics[0]["per_budget"]))
    summary: dict[str, object] = {
        "method": f"JPQ-{mode}-multibudget",
        "datasets": selected,
        "per_budget_macro": {},
        "per_dataset": metrics,
    }
    macro = cast(dict[str, object], summary["per_budget_macro"])
    for width in widths:
        rows = [
            cast(
                dict[str, object],
                cast(dict[str, object], metric["per_budget"])[str(width)],
            )
            for metric in metrics
        ]
        macro[str(width)] = {
            "ndcg@10": sum(cast(float, row["ndcg@10"]) for row in rows) / len(rows),
            f"recall@{config.eval.top_k}": sum(
                cast(float, row[f"recall@{config.eval.top_k}"]) for row in rows
            )
            / len(rows),
        }
    path = Path(config.output_dir) / "eval_multibudget_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset"}, indent=2))


def aggregate_multibudget(config: JPQConfig, *, mode: str) -> None:
    """Aggregate the configured dataset set after parallel multibudget shards."""
    out = Path(config.output_dir)
    metrics = [
        cast(
            dict[str, object],
            json.loads(
                (out / f"eval_multibudget_metrics_{dataset}.json").read_text(encoding="utf-8")
            ),
        )
        for dataset in config.eval.datasets
    ]
    widths = sorted(int(width) for width in cast(dict[str, object], metrics[0]["per_budget"]))
    summary: dict[str, object] = {
        "method": f"JPQ-{mode}-multibudget",
        "datasets": config.eval.datasets,
        "per_budget_macro": {},
        "per_dataset": metrics,
    }
    macro = cast(dict[str, object], summary["per_budget_macro"])
    for width in widths:
        rows = [
            cast(
                dict[str, object],
                cast(dict[str, object], metric["per_budget"])[str(width)],
            )
            for metric in metrics
        ]
        macro[str(width)] = {
            "ndcg@10": sum(cast(float, row["ndcg@10"]) for row in rows) / len(rows),
            f"recall@{config.eval.top_k}": sum(
                cast(float, row[f"recall@{config.eval.top_k}"]) for row in rows
            )
            / len(rows),
        }
    path = out / "eval_multibudget_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_dataset"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "train",
            "eval",
            "aggregate",
            "nested-train",
            "eval-truncated",
            "aggregate-truncated",
            "nested-eval",
            "aggregate-nested",
        ),
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--datasets", nargs="*")
    args = parser.parse_args()
    config = load_jpq_config(args.config)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.stage == "prepare":
        prepare(config, device)
    elif args.stage == "train":
        train(config, device, resume=args.resume)
    elif args.stage == "eval":
        evaluate(config, device, args.datasets)
    elif args.stage == "aggregate":
        aggregate_evaluation(config)
    elif args.stage == "nested-train":
        train_nested(config, device, resume=args.resume)
    elif args.stage == "eval-truncated":
        evaluate_multibudget(config, device, args.datasets, mode="literal")
    elif args.stage == "aggregate-truncated":
        aggregate_multibudget(config, mode="literal")
    elif args.stage == "nested-eval":
        evaluate_multibudget(config, device, args.datasets, mode="nested")
    elif args.stage == "aggregate-nested":
        aggregate_multibudget(config, mode="nested")
    else:
        raise ValueError(f"Unhandled stage: {args.stage}")


if __name__ == "__main__":
    main()
