"""Same-backbone JPQ baseline primitives.

The implementation follows the official JPQ training protocol while using the
modern encoder/tokenizer stack already used by MHR:

* document-to-centroid assignments are fixed after source OPQ/PQ initialization;
* the query encoder and PQ centroid vectors are jointly optimized;
* hard negatives are refreshed by searching the current compact index;
* target documents are assigned with the *initial* centroids and scored with
  the learned centroids, matching the official zero-shot evaluator.

This module intentionally contains no target-domain fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model
from pydantic import BaseModel, Field, model_validator
from torch import Tensor, nn
from transformers import AutoModel

from mhr.base.hf import load_transformers_component


class JPQModelConfig(BaseModel):
    encoder_name: str = "BAAI/bge-base-en-v1.5"
    pooling: Literal["cls", "mean"] = "cls"
    similarity: Literal["cosine", "dot"] = "cosine"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    doc_prefix: str = ""
    max_query_length: int = 48
    max_doc_length: int = 512
    encoder_tuning: Literal["full", "lora"] = "full"
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: str | list[str] = "all-linear"


class JPQQuantizerConfig(BaseModel):
    subquantizers: int = 32
    bits_per_code: int = 8
    train_sample_size: int = 262_144
    encode_batch_size: int = 512
    faiss_threads: int = 32

    @model_validator(mode="after")
    def _validate_quantizer(self) -> JPQQuantizerConfig:
        if self.subquantizers <= 0:
            raise ValueError("subquantizers must be positive")
        if self.bits_per_code != 8:
            raise ValueError("The matching JPQ baseline currently requires 8-bit subquantizers")
        if self.train_sample_size < 256 * self.subquantizers:
            raise ValueError("train_sample_size is too small for 256-way subquantizers")
        return self


class JPQTrainConfig(BaseModel):
    data_dir: str = "data/beir"
    dataset: str = "msmarco"
    split: str = "train"
    batch_size: int = 32
    num_epochs: int = 6
    max_steps: int = 50_000
    negative_top_k: int = 200
    lambda_cut: int = 200
    encoder_lr: float = 5e-6
    centroid_lr: float = 2e-5
    weight_decay: float = 0.01
    centroid_weight_decay: float = 0.0
    warmup_steps: int = 2_000
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    autocast_dtype: Literal["fp32", "bf16", "fp16"] = "bf16"
    log_every_steps: int = 100
    checkpoint_every_steps: int = 5_000


class JPQEvalConfig(BaseModel):
    data_dir: str = "data/beir"
    split: str = "test"
    datasets: list[str] = Field(
        default_factory=lambda: [
            "quora",
            "nq",
            "hotpotqa",
            "dbpedia-entity",
            "fever",
            "trec-covid",
            "climate-fever",
        ]
    )
    batch_size: int = 512
    top_k: int = 100
    containment_k_max: int = 20_000
    reference_float_cache_dir: str = "outputs/reference_float_cache"


class JPQNestedConfig(BaseModel):
    enabled: bool = False
    source_output_dir: str | None = None
    bits_per_subquantizer: list[int] = Field(default_factory=lambda: [2, 4, 8])
    loss_weights: list[float] = Field(default_factory=lambda: [0.2, 0.3, 0.5])
    hierarchy_seed: int = 42

    @model_validator(mode="after")
    def _validate_nested(self) -> JPQNestedConfig:
        if self.bits_per_subquantizer != sorted(set(self.bits_per_subquantizer)):
            raise ValueError("nested bits_per_subquantizer must be sorted and unique")
        if not self.bits_per_subquantizer or self.bits_per_subquantizer[-1] != 8:
            raise ValueError("nested bits_per_subquantizer must end at the 8-bit JPQ leaves")
        if any(bits <= 0 or 8 % bits != 0 for bits in self.bits_per_subquantizer):
            raise ValueError("nested JPQ currently supports positive divisors of 8")
        if len(self.loss_weights) != len(self.bits_per_subquantizer):
            raise ValueError("nested loss_weights must match bits_per_subquantizer")
        if any(weight <= 0 for weight in self.loss_weights):
            raise ValueError("nested loss_weights must be positive")
        total = sum(self.loss_weights)
        self.loss_weights = [weight / total for weight in self.loss_weights]
        if self.enabled and not self.source_output_dir:
            raise ValueError("nested source_output_dir is required when nested training is enabled")
        return self


class JPQConfig(BaseModel):
    seed: int = 42
    output_dir: str = "outputs/baselines/jpq_bge_msmarco_32B"
    hf_cache_dir: str | None = None
    hf_local_files_only: bool = False
    model: JPQModelConfig = Field(default_factory=JPQModelConfig)
    quantizer: JPQQuantizerConfig = Field(default_factory=JPQQuantizerConfig)
    train: JPQTrainConfig = Field(default_factory=JPQTrainConfig)
    eval: JPQEvalConfig = Field(default_factory=JPQEvalConfig)
    nested: JPQNestedConfig = Field(default_factory=JPQNestedConfig)


def load_jpq_config(path: str | Path) -> JPQConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return JPQConfig.model_validate(raw)


class JPQQueryEncoder(nn.Module):
    """Trainable JPQ query tower initialized from the retrieval backbone."""

    def __init__(
        self,
        encoder_name: str,
        *,
        pooling: str,
        similarity: str,
        encoder_tuning: str = "full",
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: str | list[str] = "all-linear",
        hf_cache_dir: str | None = None,
        hf_local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = load_transformers_component(
            AutoModel.from_pretrained,
            encoder_name,
            cache_dir=hf_cache_dir,
            local_files_only=hf_local_files_only,
        )
        if encoder_tuning == "lora":
            self.encoder = get_peft_model(
                self.encoder,
                LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    bias="none",
                    target_modules=lora_target_modules,
                ),
            )
        elif encoder_tuning != "full":
            raise ValueError(f"Unsupported JPQ encoder_tuning={encoder_tuning!r}")
        self.pooling = pooling
        self.similarity = similarity

    @property
    def dimension(self) -> int:
        hidden_size = getattr(self.encoder.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Encoder config has no hidden_size")
        return int(hidden_size)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = cast(Tensor, output.last_hidden_state)
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        if self.similarity == "cosine":
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled


class JPQCentroids(nn.Module):
    """Trainable scoring centroids with immutable target assignment centroids."""

    def __init__(self, initial_centroids: Tensor) -> None:
        super().__init__()
        if initial_centroids.ndim != 3:
            raise ValueError("initial_centroids must have shape [M, K, dsub]")
        self.register_buffer("assignment_centroids", initial_centroids.detach().clone())
        self.scoring_centroids = nn.Parameter(initial_centroids.detach().clone())

    @property
    def subquantizers(self) -> int:
        return int(self.scoring_centroids.shape[0])

    @property
    def dimension(self) -> int:
        return int(self.scoring_centroids.shape[0] * self.scoring_centroids.shape[2])

class JPQNestedCentroids(nn.Module):
    """Scoring centroids for nested 2/4/8-bit levels of one JPQ code."""

    def __init__(self, centroids_by_bits: dict[int, Tensor]) -> None:
        super().__init__()
        if not centroids_by_bits or max(centroids_by_bits) != 8:
            raise ValueError("Nested JPQ centroids must include the 8-bit leaf level")
        self.scoring_centroids = nn.ParameterDict(
            {
                str(bits): nn.Parameter(centroids.detach().clone())
                for bits, centroids in sorted(centroids_by_bits.items())
            }
        )

    @property
    def bits(self) -> list[int]:
        return sorted(int(key) for key in self.scoring_centroids)

    def for_bits(self, bits: int) -> Tensor:
        key = str(bits)
        if key not in self.scoring_centroids:
            raise KeyError(f"No nested JPQ centroids for {bits} bits per subquantizer")
        return self.scoring_centroids[key]


def _balanced_four_way_partition(vectors: np.ndarray, *, seed: int) -> list[np.ndarray]:
    """Deterministically split vectors into four equal-size geometry-aware groups."""
    if vectors.ndim != 2 or vectors.shape[0] % 4:
        raise ValueError("Balanced four-way partition requires [N,D] with N divisible by four")
    rng = np.random.default_rng(seed)
    count = vectors.shape[0]
    capacity = count // 4
    first = int(rng.integers(count))
    center_ids = [first]
    while len(center_ids) < 4:
        chosen = vectors[np.asarray(center_ids)]
        distance = ((vectors[:, None, :] - chosen[None, :, :]) ** 2).sum(axis=2)
        center_ids.append(int(distance.min(axis=1).argmax()))
    centers = vectors[np.asarray(center_ids)].copy()
    assignment = np.zeros(count, dtype=np.int64)
    for _iteration in range(20):
        distance = ((vectors[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        preference = np.argsort(distance, axis=1)
        margin = np.partition(distance, 1, axis=1)[:, 1] - distance.min(axis=1)
        order = np.argsort(-margin, kind="stable")
        remaining = np.full(4, capacity, dtype=np.int64)
        updated = np.empty(count, dtype=np.int64)
        for row in order:
            for cluster in preference[row]:
                if remaining[cluster] > 0:
                    updated[row] = cluster
                    remaining[cluster] -= 1
                    break
        new_centers = np.stack([vectors[updated == group].mean(axis=0) for group in range(4)])
        if np.array_equal(updated, assignment):
            centers = new_centers
            assignment = updated
            break
        centers = new_centers
        assignment = updated
    return [np.flatnonzero(assignment == group) for group in range(4)]


def build_balanced_jpq_hierarchy(
    assignment_centroids: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    """Map old 8-bit leaf ids to balanced hierarchical 2/4/8-bit ids.

    The returned array has shape ``[M,256]`` and stores ``new_id`` at each
    ``[subquantizer, old_id]``. Contiguous high-bit ranges form the four
    2-bit parents and sixteen 4-bit parents. Permuting leaves this way keeps
    the complete 8-bit JPQ score exactly unchanged.
    """
    if assignment_centroids.ndim != 3 or assignment_centroids.shape[1] != 256:
        raise ValueError("Expected assignment centroids with shape [M,256,dsub]")
    mappings = np.empty(assignment_centroids.shape[:2], dtype=np.uint8)
    for subquantizer, vectors in enumerate(assignment_centroids):
        leaf_order: list[int] = []
        coarse_groups = _balanced_four_way_partition(
            vectors, seed=seed + 1_009 * subquantizer
        )
        for coarse_no, coarse_local in enumerate(coarse_groups):
            middle_groups = _balanced_four_way_partition(
                vectors[coarse_local],
                seed=seed + 1_009 * subquantizer + 37 * (coarse_no + 1),
            )
            for middle_local in middle_groups:
                leaves = coarse_local[middle_local]
                leaf_order.extend(sorted(int(value) for value in leaves))
        if len(leaf_order) != 256 or len(set(leaf_order)) != 256:
            raise RuntimeError("Hierarchy construction did not produce a leaf permutation")
        for new_id, old_id in enumerate(leaf_order):
            mappings[subquantizer, old_id] = new_id
    return mappings


def remap_pq_codes(codes: Tensor, old_to_new: Tensor) -> Tensor:
    """Apply a per-subquantizer leaf permutation to ``[N,M]`` uint8 codes."""
    if codes.ndim != 2 or old_to_new.ndim != 2:
        raise ValueError("Expected codes [N,M] and old_to_new [M,256]")
    if codes.shape[1] != old_to_new.shape[0] or old_to_new.shape[1] != 256:
        raise ValueError("Code width and hierarchy mapping are incompatible")
    columns = torch.arange(codes.shape[1], device=codes.device)[None, :]
    return old_to_new[columns, codes.long()].to(torch.uint8)


def coarsen_nested_codes(codes: Tensor, bits: int) -> Tensor:
    """Return the high-bit hierarchical ids used at one nested budget."""
    if bits <= 0 or bits > 8:
        raise ValueError("bits must lie in [1,8]")
    return torch.bitwise_right_shift(codes, 8 - bits).to(torch.uint8)


def permute_leaf_centroids(centroids: Tensor, old_to_new: Tensor) -> Tensor:
    """Permute leaf centroids consistently with :func:`remap_pq_codes`."""
    if centroids.ndim != 3 or old_to_new.shape != centroids.shape[:2]:
        raise ValueError("Centroids and hierarchy mapping are incompatible")
    result = torch.empty_like(centroids)
    result.scatter_(
        1,
        old_to_new.long().unsqueeze(-1).expand_as(centroids),
        centroids,
    )
    return result


def initialize_nested_centroids(
    permuted_leaf_centroids: Tensor,
    remapped_source_codes: Tensor,
    bits_per_subquantizer: list[int],
) -> dict[int, Tensor]:
    """Initialize parent scoring centroids by source-frequency-weighted leaf means."""
    if permuted_leaf_centroids.ndim != 3 or permuted_leaf_centroids.shape[1] != 256:
        raise ValueError("Expected permuted leaf centroids [M,256,dsub]")
    if remapped_source_codes.ndim != 2:
        raise ValueError("Expected remapped source codes [N,M]")
    m, _, dsub = permuted_leaf_centroids.shape
    if remapped_source_codes.shape[1] != m:
        raise ValueError("Source-code width does not match centroids")
    counts = torch.stack(
        [
            torch.bincount(remapped_source_codes[:, column].long(), minlength=256)
            for column in range(m)
        ]
    ).to(device=permuted_leaf_centroids.device, dtype=permuted_leaf_centroids.dtype)
    levels: dict[int, Tensor] = {}
    for bits in bits_per_subquantizer:
        if bits == 8:
            levels[bits] = permuted_leaf_centroids.detach().clone()
            continue
        groups = 1 << bits
        leaves_per_group = 256 // groups
        leaves = permuted_leaf_centroids.reshape(m, groups, leaves_per_group, dsub)
        weights = counts.reshape(m, groups, leaves_per_group, 1)
        denominator = weights.sum(dim=2).clamp_min(1.0)
        levels[bits] = (leaves * weights).sum(dim=2) / denominator
    return levels


def reconstruct_pq_codes(codes: Tensor, centroids: Tensor) -> Tensor:
    """Reconstruct rows from uint8/long PQ codes without materializing one-hot tensors."""
    if codes.ndim != 2 or centroids.ndim != 3:
        raise ValueError("Expected codes [N,M] and centroids [M,K,dsub]")
    if codes.shape[1] != centroids.shape[0]:
        raise ValueError("Code width does not match number of subquantizers")
    m = centroids.shape[0]
    first = torch.arange(m, device=codes.device).expand(codes.shape[0], m)
    pieces = centroids[first, codes.long()]
    return pieces.reshape(codes.shape[0], -1)


@dataclass(frozen=True)
class JPQLossOutput:
    loss: Tensor
    mrr_at_10: float
    valid_queries: int


def jpq_weighted_pairwise_loss(
    query_embeddings: Tensor,
    neighbor_ids: Tensor,
    positive_ids: list[list[int]],
    document_codes: Tensor,
    centroids: Tensor,
    *,
    lambda_cut: int,
) -> JPQLossOutput:
    """Official JPQ LambdaRank-style softplus pairwise objective.

    ``neighbor_ids`` are ordered retrieval results under the current compact
    index. Missing labeled positives are appended before scoring, exactly as in
    the official implementation. Their appended rank receives zero weight when
    it lies below ``lambda_cut``.
    """
    if query_embeddings.shape[0] != neighbor_ids.shape[0]:
        raise ValueError("query and neighbor batch sizes differ")
    losses: list[Tensor] = []
    reciprocal_rank = 0.0
    for query, retrieved, positives in zip(
        query_embeddings, neighbor_ids, positive_ids, strict=True
    ):
        positive = torch.as_tensor(sorted(set(positives)), device=retrieved.device)
        if positive.numel() == 0:
            continue
        labels = (retrieved[:, None] == positive[None, :]).any(dim=1)
        found = retrieved[labels]
        missing = positive[(positive[:, None] != found[None, :]).all(dim=1)]
        if missing.numel() > 0:
            retrieved = torch.cat((retrieved, missing))
            labels = torch.cat(
                (labels, torch.ones(missing.numel(), dtype=torch.bool, device=labels.device))
            )

        positions = torch.arange(1, retrieved.numel() + 1, device=retrieved.device)
        first_positive = positions[labels][0].item()
        if first_positive <= 10:
            reciprocal_rank += 1.0 / float(first_positive)

        docs = reconstruct_pq_codes(document_codes[retrieved].long(), centroids)
        scores = docs @ query
        rel_scores = scores[labels]
        irr_scores = scores[~labels]
        if rel_scores.numel() == 0 or irr_scores.numel() == 0:
            continue
        rel_positions = positions[labels]
        irr_positions = positions[~labels]
        rel_weights = rel_positions.reciprocal()
        irr_weights = irr_positions.reciprocal()
        if lambda_cut > 0:
            rel_weights = rel_weights * (rel_positions <= lambda_cut)
            irr_weights = irr_weights * (irr_positions <= lambda_cut)
        pair_difference = irr_scores[None, :] - rel_scores[:, None]
        pair_weights = (irr_weights[None, :] - rel_weights[:, None]).abs()
        losses.append((torch.nn.functional.softplus(pair_difference) * pair_weights).mean())

    if not losses:
        zero = query_embeddings.sum() * 0.0
        return JPQLossOutput(loss=zero, mrr_at_10=0.0, valid_queries=0)
    return JPQLossOutput(
        loss=torch.stack(losses).mean(),
        mrr_at_10=reciprocal_rank / query_embeddings.shape[0],
        valid_queries=len(losses),
    )


def jpq_storage_bytes(
    *,
    num_documents: int,
    dimension: int,
    subquantizers: int,
    bits_per_code: int = 8,
    id_bytes: int = 8,
) -> dict[str, float | int]:
    """Logical persisted storage, including codebooks, rotation, and row IDs."""
    if num_documents <= 0:
        raise ValueError("num_documents must be positive")
    if dimension % subquantizers != 0:
        raise ValueError("dimension must be divisible by subquantizers")
    ksub = 1 << bits_per_code
    code_bytes_per_doc = subquantizers * bits_per_code // 8
    codes = num_documents * code_bytes_per_doc
    centroids = subquantizers * ksub * (dimension // subquantizers) * 4
    rotation = dimension * dimension * 4
    ids = num_documents * id_bytes
    total = codes + centroids + rotation + ids
    return {
        "num_documents": num_documents,
        "code_payload_bytes_per_doc": code_bytes_per_doc,
        "codes_bytes": codes,
        "centroids_bytes": centroids,
        "rotation_bytes": rotation,
        "ids_bytes": ids,
        "total_logical_bytes": total,
        "logical_bytes_per_doc": total / num_documents,
    }


