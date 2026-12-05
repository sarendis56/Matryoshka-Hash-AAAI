"""Configuration schema. Unknown keys are rejected, so a typo cannot silently fall back."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Section):
    dataset: str = "msmarco"
    data_dir: str = "data/beir"
    split: str = "train"
    eval_split: str = "test"
    # "custom" uses eval_datasets; "lightweight", "standard" and "complete" are the
    # bundles in mhr.base.eval_tiers.
    eval_dataset_tier: str = "custom"
    eval_datasets: list[str] = Field(default_factory=list)

    # Hard negatives: BM25 candidates, optionally reranked by a cross-encoder.
    negative_mining: Literal["bm25", "bm25+reranker"] = "bm25+reranker"
    negatives_per_step: int = 1
    hard_negative_pool_size: int = 5
    bm25_pool_size: int = 256
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    reranker_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_type: str = "auto"
    reranker_pool_size: int | None = None
    reranker_batch_size: int | None = None
    reranker_device: str | None = None
    hard_neg_cache_enabled: bool = False
    hard_neg_cache_refresh_epochs: int = 4
    hard_neg_cache_pool_size: int = 64

    # Cached frozen-teacher neighbours (scripts/data/mine_teacher_candidates.py).
    teacher_hard_negatives_path: str | None = None
    teacher_candidates_per_query: int = 0
    teacher_candidate_head_docs: int = 0

    query_prefix: str = ""
    doc_prefix: str = ""

    # Evaluation depth and the candidate-K sweep for float reranking.
    eval_top_k: int = 100
    binary_candidate_k: int = 300
    binary_candidate_ks: list[int] = Field(
        default_factory=lambda: [50, 100, 200, 300, 500, 1000, 1500, 2000]
    )
    binary_candidate_k_ratios: list[float] = Field(default_factory=list)
    binary_candidate_k_ratio: float | None = None
    binary_candidate_k_min: int = 50
    binary_candidate_k_cap: int | None = None
    candidate_k_mode: str = "ratio"

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        if not 1 <= self.negatives_per_step <= self.hard_negative_pool_size:
            raise ValueError("data.negatives_per_step must be in [1, hard_negative_pool_size].")
        if self.eval_top_k < 100:
            raise ValueError("data.eval_top_k must be >= 100 (evaluation reports Recall@100).")
        return self


class ModelConfig(_Section):
    encoder_name: str = "BAAI/bge-base-en-v1.5"
    pooling: Literal["mean", "cls"] = "cls"
    similarity: str = "cosine"
    # Full code length; each entry of granularities is a searchable bit prefix.
    code_bits: int = 256
    granularities: list[int] = Field(default_factory=lambda: [64, 128, 256])
    # Stage II residual adaptor over the frozen Stage I logits.
    code_adaptor_type: Literal["none", "residual_mlp", "residual_mlp_cascade"] = "none"
    code_adaptor_hidden_dim: int | None = None
    code_adaptor_depth: int = Field(default=2, ge=2)
    encoder_tuning: Literal["lora", "full", "freeze"] = "lora"
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: list[str] | str = "all-linear"

    @model_validator(mode="after")
    def _check(self) -> ModelConfig:
        gs = self.granularities
        if not gs or any(g <= 0 for g in gs) or sorted(set(gs)) != gs:
            raise ValueError("model.granularities must be positive and strictly ascending.")
        if gs[-1] != self.code_bits:
            raise ValueError("The largest granularity must equal model.code_bits.")
        return self


class OptimConfig(_Section):
    encoder_lr: float = 1e-5
    heads_lr: float = 2e-4
    weight_decay: float = 0.01
    # Weight decay of the hash head and adaptor.
    heads_weight_decay: float = 0.0
    batch_size: int = 64
    eval_batch_size: int | None = None
    num_epochs: int = 8
    steps_per_epoch: int = 600
    max_query_length: int = 48
    max_doc_length: int = 512
    # "fp32" reproduces the paper; "tf32" and "bf16" train faster.
    train_precision: Literal["fp32", "tf32", "bf16"] = "fp32"
    eval_autocast_dtype: Literal["fp32", "bf16"] = "bf16"
    eval_compile: bool = False
    eval_doc_length_bucketing: bool = True


class StageConfig(_Section):
    # tanh(beta * z) sharpness: beta_start -> beta_mid over beta_mid_fraction, then -> beta_end.
    beta_start: float = 1.0
    beta_mid: float | None = 2.5
    beta_mid_fraction: float = 0.33
    beta_end: float = 2.5
    # Train one prefix width at a time, in this order (the "sequential widths" ablation).
    progressive_ranking_widths: list[int] = Field(default_factory=list)


class LossConfig(_Section):
    # Softplus ranking over mined negatives, applied to every prefix.
    lambda_bin: float = 3.0
    bin_temperature: float = 0.1
    # Hard-sign the document side (straight-through), matching asymmetric search.
    asymmetric_ranking: bool = True
    # Query representation in the ranking and distillation scores.
    query_score_transform: Literal["tanh", "raw"] = "tanh"
    # Distillation from the frozen float encoder over the in-batch documents.
    lambda_hash_rank_distill: float = 0.0
    distill_temperature: float = 0.1
    # Distillation from the frozen float encoder over cached global candidates.
    lambda_global_teacher_rank: float = 0.0
    global_teacher_rank_temperature: float = 0.1
    # Stage II anchor: distillation from the frozen Stage I code into every prefix.
    lambda_source_code_rank_distill: float = 0.0
    source_code_distill_temperature: float = 0.1
    source_code_distill_active_granularities: list[int] = Field(default_factory=list)
    source_code_distill_granularity_weights: list[float] = Field(default_factory=list)
    # Cross-encoder listwise distillation and false-negative filtering.
    lambda_ce_distill: float = 0.0
    ce_distill_temperature: float = 1.0
    ce_false_neg_margin: float = 0.0
    # Prefix weights (alpha), normalised to mean 1. Empty means uniform.
    granularity_weights: list[float] = Field(default_factory=list)
    lambda_bal: float = 0.01
    lambda_gor: float = 0.0
    gor_granularity_weights: list[float] = Field(default_factory=list)


class EvalConfig(_Section):
    # "backbone" reranks with the frozen encoder; "trained" with the adapted one.
    rerank_float_source: Literal["backbone", "trained"] = "backbone"
    # Continuous query logits against binary document codes (the paper's scorer).
    asymmetric_scoring: bool = True
    cascade: bool = True
    cascade_coarse_bits: int | None = None
    cascade_expand_factor: int = 4
    reference_float_cache: bool = True
    reference_float_cache_dir: str = "outputs/reference_float_cache"


class MHRConfig(_Section):
    seed: int = 42
    output_dir: str = "outputs/dev"
    hf_cache_dir: str | None = None
    hf_local_files_only: bool = False
    # Stage I checkpoint to freeze under a new adaptor. Unset for Stage I.
    init_checkpoint: str | None = None
    # Train on a mix of datasets instead of data.dataset (in-distribution supplement).
    train_datasets: list[str] = Field(default_factory=list)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    stages: StageConfig = Field(default_factory=StageConfig)
    losses: LossConfig = Field(default_factory=LossConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @model_validator(mode="after")
    def _check(self) -> MHRConfig:
        n = len(self.model.granularities)
        for name in (
            "granularity_weights",
            "gor_granularity_weights",
            "source_code_distill_granularity_weights",
        ):
            weights = getattr(self.losses, name)
            if weights and (len(weights) != n or min(weights) < 0 or sum(weights) <= 0):
                raise ValueError(f"losses.{name} needs {n} non-negative weights, not all zero.")
        for widths in (
            self.stages.progressive_ranking_widths,
            self.losses.source_code_distill_active_granularities,
        ):
            if not set(widths) <= set(self.model.granularities):
                raise ValueError(f"Widths {widths} must come from model.granularities.")
        if (self.init_checkpoint is None) != (self.model.code_adaptor_type == "none"):
            raise ValueError("Stage II needs both init_checkpoint and model.code_adaptor_type.")
        if self.losses.lambda_source_code_rank_distill > 0 and self.init_checkpoint is None:
            raise ValueError("lambda_source_code_rank_distill needs init_checkpoint.")
        if self.losses.lambda_global_teacher_rank > 0 and (
            not self.data.teacher_hard_negatives_path
            or self.data.teacher_candidates_per_query <= 0
            or not 0
            <= self.data.teacher_candidate_head_docs
            <= self.data.teacher_candidates_per_query
        ):
            raise ValueError("lambda_global_teacher_rank needs the data.teacher_* settings.")
        return self


def load_config(path: str | Path) -> MHRConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return MHRConfig.model_validate(raw)
