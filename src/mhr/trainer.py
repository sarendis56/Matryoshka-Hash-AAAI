"""MHR training (Stage I and Stage II) and per-width evaluation.

Stage I adapts the encoder with LoRA and learns the full-width code. Stage II
freezes that model and trains a residual adaptor whose output is searchable at
every prefix width. Evaluation encodes the corpus once and reports every width,
with optional reranking by the frozen encoder's float embeddings.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import torch
from beir.retrieval.evaluation import EvaluateRetrieval
from peft import LoraConfig, get_peft_model
from torch import Tensor
from torch.nn import Module
from torch.optim import AdamW
from transformers import AutoModel

from mhr.base.eval_tiers import resolve_candidate_ks, resolve_eval_datasets
from mhr.base.hf import load_transformers_component
from mhr.base.inference import apply_train_precision, eval_autocast, maybe_compile_eval_forward
from mhr.base.schedule import beta_for_epoch
from mhr.base.topk import deterministic_topk
from mhr.config import MHRConfig
from mhr.containment import DEFAULT_CONTAINMENT_K, summarize_ranking_containment
from mhr.data import MHRDataModule, MixedTrainDataModule, TeacherCandidateBatch
from mhr.losses import (
    balance_loss,
    matryoshka_binary_ranking,
    matryoshka_ce_distillation,
    matryoshka_gor,
    matryoshka_hash_rank_distillation,
    matryoshka_source_code_rank_distillation,
    resolve_granularity_weights,
)
from mhr.models import MatryoshkaHashRetriever
from mhr.reference_cache import (
    load_embedding_rows,
    load_reference_floats,
    reference_cache_key,
    reference_cache_path,
    rows_for_ids,
    save_embedding_rows,
    save_reference_floats,
    shared_document_cache_dataset,
    sibling_document_dataset,
)


def eval_metrics_filename_for_dataset(dataset: str) -> str:
    slug = dataset.replace("/", "-").replace(":", "-")
    return f"eval_metrics_{slug}.json"


class MHRTrainer:
    def __init__(
        self, config: MHRConfig, device: str, for_training: bool = True, verbose: bool = False
    ) -> None:
        self.cfg = config
        self.verbose = verbose
        self.device = torch.device(device)
        out = Path(config.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.train_metrics_path = out / "train_metrics.jsonl"
        self.ckpt_last_path = out / "model_last.pt"
        self.loaded_checkpoint_path: str | None = None
        self.loaded_checkpoint_epoch: int | None = None
        self.loaded_checkpoint_config: dict[str, Any] | None = None
        self._q_soft_cache: tuple[list[str], Tensor] | None = None

        self.granularities = list(config.model.granularities)
        self.granularity_weights = resolve_granularity_weights(
            self.granularities, config.losses.granularity_weights
        )
        source_weights = config.losses.source_code_distill_granularity_weights
        self.source_code_distill_weights: list[float] | None = (
            resolve_granularity_weights(self.granularities, source_weights)
            if source_weights
            else None
        )
        self._active_ranking_width: int | None = None
        source_widths = config.losses.source_code_distill_active_granularities
        self.source_code_distill_active_granularities: set[int] | None = (
            set(source_widths) if source_widths else None
        )

        self.model = MatryoshkaHashRetriever(
            encoder_name=config.model.encoder_name,
            code_bits=config.model.code_bits,
            granularities=self.granularities,
            pooling=config.model.pooling,
            code_adaptor_type=config.model.code_adaptor_type,
            code_adaptor_hidden_dim=config.model.code_adaptor_hidden_dim,
            code_adaptor_depth=config.model.code_adaptor_depth,
            hf_cache_dir=config.hf_cache_dir,
            hf_local_files_only=config.hf_local_files_only,
        ).to(self.device)
        # Stage II: freeze the Stage I checkpoint and train only the adaptor.
        self._code_adaptor_only = for_training and config.init_checkpoint is not None
        self._configure_encoder_tuning()
        if self._code_adaptor_only:
            self._load_code_adaptor_source(cast(str, config.init_checkpoint))
        if for_training:
            self._configure_training_memory()

        # The frozen backbone provides the float teacher in training and the
        # reranking floats in evaluation.
        self._encoder_is_backbone = config.model.encoder_tuning == "freeze"
        self._distill_active = for_training and (
            config.losses.lambda_hash_rank_distill > 0
            or config.losses.lambda_global_teacher_rank > 0
        )
        self.reference_encoder: Module | None = None
        if not self._encoder_is_backbone and (
            self._distill_active or config.eval.rerank_float_source == "backbone"
        ):
            reference = load_transformers_component(
                AutoModel.from_pretrained,
                config.model.encoder_name,
                cache_dir=config.hf_cache_dir,
                local_files_only=config.hf_local_files_only,
            ).to(self.device)
            reference.eval()
            for p in reference.parameters():
                p.requires_grad = False
            self.reference_encoder = reference

        encoder_params = [p for p in self.model.encoder.parameters() if p.requires_grad]
        head_params = [p for p in self.model.binary_head.parameters() if p.requires_grad] + [
            p for p in self.model.code_adaptor.parameters() if p.requires_grad
        ]
        param_groups: list[dict[str, object]] = []
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": config.optim.encoder_lr})
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": config.optim.heads_lr,
                    "weight_decay": config.optim.heads_weight_decay,
                }
            )
        self.opt = AdamW(param_groups, weight_decay=config.optim.weight_decay)
        self._grad_norm_params = {"encoder": encoder_params, "heads": head_params}

        self.gor_weights = (
            resolve_granularity_weights(self.granularities, config.losses.gor_granularity_weights)
            if config.losses.gor_granularity_weights
            else self.granularity_weights
        )
        # Raw batch texts are needed only by the cross-encoder teacher.
        self._ce_distill = for_training and config.losses.lambda_ce_distill > 0

        self._effective_reranker_device = self._resolve_effective_reranker_device(
            config.data.reranker_device
        )
        # self.data carries the FULL MHRDataModule interface at every access:
        # during training it may be the mix (which provides the training subset),
        # and during eval the trainer swaps it for a per-dataset MHRDataModule.
        self.data: MHRDataModule
        if for_training and config.train_datasets:
            eval_ds = set(resolve_eval_datasets(config.data))
            leak = [d for d in config.train_datasets if d in eval_ds]
            if leak:
                raise ValueError(
                    f"train_datasets overlap the eval set (data leakage): {sorted(leak)}. "
                    f"Eval datasets ({sorted(eval_ds)}) must be held out of training."
                )
            self.data = MixedTrainDataModule(  # type: ignore[assignment]
                [
                    self._build_train_data_module(ds, for_training=True)
                    for ds in config.train_datasets
                ],
                seed=config.seed,
                verbose=self.verbose,
            )
        else:
            self.data = self._build_train_data_module(
                config.data.dataset, for_training=for_training
            )

    def _build_train_data_module(self, dataset: str, *, for_training: bool) -> MHRDataModule:
        config = self.cfg
        return MHRDataModule(
            dataset=dataset,
            data_dir=config.data.data_dir,
            train_split=config.data.split,
            eval_split=config.data.eval_split,
            encoder_name=config.model.encoder_name,
            max_query_length=config.optim.max_query_length,
            max_doc_length=config.optim.max_doc_length,
            hard_negative_pool_size=config.data.hard_negative_pool_size,
            negatives_per_step=config.data.negatives_per_step,
            negative_mining=config.data.negative_mining,
            bm25_pool_size=config.data.bm25_pool_size,
            bm25_k1=config.data.bm25_k1,
            bm25_b=config.data.bm25_b,
            reranker_name=config.data.reranker_name,
            reranker_type=config.data.reranker_type,
            reranker_pool_size=config.data.reranker_pool_size,
            reranker_batch_size=config.data.reranker_batch_size,
            reranker_device=self._effective_reranker_device,
            query_prefix=config.data.query_prefix,
            doc_prefix=config.data.doc_prefix,
            seed=config.seed,
            require_train=for_training,
            require_eval=not for_training,
            verbose=self.verbose,
            hf_cache_dir=config.hf_cache_dir,
            hf_local_files_only=config.hf_local_files_only,
            hard_neg_cache_enabled=config.data.hard_neg_cache_enabled,
            hard_neg_cache_refresh_epochs=config.data.hard_neg_cache_refresh_epochs,
            hard_neg_cache_pool_size=config.data.hard_neg_cache_pool_size,
            teacher_hard_negatives_path=config.data.teacher_hard_negatives_path,
        )

    # ------------------------------------------------------------------
    # Setup helpers (mirroring deephash conventions)
    # ------------------------------------------------------------------

    def _log_verbose(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _resolve_effective_reranker_device(self, configured: str | None) -> str | None:
        """Keep an unpinned reranker on the training GPU."""
        if self.device.type != "cuda" or self.device.index is None:
            return configured
        if configured is None or configured.strip().lower() in {"auto", "cuda"}:
            return f"cuda:{self.device.index}"
        return configured

    def _configure_training_memory(self) -> None:
        if not self._has_trainable_encoder():
            return
        encoder = self.model.encoder
        gradient_checkpointing_enable = getattr(encoder, "gradient_checkpointing_enable", None)
        if callable(gradient_checkpointing_enable):
            gradient_checkpointing_enable()
        enable_input_require_grads = getattr(encoder, "enable_input_require_grads", None)
        if callable(enable_input_require_grads):
            enable_input_require_grads()
        encoder_config = getattr(encoder, "config", None)
        if encoder_config is not None and hasattr(encoder_config, "use_cache"):
            encoder_config.use_cache = False

    def _load_code_adaptor_source(self, path: str | Path) -> None:
        """Load and freeze a fixed-width source model under a fresh adaptor."""
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"init_checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self._assert_encoding_compat(ckpt.get("config"), checkpoint_path)
        incompatible = self.model.load_state_dict(ckpt["model_state"], strict=False)
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        expected_missing = {
            name for name, _param in self.model.code_adaptor.named_parameters(prefix="code_adaptor")
        }
        if missing != expected_missing or unexpected:
            raise ValueError(
                "code_adaptor source checkpoint mismatch: "
                f"missing={sorted(missing)} unexpected={sorted(unexpected)}"
            )
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.code_adaptor.parameters():
            param.requires_grad = True
        self.loaded_checkpoint_path = str(checkpoint_path)
        stored_config = ckpt.get("config")
        self.loaded_checkpoint_config = stored_config if isinstance(stored_config, dict) else None
        print(
            f"[init] loaded and froze fixed-width source from {checkpoint_path}; "
            "training code_adaptor only"
        )

    def _set_hash_head_trainable(self, trainable: bool) -> None:
        for param in self.model.binary_head.parameters():
            param.requires_grad = trainable

    def _configure_encoder_tuning(self) -> None:
        cfg = self.cfg.model
        if cfg.encoder_tuning == "lora":
            self.model.encoder = get_peft_model(
                self.model.encoder,
                LoraConfig(
                    r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    bias="none",
                    target_modules=cfg.lora_target_modules,
                ),
            )
            return
        for p in self.model.encoder.parameters():
            p.requires_grad = cfg.encoder_tuning == "full"

    def _has_trainable_encoder(self) -> bool:
        return any(param.requires_grad for param in self.model.encoder.parameters())

    def _uses_cosine_similarity(self) -> bool:
        return self.cfg.model.similarity.strip().lower() != "dot"

    def _eval_batch_size(self) -> int:
        if self.cfg.optim.eval_batch_size is None:
            return self.cfg.optim.batch_size
        return max(1, int(self.cfg.optim.eval_batch_size))

    def _eval_autocast(self) -> AbstractContextManager[None]:
        return eval_autocast(self.device, self.cfg.optim.eval_autocast_dtype)

    def _maybe_compile_for_eval(self) -> None:
        maybe_compile_eval_forward(self.model, enabled=self.cfg.optim.eval_compile)

    def _flush_eval_allocator(self, batch_idx: int) -> None:
        if self.device.type == "cuda" and batch_idx % 32 == 0:
            torch.cuda.empty_cache()

    @staticmethod
    def _round_floats(values: dict[str, float], ndigits: int = 4) -> dict[str, float]:
        return {k: round(float(v), ndigits) for k, v in values.items()}

    def _param_group_grad_norm(self, group: str) -> float | None:
        params = self._grad_norm_params.get(group, [])
        total_sq = 0.0
        seen = False
        for p in params:
            if p.grad is not None:
                total_sq += float(p.grad.detach().pow(2).sum())
                seen = True
        return total_sq**0.5 if seen else None

    @staticmethod
    def _hash_diagnostics(h_codes: Tensor) -> dict[str, float]:
        eps = 1e-6
        p = torch.clamp((h_codes > 0).float().mean(dim=0), min=eps, max=1.0 - eps)
        bit_entropy = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
        return {
            "hash_saturation": float(torch.mean(torch.abs(h_codes)).detach().cpu()),
            "hash_bit_mean_abs": float(torch.mean(torch.abs(h_codes.mean(dim=0))).detach().cpu()),
            "hash_entropy_mean": float(bit_entropy.mean().detach().cpu()),
        }

    def _reference_pooled(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if self.reference_encoder is None:
            raise RuntimeError("Reference encoder is not initialized.")
        out = self.reference_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.model.pooler(cast(Tensor, out.last_hidden_state), attention_mask)

    @torch.no_grad()
    def _reference_float(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Float embedding from the original (frozen) backbone, normalised
        for cosine models. Falls back to the model's own encoder when it is
        frozen (then the model *is* the backbone)."""
        if self.reference_encoder is not None:
            emb = self._reference_pooled(input_ids, attention_mask)
        else:
            emb = self.model.encode(input_ids, attention_mask)
        if self._uses_cosine_similarity():
            return torch.nn.functional.normalize(emb, p=2, dim=-1)
        return emb

    # ------------------------------------------------------------------
    # Cross-encoder teacher
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _cross_encoder_scores(
        self, q_texts: list[str], pos_texts: list[str], neg_texts: list[str], n_per_query: int
    ) -> Tensor:
        """Cross-encoder relevance logits for each query's {positive +
        negatives}, shape ``[B, 1 + n_per_query]`` (column 0 = positive).

        Reuses the data module's mining reranker (a cross-encoder). The CE
        forward is already part of the pipeline's cost model; here we just
        re-score the sampled batch tuples.
        """
        self.data._ensure_reranker()
        reranker = self.data.reranker
        if reranker is None or self.data.reranker_backend != "cross_encoder":
            raise RuntimeError(
                "lambda_ce_distill requires a cross-encoder reranker "
                "(set data.negative_mining=bm25+reranker, reranker_type=cross_encoder)."
            )
        batch_size = len(q_texts)
        pairs: list[tuple[str, str]] = []
        for i in range(batch_size):
            pairs.append((q_texts[i], pos_texts[i]))
            for j in range(n_per_query):
                pairs.append((q_texts[i], neg_texts[i * n_per_query + j]))
        scores = reranker.predict(
            pairs, batch_size=self.data.reranker_batch_size, show_progress_bar=False
        )
        ce = torch.as_tensor(scores, dtype=torch.float32, device=self.device)
        return ce.view(batch_size, 1 + n_per_query)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Path, epoch: int) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.opt.state_dict(),
                "config": self.cfg.model_dump(),
            },
            path,
        )

    # Encoding-critical config fields. If these differ between a loaded
    # checkpoint and the current config, the weights are applied to
    # differently-encoded inputs -> SILENT quality degradation (no error is
    # raised). Prefix/pooling/similarity/encoder mismatches are never intentional
    # when (re)loading a checkpoint, so they hard-fail; max-length fields can
    # change deliberately (e.g. longer docs), so they only warn.
    _ENCODING_FATAL = (
        ("model", "encoder_name"),
        ("model", "pooling"),
        ("model", "similarity"),
        ("data", "query_prefix"),
        ("data", "doc_prefix"),
    )
    _ENCODING_WARN = (("optim", "max_query_length"), ("optim", "max_doc_length"))

    def _assert_encoding_compat(self, stored: object, path: str | Path) -> None:
        """Guard against silent degradation: compare the loaded checkpoint's
        embedded training config against the current config on the fields that
        change how inputs are ENCODED. Hard-fail on prefix/pooling/similarity/
        encoder mismatch; warn on max-length."""
        name = Path(path).name
        if not isinstance(stored, dict):
            print(f"[ckpt] {name}: no embedded config; skipping encoding-compat check")
            return
        cur = self.cfg.model_dump()

        def g(d: dict[str, Any], sec: str, key: str) -> object:
            return (d.get(sec) or {}).get(key)

        for sec, key in self._ENCODING_WARN:
            a, b = g(stored, sec, key), g(cur, sec, key)
            if a != b:
                print(
                    f"[ckpt][WARN] {name}: {sec}.{key} differs "
                    f"(checkpoint={a!r} current={b!r}) — intentional? else silent degradation."
                )
        fatal = [
            (f"{sec}.{key}", g(stored, sec, key), g(cur, sec, key))
            for sec, key in self._ENCODING_FATAL
            if g(stored, sec, key) != g(cur, sec, key)
        ]
        if fatal:
            lines = "\n".join(f"    {p}: checkpoint={a!r}  current={b!r}" for p, a, b in fatal)
            raise ValueError(
                f"Encoding-critical config mismatch loading {name} — this would SILENTLY "
                f"degrade quality (weights applied to differently-encoded inputs):\n{lines}\n"
                "  Fix the config to match the checkpoint, or load the correct checkpoint."
            )
        print(f"[ckpt] {name}: encoding-compat OK")

    def load_checkpoint(self, path: str | Path) -> None:
        # weights_only=False to read the embedded config dict for the
        # encoding-compat guard; our own checkpoints are trusted.
        checkpoint_path = Path(path)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self._assert_encoding_compat(ckpt.get("config"), checkpoint_path)
        self.model.load_state_dict(ckpt["model_state"])
        self._q_soft_cache = None  # stale after a new checkpoint is loaded
        self.loaded_checkpoint_path = str(checkpoint_path)
        epoch = ckpt.get("epoch")
        self.loaded_checkpoint_epoch = int(epoch) if epoch is not None else None
        stored_config = ckpt.get("config")
        self.loaded_checkpoint_config = stored_config if isinstance(stored_config, dict) else None

    def load_for_resume(self, path: str | Path) -> int:
        """Restore model and optimizer and return the number of completed epochs.

        The data RNG is re-seeded per epoch and hard negatives are mined again.
        """
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state"])
        self.opt.load_state_dict(ckpt["optimizer_state"])
        self._q_soft_cache = None  # stale after weights change
        completed_epochs = int(ckpt["epoch"])
        self.data.reseed(self.cfg.seed * 100003 + completed_epochs)
        return completed_epochs

    def _truncate_train_metrics_to(self, start_epoch: int) -> None:
        """Keep only the first ``start_epoch`` jsonl rows so the file's row
        count keeps matching the checkpoint's epoch on resume."""
        if not self.train_metrics_path.exists():
            return
        with self.train_metrics_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) <= start_epoch:
            return
        with self.train_metrics_path.open("w", encoding="utf-8") as f:
            f.writelines(lines[:start_epoch])

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _ranking_width_for_epoch(self, epoch: int) -> int | None:
        widths = self.cfg.stages.progressive_ranking_widths
        if not widths:
            return None
        stage = min(
            epoch * len(widths) // max(1, self.cfg.optim.num_epochs),
            len(widths) - 1,
        )
        return widths[stage]

    def train(self, steps_per_epoch: int | None = None, start_epoch: int = 0) -> None:
        self.model.train()
        apply_train_precision(
            self.cfg.optim.train_precision, self.device, self.model.encoder, self.reference_encoder
        )
        if start_epoch <= 0:
            if self.train_metrics_path.exists():
                self.train_metrics_path.unlink()
        else:
            self._truncate_train_metrics_to(start_epoch)
        resolved_steps = max(1, int(steps_per_epoch or self.cfg.optim.steps_per_epoch))
        print(
            f"steps_per_epoch={resolved_steps} batch_size={self.cfg.optim.batch_size} "
            f"start_epoch={start_epoch} granularities={self.granularities} weights="
            f"{[round(w, 3) for w in self.granularity_weights]}"
        )

        n_per_step = self.cfg.data.negatives_per_step
        losses_cfg = self.cfg.losses

        for epoch in range(start_epoch, self.cfg.optim.num_epochs):
            self._active_ranking_width = self._ranking_width_for_epoch(epoch)
            head_trainable = not self._code_adaptor_only
            self._set_hash_head_trainable(head_trainable)
            self.data.maybe_refresh_hard_neg_cache(epoch)
            epoch_start = time.perf_counter()
            beta = beta_for_epoch(
                epoch=epoch,
                total_epochs=self.cfg.optim.num_epochs,
                beta_start=self.cfg.stages.beta_start,
                beta_end=self.cfg.stages.beta_end,
                beta_mid=self.cfg.stages.beta_mid,
                beta_mid_fraction=self.cfg.stages.beta_mid_fraction,
            )

            epoch_sums: dict[str, float] = {}
            grad_norm_sums = {"encoder": 0.0, "heads": 0.0}
            grad_norm_counts = {"encoder": 0, "heads": 0}

            def add(key: str, value: float, sums: dict[str, float] = epoch_sums) -> None:
                sums[key] = sums.get(key, 0.0) + value

            for step_idx in range(resolved_steps):
                self.opt.zero_grad(set_to_none=True)
                ce_logits: Tensor | None = None
                teacher_candidates: TeacherCandidateBatch | None = None
                q_texts: list[str] = []
                pos_texts: list[str] = []
                neg_texts: list[str] = []
                if losses_cfg.lambda_global_teacher_rank > 0:
                    (
                        batch,
                        q_texts,
                        pos_texts,
                        neg_texts,
                        teacher_candidates,
                    ) = self.data.get_train_batch_with_teacher_candidates(
                        self.cfg.optim.batch_size,
                        candidates_per_query=self.cfg.data.teacher_candidates_per_query,
                        head_docs=self.cfg.data.teacher_candidate_head_docs,
                        include_batch_texts=self._ce_distill,
                    )
                elif self._ce_distill:
                    batch, q_texts, pos_texts, neg_texts = self.data.get_train_batch_with_texts(
                        self.cfg.optim.batch_size
                    )
                else:
                    batch = self.data.get_train_batch(self.cfg.optim.batch_size)
                q_ids = batch.q_input_ids.to(self.device)
                q_mask = batch.q_attention_mask.to(self.device)
                p_ids = batch.d_pos_input_ids.to(self.device)
                p_mask = batch.d_pos_attention_mask.to(self.device)
                n_ids = batch.d_neg_input_ids.to(self.device)
                n_mask = batch.d_neg_attention_mask.to(self.device)
                if self._ce_distill:
                    ce_logits = self._cross_encoder_scores(
                        q_texts, pos_texts, neg_texts, n_per_step
                    )

                q_emb, q_logits, _ = self.model.encode_with_binary_logits(q_ids, q_mask)
                q_h = torch.tanh(beta * q_logits)
                q_source_logits: Tensor | None = None
                if losses_cfg.lambda_source_code_rank_distill > 0:
                    with torch.no_grad():
                        q_source_logits = self.model.base_binary_logits(q_emb.detach())
                q_score = q_logits if losses_cfg.query_score_transform == "raw" else q_h
                p_emb, p_logits, _ = self.model.encode_with_binary_logits(p_ids, p_mask)
                p_h = torch.tanh(beta * p_logits)
                n_emb, n_logits, _ = self.model.encode_with_binary_logits(n_ids, n_mask)
                n_h = torch.tanh(beta * n_logits)
                candidate_h: Tensor | None = None
                candidate_ref: Tensor | None = None
                if teacher_candidates is not None:
                    candidate_ids = teacher_candidates.input_ids.to(self.device)
                    candidate_mask = teacher_candidates.attention_mask.to(self.device)
                    _, candidate_logits, _ = self.model.encode_with_binary_logits(
                        candidate_ids, candidate_mask
                    )
                    candidate_h = torch.tanh(beta * candidate_logits)
                    candidate_ref = self._reference_float(candidate_ids, candidate_mask)

                batch_size_q = q_h.shape[0]
                n_h_per_query = n_h.view(batch_size_q, n_per_step, -1) if n_per_step > 1 else n_h
                d_all_h = torch.cat([p_h, n_h], dim=0)

                total = torch.zeros((), device=self.device)

                # A mined negative scored within ce_false_neg_margin of the positive is
                # likely an unlabelled positive and is left out of the ranking loss.
                neg_mask: Tensor | None = None
                if ce_logits is not None and losses_cfg.ce_false_neg_margin > 0 and n_per_step > 1:
                    ce_pos = ce_logits[:, :1]  # (B, 1)
                    ce_neg = ce_logits[:, 1:]  # (B, N)
                    neg_mask = ce_neg < (ce_pos - losses_cfg.ce_false_neg_margin)
                    add("ce_false_neg_rate", float((~neg_mask).float().mean().cpu()))

                # All widths, or one at a time under progressive_ranking_widths.
                if self._active_ranking_width is not None:
                    step_grans, step_gw = [self._active_ranking_width], [1.0]
                else:
                    step_grans, step_gw = self.granularities, self.granularity_weights
                bin_rank, bin_per_g = matryoshka_binary_ranking(
                    q_score,
                    p_h,
                    n_h_per_query,
                    step_grans,
                    step_gw,
                    bin_temperature=losses_cfg.bin_temperature,
                    neg_mask=neg_mask,
                    asymmetric=losses_cfg.asymmetric_ranking,
                )
                total = total + losses_cfg.lambda_bin * bin_rank
                add("bin_rank_loss", float(bin_rank.detach().cpu()))
                for bits, value in bin_per_g.items():
                    add(f"bin_rank_loss@{bits}", value)

                if losses_cfg.lambda_source_code_rank_distill > 0:
                    with torch.no_grad():
                        p_source_logits = self.model.base_binary_logits(p_emb.detach())
                        n_source_logits = self.model.base_binary_logits(n_emb.detach())
                    if q_source_logits is None:
                        raise RuntimeError("source query logits were not computed")
                    source_code_rank, source_code_per_g = matryoshka_source_code_rank_distillation(
                        q_source_logits,
                        torch.cat([p_source_logits, n_source_logits], dim=0),
                        q_logits,
                        torch.cat([p_logits, n_logits], dim=0),
                        (
                            self.granularities
                            if self.source_code_distill_weights is not None
                            else step_grans
                        ),
                        self.source_code_distill_weights or step_gw,
                        temperature=losses_cfg.source_code_distill_temperature,
                        active_granularities=self.source_code_distill_active_granularities,
                    )
                    total = total + losses_cfg.lambda_source_code_rank_distill * source_code_rank
                    add("source_code_rank_distill_loss", float(source_code_rank.detach().cpu()))
                    for bits, value in source_code_per_g.items():
                        add(f"source_code_rank_distill_loss@{bits}", value)

                teacher_refs: tuple[Tensor, Tensor, Tensor] | None = None
                if self._distill_active:
                    teacher_refs = (
                        self._reference_float(q_ids, q_mask),
                        self._reference_float(p_ids, p_mask),
                        self._reference_float(n_ids, n_mask),
                    )

                if losses_cfg.lambda_hash_rank_distill > 0:
                    if teacher_refs is None:
                        raise RuntimeError("teacher references were not computed")
                    q_ref, p_ref, n_ref = teacher_refs
                    rank_distill, distill_per_g = matryoshka_hash_rank_distillation(
                        q_ref,
                        torch.cat([p_ref, n_ref], dim=0),
                        q_score,
                        d_all_h,
                        step_grans,
                        step_gw,
                        temperature=losses_cfg.distill_temperature,
                        asymmetric=losses_cfg.asymmetric_ranking,
                    )
                    total = total + losses_cfg.lambda_hash_rank_distill * rank_distill
                    add("hash_rank_distill_loss", float(rank_distill.detach().cpu()))
                    for bits, value in distill_per_g.items():
                        add(f"hash_rank_distill_loss@{bits}", value)

                if losses_cfg.lambda_global_teacher_rank > 0:
                    if teacher_refs is None or candidate_h is None or candidate_ref is None:
                        raise RuntimeError("global teacher candidates were not computed")
                    q_ref, p_ref, _ = teacher_refs
                    add("global_teacher_candidate_docs", float(candidate_h.shape[0]))
                    global_rank, global_per_g = matryoshka_hash_rank_distillation(
                        q_ref,
                        torch.cat([p_ref, candidate_ref], dim=0),
                        q_score,
                        torch.cat([p_h, candidate_h], dim=0),
                        step_grans,
                        step_gw,
                        temperature=losses_cfg.global_teacher_rank_temperature,
                        asymmetric=losses_cfg.asymmetric_ranking,
                    )
                    total = total + losses_cfg.lambda_global_teacher_rank * global_rank
                    add("global_teacher_rank_loss", float(global_rank.detach().cpu()))
                    for bits, value in global_per_g.items():
                        add(f"global_teacher_rank_loss@{bits}", value)

                if ce_logits is not None:
                    # cand_h: [B, 1+N, L] — positive then negatives per query.
                    cand_h = torch.cat([p_h.unsqueeze(1), n_h_per_query], dim=1)
                    ce_distill, ce_per_g = matryoshka_ce_distillation(
                        q_score,
                        cand_h,
                        ce_logits,
                        step_grans,
                        step_gw,
                        temperature=losses_cfg.ce_distill_temperature,
                    )
                    total = total + losses_cfg.lambda_ce_distill * ce_distill
                    add("ce_distill_loss", float(ce_distill.detach().cpu()))
                    for bits, value in ce_per_g.items():
                        add(f"ce_distill_loss@{bits}", value)

                if losses_cfg.lambda_bal > 0:
                    bal = (balance_loss(q_h) + balance_loss(p_h) + balance_loss(n_h)) / 3.0
                    total = total + losses_cfg.lambda_bal * bal
                    add("balance_loss", float(bal.detach().cpu()))
                if losses_cfg.lambda_gor > 0:
                    gor, gor_per_g = matryoshka_gor(q_h, p_h, self.granularities, self.gor_weights)
                    total = total + losses_cfg.lambda_gor * gor
                    add("gor_loss", float(gor.detach().cpu()))
                    for bits, value in gor_per_g.items():
                        add(f"gor_loss@{bits}", value)

                if total.requires_grad:
                    torch.autograd.backward(total)
                    for group in ("encoder", "heads"):
                        norm = self._param_group_grad_norm(group)
                        if norm is not None:
                            grad_norm_sums[group] += norm
                            grad_norm_counts[group] += 1
                    self.opt.step()
                add("total_loss", float(total.detach().cpu()))

                with torch.inference_mode():
                    q_h_det = q_h.detach()
                    p_h_det = p_h.detach()
                    n_h_det = n_h.detach()
                    for bits in (self.granularities[0], self.granularities[-1]):
                        pos = (
                            torch.sum(q_h_det[:, :bits] * p_h_det[:, :bits], dim=-1) / bits
                        ).mean()
                        if n_per_step > 1:
                            n_pq = n_h_det.view(batch_size_q, n_per_step, -1)[..., :bits]
                            neg = (
                                torch.einsum("bl,bnl->bn", q_h_det[:, :bits], n_pq) / bits
                            ).mean()
                        else:
                            neg = (
                                torch.sum(q_h_det[:, :bits] * n_h_det[:, :bits], dim=-1) / bits
                            ).mean()
                        add(f"binary_margin@{bits}", float((pos - neg).cpu()))
                    for key, value in self._hash_diagnostics(
                        torch.cat([q_h_det, p_h_det, n_h_det], dim=0)
                    ).items():
                        add(key, value)

            epoch_seconds = time.perf_counter() - epoch_start
            epoch_metrics_raw = {k: v / resolved_steps for k, v in epoch_sums.items()}
            epoch_metrics: dict[str, object] = dict(self._round_floats(epoch_metrics_raw))
            epoch_metrics["epoch"] = epoch + 1
            epoch_metrics["beta"] = round(float(beta), 4)
            epoch_metrics["query_score_transform"] = losses_cfg.query_score_transform
            if self._active_ranking_width is not None:
                epoch_metrics["active_ranking_width"] = self._active_ranking_width
            epoch_metrics["hash_head_trainable"] = head_trainable
            epoch_metrics["epoch_seconds"] = round(epoch_seconds, 2)
            for group, total_norm in grad_norm_sums.items():
                if grad_norm_counts[group] > 0:
                    epoch_metrics[f"{group}_grad_norm"] = round(
                        total_norm / grad_norm_counts[group], 5
                    )
            epoch_metrics["timestamp"] = datetime.now().astimezone().isoformat(timespec="seconds")

            with self.train_metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(epoch_metrics) + "\n")

            margin_lo = epoch_metrics_raw.get(f"binary_margin@{self.granularities[0]}", 0.0)
            margin_hi = epoch_metrics_raw.get(f"binary_margin@{self.granularities[-1]}", 0.0)
            print(
                " ".join(
                    [
                        f"epoch={epoch + 1}",
                        f"secs={epoch_seconds:.1f}",
                        f"beta={beta:.2f}",
                        f"total={epoch_metrics_raw.get('total_loss', 0.0):.4f}",
                        f"bin={epoch_metrics_raw.get('bin_rank_loss', 0.0):.4f}",
                        f"rankd={epoch_metrics_raw.get('hash_rank_distill_loss', 0.0):.4f}",
                        f"b_margin@{self.granularities[0]}={margin_lo:.4f}",
                        f"b_margin@{self.granularities[-1]}={margin_hi:.4f}",
                        f"sat={epoch_metrics_raw.get('hash_saturation', 0.0):.4f}",
                        f"entropy={epoch_metrics_raw.get('hash_entropy_mean', 0.0):.4f}",
                    ]
                )
            )

            self.save_checkpoint(self.ckpt_last_path, epoch + 1)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode_eval_side(self) -> tuple[list[str], Tensor, Tensor, list[str], Tensor, Tensor]:
        """Encode eval queries and docs once. Returns ``(qids, q_float,
        q_hash, dids, d_float, d_hash)`` where the hash side is full-length
        hard codes in {-1,+1} (every granularity is a prefix slice of it)
        and the float side comes from ``eval.rerank_float_source``.

        When the float source is the frozen backbone and the MHR encoder is
        tuned, each tokenized batch is forwarded twice (MHR codes + backbone
        floats) — the doubled encode cost the MHR design accepts by
        decoupling the two representations. Backbone floats are checkpoint-
        independent, so with ``eval.reference_float_cache`` (default on)
        they are computed once per (dataset, split, side, encoding settings)
        and reused — cache hits skip the second forward entirely.
        """
        self.model.eval()
        self._maybe_compile_for_eval()
        eval_batch_size = self._eval_batch_size()
        use_reference_floats = (
            self.cfg.eval.rerank_float_source == "backbone" or not self._has_trainable_encoder()
        )
        uses_cosine = self._uses_cosine_similarity()

        num_q_batches = math.ceil(len(self.data.eval_queries) / eval_batch_size)
        num_d_batches = math.ceil(len(self.data.doc_ids) / eval_batch_size)
        print(
            f"Encoding eval queries/docs on {self.device} "
            f"(q_batches={num_q_batches}, d_batches={num_d_batches}, "
            f"float_source={'backbone' if use_reference_floats else 'trained'}, "
            f"autocast={self.cfg.optim.eval_autocast_dtype}, "
            f"compile={self.cfg.optim.eval_compile})"
        )

        qids, q_float, q_hash = self._encode_one_side(
            side="query",
            batches=self.data.iter_eval_query_batches(eval_batch_size),
            num_batches=num_q_batches,
            expected_ids=list(self.data.eval_queries.keys()),
            use_reference_floats=use_reference_floats,
            uses_cosine=uses_cosine,
            verbose_every=100,
        )
        dids, d_float, d_hash = self._encode_one_side(
            side="doc",
            batches=self.data.iter_eval_doc_batches(
                eval_batch_size, length_bucketing=self.cfg.optim.eval_doc_length_bucketing
            ),
            num_batches=num_d_batches,
            expected_ids=list(self.data.doc_ids),
            use_reference_floats=use_reference_floats,
            uses_cosine=uses_cosine,
            verbose_every=2000,
        )

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return qids, q_float, q_hash, dids, d_float, d_hash

    def _encode_query_soft(self) -> tuple[list[str], Tensor]:
        """Encode eval queries to their *continuous* binary-head projection
        ``z_b`` (the pre-sign code), for asymmetric scoring. Queries are few,
        so this extra forward is cheap and isolated from the main encode path.
        Returns ``(qids, q_soft)`` with ``q_soft`` on CPU ([Q, code_bits]).

        When ``_encode_eval_side`` has already run this session, the soft codes
        are reused from an internal cache — avoids a redundant second forward
        pass over all queries."""
        if self._q_soft_cache is not None:
            return self._q_soft_cache
        self.model.eval()
        eval_batch_size = self._eval_batch_size()
        ids: list[str] = []
        soft_chunks: list[Tensor] = []
        with torch.no_grad():
            for chunk_ids, input_ids, attention_mask in self.data.iter_eval_query_batches(
                eval_batch_size
            ):
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                with self._eval_autocast():
                    _emb, z_b, _z_f = self.model.encode_with_binary_logits(
                        input_ids, attention_mask
                    )
                ids.extend(chunk_ids)
                soft_chunks.append(z_b.float().detach().cpu())
        return ids, torch.cat(soft_chunks, dim=0)

    def _encode_one_side(
        self,
        *,
        side: str,
        batches: Iterator[tuple[list[str], Tensor, Tensor]],
        num_batches: int,
        expected_ids: list[str],
        use_reference_floats: bool,
        uses_cosine: bool,
        verbose_every: int,
    ) -> tuple[list[str], Tensor, Tensor]:
        """Encode one eval side (hash codes always; floats from the cache,
        the reference encoder, or the trained encoder)."""
        cached: tuple[list[str], Tensor] | None = None
        cache_path: Path | None = None
        cache_key: dict[str, str | int] | None = None
        loaded: tuple[list[str], Tensor] | None = None
        if use_reference_floats and self.cfg.eval.reference_float_cache:
            cache_key = reference_cache_key(
                encoder_name=self.cfg.model.encoder_name,
                dataset=self.cfg.data.dataset,
                split=self.cfg.data.eval_split,
                side=side,
                prefix=(
                    self.cfg.data.query_prefix if side == "query" else self.cfg.data.doc_prefix
                ),
                max_length=(
                    self.cfg.optim.max_query_length
                    if side == "query"
                    else self.cfg.optim.max_doc_length
                ),
                pooling=self.cfg.model.pooling,
                similarity=self.cfg.model.similarity,
                autocast_dtype=self.cfg.optim.eval_autocast_dtype,
            )
            cache_path = reference_cache_path(self.cfg.eval.reference_float_cache_dir, cache_key)
            loaded = load_reference_floats(cache_path, cache_key)
            shared_dataset = shared_document_cache_dataset(self.cfg.data.dataset)
            if side == "doc" and shared_dataset is not None and self.loaded_checkpoint_path:
                if loaded is None:
                    sibling = sibling_document_dataset(self.cfg.data.dataset)
                    assert sibling is not None
                    sibling_key = {**cache_key, "dataset": sibling}
                    loaded = load_reference_floats(
                        reference_cache_path(self.cfg.eval.reference_float_cache_dir, sibling_key),
                        sibling_key,
                    )
                return self._encode_shared_fever_documents(
                    batches=batches,
                    num_batches=num_batches,
                    reference_rows=loaded,
                    reference_cache_key_value=cache_key,
                    reference_cache_path_value=cache_path,
                    verbose_every=verbose_every,
                )
            if loaded is not None and set(loaded[0]) == set(expected_ids):
                cached = loaded
                print(
                    f"[reference_cache] {side} floats: hit ({cache_path.name}); "
                    "skipping backbone forward"
                )
            elif loaded is not None:
                print(f"[reference_cache] {side} floats: id-set mismatch; recomputing")

        compute_floats = cached is None
        ids: list[str] = []
        float_chunks: list[Tensor] = []
        hash_chunks: list[Tensor] = []
        soft_chunks: list[Tensor] | None = [] if side == "query" else None
        for batch_idx, (chunk_ids, input_ids, attention_mask) in enumerate(batches, start=1):
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            with self._eval_autocast():
                emb, z_b, z_f = self.model.encode_with_binary_logits(input_ids, attention_mask)
                floats: Tensor | None = None
                if compute_floats:
                    if use_reference_floats:
                        floats = self._reference_float(input_ids, attention_mask)
                    else:
                        floats = z_f if uses_cosine else emb
            hard = self.model.hard_hash_from_logits(z_b.float())
            ids.extend(chunk_ids)
            if floats is not None:
                float_chunks.append(floats.float().detach().cpu())
            hash_chunks.append(hard.detach().cpu())
            if soft_chunks is not None:
                soft_chunks.append(z_b.float().detach().cpu())
            del input_ids, attention_mask, emb, z_b, z_f, hard
            if floats is not None:
                del floats
            self._flush_eval_allocator(batch_idx)
            if self.verbose and (batch_idx % verbose_every == 0 or batch_idx == num_batches):
                print(f"  {side} batches: {batch_idx}/{num_batches}")

        if soft_chunks is not None:
            self._q_soft_cache = (list(ids), torch.cat(soft_chunks, dim=0))

        hashes = torch.cat(hash_chunks, dim=0)
        if cached is not None:
            aligned = rows_for_ids(cached[0], cached[1], ids)
            if aligned is None:
                # Set equality was checked at load; reaching here means the
                # entry changed mid-eval. Delete and fail loudly.
                raise RuntimeError(
                    f"Reference cache alignment failed for side={side}; "
                    f"delete {cache_path} and rerun."
                )
            floats_all = aligned
        else:
            floats_all = torch.cat(float_chunks, dim=0)
            if cache_path is not None and cache_key is not None:
                save_reference_floats(cache_path, cache_key, ids, floats_all)
                print(f"[reference_cache] {side} floats: saved {cache_path}")
        return ids, floats_all, hashes

    def _encode_shared_fever_documents(
        self,
        *,
        batches: Iterator[tuple[list[str], Tensor, Tensor]],
        num_batches: int,
        reference_rows: tuple[list[str], Tensor] | None,
        reference_cache_key_value: dict[str, str | int],
        reference_cache_path_value: Path,
        verbose_every: int,
    ) -> tuple[list[str], Tensor, Tensor]:
        checkpoint = Path(self.loaded_checkpoint_path or "")
        checkpoint_stat = checkpoint.stat()
        hard_key = {
            **reference_cache_key_value,
            "dataset": shared_document_cache_dataset(self.cfg.data.dataset) or "",
            "side": "doc-hard",
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_size": checkpoint_stat.st_size,
            "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
            "code_bits": self.cfg.model.code_bits,
        }
        hard_path = reference_cache_path(self.cfg.eval.reference_float_cache_dir, hard_key)
        hard_rows = load_embedding_rows(hard_path, hard_key)
        reference_index = (
            {doc_id: row for row, doc_id in enumerate(reference_rows[0])}
            if reference_rows is not None
            else {}
        )
        hard_index = (
            {doc_id: row for row, doc_id in enumerate(hard_rows[0])}
            if hard_rows is not None
            else {}
        )

        ids: list[str] = []
        float_chunks: list[Tensor] = []
        hash_chunks: list[Tensor] = []
        missing_reference = 0
        missing_hard = 0
        for batch_idx, (chunk_ids, input_ids, attention_mask) in enumerate(batches, start=1):
            reference_missing = [
                i for i, doc_id in enumerate(chunk_ids) if doc_id not in reference_index
            ]
            hard_missing = [i for i, doc_id in enumerate(chunk_ids) if doc_id not in hard_index]

            float_chunk = torch.empty((len(chunk_ids), self.model.encoder.config.hidden_size))
            reference_cached = [
                i for i, doc_id in enumerate(chunk_ids) if doc_id in reference_index
            ]
            if reference_cached:
                assert reference_rows is not None
                cache_rows = torch.tensor(
                    [reference_index[chunk_ids[i]] for i in reference_cached], dtype=torch.int64
                )
                float_chunk[reference_cached] = reference_rows[1].index_select(0, cache_rows)
            if reference_missing:
                positions = torch.tensor(reference_missing, dtype=torch.int64)
                ref_input_ids = input_ids.index_select(0, positions).to(self.device)
                ref_attention_mask = attention_mask.index_select(0, positions).to(self.device)
                with self._eval_autocast():
                    fresh_floats = self._reference_float(ref_input_ids, ref_attention_mask)
                float_chunk[positions] = fresh_floats.float().detach().cpu()
                missing_reference += len(reference_missing)

            hash_chunk = torch.empty((len(chunk_ids), self.cfg.model.code_bits))
            hard_cached = [i for i, doc_id in enumerate(chunk_ids) if doc_id in hard_index]
            if hard_cached:
                assert hard_rows is not None
                cache_rows = torch.tensor(
                    [hard_index[chunk_ids[i]] for i in hard_cached], dtype=torch.int64
                )
                hash_chunk[hard_cached] = hard_rows[1].index_select(0, cache_rows).float()
            if hard_missing:
                positions = torch.tensor(hard_missing, dtype=torch.int64)
                hash_input_ids = input_ids.index_select(0, positions).to(self.device)
                hash_attention_mask = attention_mask.index_select(0, positions).to(self.device)
                with self._eval_autocast():
                    _emb, z_b, _z_f = self.model.encode_with_binary_logits(
                        hash_input_ids, hash_attention_mask
                    )
                fresh_hashes = self.model.hard_hash_from_logits(z_b.float())
                hash_chunk[positions] = fresh_hashes.detach().cpu()
                missing_hard += len(hard_missing)

            ids.extend(chunk_ids)
            float_chunks.append(float_chunk)
            hash_chunks.append(hash_chunk)
            self._flush_eval_allocator(batch_idx)
            if self.verbose and (batch_idx % verbose_every == 0 or batch_idx == num_batches):
                print(f"  doc batches: {batch_idx}/{num_batches}")

        floats = torch.cat(float_chunks, dim=0)
        hashes = torch.cat(hash_chunks, dim=0)
        if missing_reference:
            save_reference_floats(
                reference_cache_path_value,
                reference_cache_key_value,
                ids,
                floats,
            )
        if missing_hard:
            if hard_rows is None:
                merged_ids = ids
                merged_hashes = hashes.to(torch.int8)
            else:
                new_rows = [i for i, doc_id in enumerate(ids) if doc_id not in hard_index]
                merged_ids = [*hard_rows[0], *(ids[i] for i in new_rows)]
                merged_hashes = torch.cat(
                    [hard_rows[1].to(torch.int8), hashes[new_rows].to(torch.int8)], dim=0
                )
            save_embedding_rows(hard_path, hard_key, merged_ids, merged_hashes)
        print(
            f"[eval_embedding_cache] docs: reused "
            f"reference={len(ids) - missing_reference}/{len(ids)} "
            f"hash={len(ids) - missing_hard}/{len(ids)} rows"
        )
        return ids, floats, hashes

    @staticmethod
    def _chunked_topk(
        q: Tensor,
        d: Tensor,
        k: int,
        chunk_size: int = 512,
        *,
        target_chunk_bytes: int = 256 * (1 << 20),
    ) -> tuple[Tensor, Tensor]:
        """Top-k similarities with query AND document chunking.

        Chunks over both axes so the intermediate score matrix stays under
        ``target_chunk_bytes`` (default 256 MiB).  On a 5M-doc corpus this
        keeps a per-chunk score block to ~32 MB instead of the old single-
        axis ``[chunk_size, num_docs]`` matrix that reached 10+ GiB.

        Per-chunk selection uses a fast top-k plus deterministic resolution
        only when equal scores cross the kth boundary. The blockwise merge
        uses stable :func:`torch.argsort`, so ties (common with binary /
        Hamming scores) are broken toward lower document indices without a
        full sort of each score block. Primary scores are never modified.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        k_eff = min(k, d.shape[0])
        if k_eff == 0:
            raise ValueError("documents must be non-empty")

        query_chunk_size = max(1, min(chunk_size, q.shape[0]))
        # Score matrix [query_chunk, doc_chunk] -- each entry is one scalar.
        score_element_bytes = q.element_size()
        doc_chunk_size = int(
            max(
                1000,
                min(
                    d.shape[0],
                    target_chunk_bytes // max(query_chunk_size * score_element_bytes, 1),
                ),
            )
        )

        all_vals: list[Tensor] = []
        all_idx: list[Tensor] = []
        for q_start in range(0, q.shape[0], query_chunk_size):
            q_chunk = q[q_start : q_start + query_chunk_size]
            best_vals = torch.empty((q_chunk.shape[0], 0), dtype=q.dtype, device=q.device)
            best_idx = torch.empty((q_chunk.shape[0], 0), dtype=torch.long, device=q.device)
            for d_start in range(0, d.shape[0], doc_chunk_size):
                d_chunk = d[d_start : d_start + doc_chunk_size]
                scores = q_chunk @ d_chunk.T
                local_k = min(k_eff, d_chunk.shape[0])
                local_vals, local_idx = deterministic_topk(scores, local_k)
                local_idx = local_idx + d_start
                merged_vals = torch.cat([best_vals, local_vals], dim=1)
                merged_idx = torch.cat([best_idx, local_idx], dim=1)
                keep = min(k_eff, merged_vals.shape[1])
                # Stable argsort: ties across chunks broken toward earlier
                # concatenation entries (lower global document indices).
                positions = torch.argsort(
                    merged_vals, dim=1, descending=True, stable=True
                )[:, :keep]
                best_vals = merged_vals.gather(1, positions)
                best_idx = merged_idx.gather(1, positions)
            all_vals.append(best_vals)
            all_idx.append(best_idx)
        return torch.cat(all_vals, dim=0), torch.cat(all_idx, dim=0)

    @staticmethod
    def _results_from_prefetched_topk(
        top_vals: Tensor, top_idx: Tensor, qids: list[str], dids: list[str], top_k: int
    ) -> dict[str, dict[str, float]]:
        k = min(top_k, top_idx.shape[1])
        results: dict[str, dict[str, float]] = {}
        for i, qid in enumerate(qids):
            idx_row = top_idx[i, :k]
            val_row = top_vals[i, :k]
            results[qid] = {
                dids[int(j.item())]: float(v.item()) for v, j in zip(val_row, idx_row, strict=False)
            }
        return results

    def _asymmetric_binary_metrics(
        self,
        q_soft: Tensor,
        d_hash: Tensor,
        bits: int,
        max_binary_k: int,
        qids: list[str],
        dids: list[str],
        eval_top_k: int,
        k_values: list[int],
        float_reference_top10: Tensor,
    ) -> dict[str, object]:
        """Asymmetric binary retrieval at one granularity: the continuous query
        projection ``z_b[:bits]`` scored against the binary doc prefix
        ``sign(d)[:bits]``. The doc database stays 1-bit; only the query keeps
        full precision, recovering the query-side quantization loss."""
        top_vals, top_idx = self._chunked_topk(q_soft[:, :bits], d_hash[:, :bits], max_binary_k)
        results = self._results_from_prefetched_topk(top_vals, top_idx, qids, dids, eval_top_k)
        ndcg, _, recall, _ = EvaluateRetrieval.evaluate(self.data.eval_qrels, results, k_values)
        return {
            "binary_asym_ndcg@10": float(ndcg["NDCG@10"]),
            "binary_asym_recall@10": float(recall["Recall@10"]),
            "binary_asym_recall@100": float(recall["Recall@100"]),
            "binary_asym_exact_float_top10_containment": (
                summarize_ranking_containment(top_idx, float_reference_top10)
            ),
        }

    @staticmethod
    def _float_scores_on_binary_candidates(
        q_float: Tensor,
        d_float: Tensor,
        binary_top_idx: Tensor,
        *,
        target_chunk_bytes: int = 2 * (1 << 30),
    ) -> Tensor:
        """``out[q, j] = q_float[q] · d_float[binary_top_idx[q, j]]``,
        chunked over queries so the gather stays under ``target_chunk_bytes``."""
        num_q, k = binary_top_idx.shape
        out = torch.empty(num_q, k, dtype=q_float.dtype, device=q_float.device)
        bytes_per_query = k * d_float.shape[1] * d_float.element_size()
        chunk_size = int(min(max(1, target_chunk_bytes // max(bytes_per_query, 1)), num_q))
        for start in range(0, num_q, chunk_size):
            end = min(start + chunk_size, num_q)
            cand = d_float[binary_top_idx[start:end]]  # [chunk, K, D]
            q = q_float[start:end].unsqueeze(1)  # [chunk, 1, D]
            out[start:end] = (cand * q).sum(-1)
        return out

    @staticmethod
    def _hybrid_results_from_prefetched_float(
        prefetched_float_scores: Tensor,
        binary_top_idx: Tensor,
        qids: list[str],
        dids: list[str],
        k: int,
        top_k_out: int,
    ) -> dict[str, dict[str, float]]:
        out_k = max(1, min(top_k_out, k))
        scores_k = prefetched_float_scores[:, :k]
        bin_idx_k = binary_top_idx[:, :k]
        vals, local_idx = torch.topk(scores_k, k=min(out_k, scores_k.shape[1]), dim=1)
        chosen_doc_idx = torch.gather(bin_idx_k, 1, local_idx)
        chosen_cpu = chosen_doc_idx.cpu().tolist()
        vals_cpu = vals.cpu().tolist()
        results: dict[str, dict[str, float]] = {}
        for i, qid in enumerate(qids):
            results[qid] = {
                dids[int(chosen_cpu[i][j])]: float(vals_cpu[i][j])
                for j in range(len(chosen_cpu[i]))
            }
        return results

    @torch.no_grad()
    def evaluate(self) -> dict[str, object]:
        out = Path(self.cfg.output_dir)
        eval_metrics_path = out / eval_metrics_filename_for_dataset(self.cfg.data.dataset)

        qids, q_float, q_hash, dids, d_float, d_hash = self._encode_eval_side()
        q_float = q_float.to(self.device)
        q_hash = q_hash.to(self.device)
        d_float = d_float.to(self.device)
        d_hash = d_hash.to(self.device)
        num_docs = d_hash.shape[0]
        k_values = [1, 3, 5, 10, 100]
        eval_top_k = self.cfg.data.eval_top_k

        # Float baseline (the stage-2 reranker on its own).
        float_top_vals, float_top_idx = self._chunked_topk(
            q_float, d_float, min(eval_top_k, num_docs)
        )
        float_results = self._results_from_prefetched_topk(
            float_top_vals, float_top_idx, qids, dids, eval_top_k
        )
        float_ndcg, _, float_recall, _ = EvaluateRetrieval.evaluate(
            self.data.eval_qrels, float_results, k_values
        )
        del float_results
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        candidate_ks, primary_candidate_k = resolve_candidate_ks(self.cfg.data, num_docs=num_docs)
        max_binary_k = min(max([eval_top_k, primary_candidate_k, *candidate_ks]), num_docs)
        max_binary_k = min(max(max_binary_k, max(DEFAULT_CONTAINMENT_K)), num_docs)
        primary_k_effective = min(primary_candidate_k, max_binary_k)

        # Asymmetric scoring: continuous query projection vs the binary doc DB.
        q_soft: Tensor | None = None
        if self.cfg.eval.asymmetric_scoring:
            soft_qids, q_soft_raw = self._encode_query_soft()
            soft_row = {qid: i for i, qid in enumerate(soft_qids)}
            order = [soft_row[qid] for qid in qids]  # align to the q_hash order
            q_soft = q_soft_raw[order].to(self.device)

        metrics: dict[str, object] = {
            "dataset": self.cfg.data.dataset,
            "model": "mhr",
            "code_bits": self.cfg.model.code_bits,
            "granularities": list(self.granularities),
            "rerank_float_source": self.cfg.eval.rerank_float_source,
            "checkpoint": self.loaded_checkpoint_path,
            "checkpoint_epoch": self.loaded_checkpoint_epoch,
            "float_ndcg@10": float(float_ndcg["NDCG@10"]),
            "float_recall@10": float(float_recall["Recall@10"]),
            "float_recall@100": float(float_recall["Recall@100"]),
            "primary_candidate_k": int(primary_candidate_k),
            "candidate_ks": [int(k) for k in candidate_ks],
            "corpus_num_docs": int(num_docs),
        }

        # AdANNS-D pattern: every granularity is served by one full-length
        # code database via prefix slicing — no re-indexing per granularity.
        per_granularity: dict[str, dict[str, object]] = {}
        for bits in self.granularities:
            binary_top_vals, binary_top_idx = self._chunked_topk(
                q_hash[:, :bits], d_hash[:, :bits], max_binary_k
            )
            binary_top_vals = binary_top_vals / bits
            binary_results = self._results_from_prefetched_topk(
                binary_top_vals, binary_top_idx, qids, dids, eval_top_k
            )
            binary_ndcg, _, binary_recall, _ = EvaluateRetrieval.evaluate(
                self.data.eval_qrels, binary_results, k_values
            )
            prefetched_float = self._float_scores_on_binary_candidates(
                q_float, d_float, binary_top_idx
            )
            hybrid_results = self._hybrid_results_from_prefetched_float(
                prefetched_float,
                binary_top_idx,
                qids,
                dids,
                k=primary_k_effective,
                top_k_out=eval_top_k,
            )
            hybrid_ndcg, _, hybrid_recall, _ = EvaluateRetrieval.evaluate(
                self.data.eval_qrels, hybrid_results, k_values
            )
            entry: dict[str, object] = {
                "binary_ndcg@10": float(binary_ndcg["NDCG@10"]),
                "binary_recall@10": float(binary_recall["Recall@10"]),
                "binary_recall@100": float(binary_recall["Recall@100"]),
                f"hybrid_ndcg@10@K={primary_candidate_k}": float(hybrid_ndcg["NDCG@10"]),
                f"hybrid_recall@10@K={primary_candidate_k}": float(hybrid_recall["Recall@10"]),
                f"hybrid_recall@100@K={primary_candidate_k}": float(hybrid_recall["Recall@100"]),
                "hybrid_vs_float_ndcg@10_gap": float(
                    float(hybrid_ndcg["NDCG@10"]) - float(float_ndcg["NDCG@10"])
                ),
                "binary_exact_float_top10_containment": summarize_ranking_containment(
                    binary_top_idx, float_top_idx[:, : min(10, float_top_idx.shape[1])]
                ),
            }
            sweep: list[dict[str, float]] = []
            for k in candidate_ks:
                k_eff = min(k, max_binary_k)
                sweep_results = self._hybrid_results_from_prefetched_float(
                    prefetched_float,
                    binary_top_idx,
                    qids,
                    dids,
                    k=k_eff,
                    top_k_out=eval_top_k,
                )
                s_ndcg, _, s_recall, _ = EvaluateRetrieval.evaluate(
                    self.data.eval_qrels, sweep_results, [10]
                )
                sweep.append(
                    {
                        "candidate_k": float(k),
                        "hybrid_ndcg@10": float(s_ndcg["NDCG@10"]),
                        "hybrid_recall@10": float(s_recall["Recall@10"]),
                    }
                )
            entry["candidate_k_sweep"] = sweep

            # The symmetric top-k indices/values and their prefetched float
            # scores are no longer needed after the sweep. On multi-million
            # corpora each can occupy several GiB at max_binary_k=200k; keeping
            # them live while allocating the asymmetric score matrix caused an
            # avoidable OOM even on an 80-GiB GPU.
            del binary_top_vals, binary_top_idx, prefetched_float
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if q_soft is not None:
                entry.update(
                    self._asymmetric_binary_metrics(
                        q_soft,
                        d_hash,
                        bits,
                        max_binary_k,
                        qids,
                        dids,
                        eval_top_k,
                        k_values,
                        float_top_idx[:, : min(10, float_top_idx.shape[1])],
                    )
                )
            per_granularity[str(bits)] = entry
        metrics["per_granularity"] = per_granularity

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if self.cfg.eval.cascade:
            metrics["cascade"] = self._evaluate_cascade(
                qids=qids,
                dids=dids,
                q_hash=q_hash,
                d_hash=d_hash,
                q_float=q_float,
                d_float=d_float,
                primary_candidate_k=primary_k_effective,
                eval_top_k=eval_top_k,
                k_values=k_values,
            )

        with eval_metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[eval] dataset={self.cfg.data.dataset} -> {eval_metrics_path}")
        print(self._format_granularity_table(metrics))
        if self.verbose:
            print(metrics)
        return metrics

    def _evaluate_cascade(
        self,
        *,
        qids: list[str],
        dids: list[str],
        q_hash: Tensor,
        d_hash: Tensor,
        q_float: Tensor,
        d_float: Tensor,
        primary_candidate_k: int,
        eval_top_k: int,
        k_values: list[int],
    ) -> dict[str, object]:
        """AdANNS-style staged search from one code database: coarse-prefix
        Hamming candidates -> full-length Hamming rerank -> float rerank.

        The pipeline is run in query chunks end-to-end so the full ``[Q,
        pool_k]`` coarse-index tensor is never materialised.  On HotpotQA
        with ``cascade_expand_factor=4`` that tensor alone was 47 GiB
        (int64); now each chunk holds only ``[q_chunk, pool_k]`` (~200 MiB
        for q_chunk=32)."""
        num_docs = d_hash.shape[0]
        coarse_bits = self.cfg.eval.cascade_coarse_bits or self.granularities[0]
        pool_k = min(max(self.cfg.eval.cascade_expand_factor, 1) * primary_candidate_k, num_docs)
        keep_k = min(primary_candidate_k, pool_k)

        # Size a query chunk so the intermediate coarse_idx stays under
        # ~512 MiB (pool_k * 8 bytes per int64 index).
        idx_bytes_per_query = pool_k * 8
        q_chunk = max(1, min(64, (512 * (1 << 20)) // max(idx_bytes_per_query, 1)))

        cascade_results: dict[str, dict[str, float]] = {}
        for start in range(0, len(qids), q_chunk):
            end = min(start + q_chunk, len(qids))
            qc_hash = q_hash[start:end]
            qc_float = q_float[start:end]
            qc_ids = qids[start:end]

            # Stage 1: coarse-prefix Hamming candidates.
            _, coarse_idx_c = self._chunked_topk(
                qc_hash[:, :coarse_bits], d_hash[:, :coarse_bits], pool_k
            )
            # Stage 2: full-length Hamming rerank within the coarse pool.
            full_scores_c = self._float_scores_on_binary_candidates(
                q_hash[start:end], d_hash, coarse_idx_c
            )
            _, local_idx_c = torch.topk(full_scores_c, k=keep_k, dim=1)
            refined_idx_c = torch.gather(coarse_idx_c, 1, local_idx_c)
            del coarse_idx_c, full_scores_c, local_idx_c

            # Stage 3: float rerank.
            float_scores_c = self._float_scores_on_binary_candidates(
                qc_float, d_float, refined_idx_c
            )
            chunk_results = self._hybrid_results_from_prefetched_float(
                float_scores_c, refined_idx_c, qc_ids, dids, k=keep_k, top_k_out=eval_top_k
            )
            cascade_results.update(chunk_results)
            del float_scores_c, refined_idx_c

        c_ndcg, _, c_recall, _ = EvaluateRetrieval.evaluate(
            self.data.eval_qrels, cascade_results, k_values
        )
        return {
            "coarse_bits": int(coarse_bits),
            "stage1_pool_k": int(pool_k),
            "stage2_keep_k": int(keep_k),
            "cascade_ndcg@10": float(c_ndcg["NDCG@10"]),
            "cascade_recall@10": float(c_recall["Recall@10"]),
            "cascade_recall@100": float(c_recall["Recall@100"]),
        }

    def _format_granularity_table(self, metrics: dict[str, object]) -> str:
        per_granularity = cast(dict[str, dict[str, object]], metrics["per_granularity"])
        primary_k = metrics["primary_candidate_k"]
        header = (
            f"{'bits':>6}  {'deployNDCG':>10}  {'deployR100':>10}  "
            f"{'C@100':>7}  {'K@90':>7}  {'hybNDCG@10':>10}  "
            f"{'hybR@10':>8}  {'gap-vs-float':>12}"
        )
        lines = [
            f"float baseline ({metrics['rerank_float_source']}): "
            f"NDCG@10={metrics['float_ndcg@10']:.4f} "
            f"Recall@10={metrics['float_recall@10']:.4f}  "
            f"[hybrid K={primary_k}]",
            header,
            "-" * len(header),
        ]
        for bits in self.granularities:
            e = per_granularity[str(bits)]
            containment = cast(
                dict[str, object],
                e.get(
                    "binary_asym_exact_float_top10_containment",
                    e["binary_exact_float_top10_containment"],
                ),
            )
            curve = cast(dict[str, float], containment["sampled_curve"])
            k_at = cast(dict[str, int | None], containment["k_at_containment"])
            k90 = k_at["0.90"]
            k90_text = str(k90) if k90 is not None else f">{containment['k_max']}"
            direct_ndcg = cast(float, e.get("binary_asym_ndcg@10", e["binary_ndcg@10"]))
            direct_recall = cast(
                float, e.get("binary_asym_recall@100", e["binary_recall@100"])
            )
            lines.append(
                f"{bits:>6}  {direct_ndcg:>10.4f}  {direct_recall:>10.4f}  "
                f"{curve.get('100', 0.0):>7.3f}  {k90_text:>7}  "
                f"{cast(float, e[f'hybrid_ndcg@10@K={primary_k}']):>10.4f}  "
                f"{cast(float, e[f'hybrid_recall@10@K={primary_k}']):>8.4f}  "
                f"{cast(float, e['hybrid_vs_float_ndcg@10_gap']):>+12.4f}"
            )
        cascade = metrics.get("cascade")
        if isinstance(cascade, dict):
            lines.append(
                f"cascade [{cascade['coarse_bits']}b -> {self.cfg.model.code_bits}b "
                f"(pool {cascade['stage1_pool_k']} -> {cascade['stage2_keep_k']}) -> float]: "
                f"NDCG@10={cascade['cascade_ndcg@10']:.4f} "
                f"Recall@10={cascade['cascade_recall@10']:.4f}"
            )
        return "\n".join(lines)
