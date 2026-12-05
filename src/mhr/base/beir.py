from __future__ import annotations

import hashlib
import math
import os
import random
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import torch
from beir.datasets.data_loader import GenericDataLoader
from torch import Tensor
from transformers import AutoTokenizer

from mhr.base.beir_download import resolve_beir_dataset_dir
from mhr.base.hf import load_cross_encoder_component, load_transformers_component


@dataclass
class Batch:
    q_input_ids: Tensor
    q_attention_mask: Tensor
    d_pos_input_ids: Tensor
    d_pos_attention_mask: Tensor
    d_neg_input_ids: Tensor
    d_neg_attention_mask: Tensor


class BeirDataModule:
    _TOKENIZER_CACHE: ClassVar[dict[str, Any]] = {}
    _SPLIT_CACHE: ClassVar[
        dict[
            tuple[str, str],
            tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]],
        ]
    ] = {}
    _BM25_STATS_CACHE: ClassVar[
        dict[
            str,
            tuple[
                dict[str, Counter[str]],
                dict[str, int],
                Counter[str],
                dict[str, float],
                float,
            ],
        ]
    ] = {}

    def __init__(
        self,
        dataset: str,
        data_dir: str,
        train_split: str,
        eval_split: str,
        encoder_name: str,
        max_query_length: int,
        max_doc_length: int,
        hard_negative_pool_size: int,
        negatives_per_step: int,
        negative_mining: str,
        bm25_pool_size: int,
        bm25_k1: float,
        bm25_b: float,
        reranker_name: str,
        reranker_type: str,
        reranker_pool_size: int | None,
        reranker_batch_size: int | None,
        reranker_device: str | None,
        query_prefix: str,
        doc_prefix: str,
        seed: int,
        require_train: bool = True,
        require_eval: bool = True,
        verbose: bool = False,
        hf_cache_dir: str | None = None,
        hf_local_files_only: bool = False,
        hard_neg_cache_enabled: bool = False,
        hard_neg_cache_refresh_epochs: int = 4,
        hard_neg_cache_pool_size: int = 64,
    ) -> None:
        init_t0 = time.perf_counter()
        self.verbose = verbose
        self._log_verbose(
            f"[data] init dataset={dataset} train_split={train_split} eval_split={eval_split} "
            f"require_train={require_train} require_eval={require_eval}"
        )
        self.dataset = dataset
        self.data_dir = Path(data_dir)
        self.train_split = train_split
        self.eval_split = eval_split
        self.max_query_length = max_query_length
        self.max_doc_length = max_doc_length
        # ── Eval tokenization cache ──
        # First eval run tokenizes all queries + docs and saves a .pt cache;
        # subsequent runs load it directly, eliminating the CPU tokenization
        # bottleneck that otherwise keeps the GPU idle ~95% of encode time.
        self._eval_tokenized: dict[str, object] | None = None
        self._eval_tokenized_cache_path: Path | None = None
        self.hard_negative_pool_size = max(1, hard_negative_pool_size)
        self.negatives_per_step = max(1, min(negatives_per_step, self.hard_negative_pool_size))
        self.negative_mining = negative_mining.lower()
        self.bm25_pool_size = max(32, bm25_pool_size)
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.reranker_name = reranker_name
        self.reranker_type = reranker_type.strip().lower()
        self.reranker_pool_size = max(8, int(reranker_pool_size or 64))
        self.reranker_batch_size = max(1, int(reranker_batch_size or 32))
        self.reranker_device = reranker_device or "auto"
        self.reranker = None
        self.reranker_tokenizer = None
        self.reranker_backend = ""
        self._warned_large_reranker_batch = False
        self.hard_neg_cache_enabled = bool(hard_neg_cache_enabled)
        self.hard_neg_cache_refresh_epochs = max(1, hard_neg_cache_refresh_epochs)
        self.hard_neg_cache_pool_size = max(
            self.hard_negative_pool_size, self.negatives_per_step, hard_neg_cache_pool_size
        )
        self._hard_neg_cache: dict[str, list[str]] = {}
        self._hard_neg_cache_epoch: int = 0
        self._hard_neg_cache_hits: int = 0
        self._hard_neg_cache_misses: int = 0
        self.hf_cache_dir = hf_cache_dir
        self.hf_local_files_only = hf_local_files_only
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.rng = random.Random(seed)

        tokenizer_t0 = time.perf_counter()
        tokenizer = self._TOKENIZER_CACHE.get(encoder_name)
        if tokenizer is None:
            tokenizer = load_transformers_component(
                cast(Any, AutoTokenizer).from_pretrained,
                encoder_name,
                cache_dir=self.hf_cache_dir,
                local_files_only=self.hf_local_files_only,
            )
            self._TOKENIZER_CACHE[encoder_name] = tokenizer
            self._log_verbose(
                f"[data] tokenizer loaded encoder={encoder_name} "
                f"({time.perf_counter() - tokenizer_t0:.1f}s)"
            )
        else:
            self._log_verbose(
                f"[data] tokenizer cache hit encoder={encoder_name} "
                f"({time.perf_counter() - tokenizer_t0:.2f}s)"
            )
        self.tokenizer = tokenizer

        ensure_t0 = time.perf_counter()
        dataset_dir = self._ensure_dataset()
        self._log_verbose(
            f"[data] dataset ready at {dataset_dir} ({time.perf_counter() - ensure_t0:.1f}s)"
        )
        dataset_key = str(dataset_dir.resolve())
        eval_corpus: dict[str, dict[str, str]] = {}
        eval_queries: dict[str, str] = {}
        eval_qrels: dict[str, dict[str, int]] = {}
        if require_eval:
            eval_t0 = time.perf_counter()
            eval_corpus, eval_queries, eval_qrels = self._load_split_cached(
                dataset_dir, eval_split, verbose=self.verbose
            )
            self._log_verbose(
                f"[data] eval split loaded split={eval_split} "
                f"queries={len(eval_queries)} corpus={len(eval_corpus)} "
                f"({time.perf_counter() - eval_t0:.1f}s)"
            )
        train_corpus: dict[str, dict[str, str]] = {}
        train_queries: dict[str, str] = {}
        train_qrels: dict[str, dict[str, int]] = {}
        if require_train:
            train_t0 = time.perf_counter()
            train_corpus, train_queries, train_qrels = self._load_split_cached(
                dataset_dir, train_split, verbose=self.verbose
            )
            self._log_verbose(
                f"[data] train split loaded split={train_split} "
                f"queries={len(train_queries)} corpus={len(train_corpus)} "
                f"({time.perf_counter() - train_t0:.1f}s)"
            )

        # BEIR typically shares corpus across splits.
        # Prefer whichever split is available and larger.
        corpus = eval_corpus if len(eval_corpus) >= len(train_corpus) else train_corpus

        corpus_t0 = time.perf_counter()
        self.doc_texts: dict[str, str] = {
            doc_id: self._doc_to_text(doc) for doc_id, doc in corpus.items()
        }
        self.doc_ids: list[str] = list(self.doc_texts.keys())
        self.doc_term_freqs: dict[str, Counter[str]] = {}
        self.doc_lens: dict[str, int] = {}
        self.doc_freq: Counter[str] = Counter()
        self.idf: dict[str, float] = {}
        self.avg_doc_len = 0.0
        self._log_verbose(
            f"[data] corpus indexed docs={len(self.doc_ids)} "
            f"({time.perf_counter() - corpus_t0:.1f}s)"
        )
        needs_bm25 = require_train and self.negative_mining.startswith("bm25")
        if needs_bm25:
            bm25_t0 = time.perf_counter()
            self._load_or_build_bm25_stats(dataset_key)
            self._log_verbose(f"[data] bm25 stats ready ({time.perf_counter() - bm25_t0:.1f}s)")
        else:
            self._log_verbose("[data] skipped bm25 stats build (eval-only mode)")

        self.train_queries: dict[str, str] = train_queries
        self.eval_queries: dict[str, str] = eval_queries
        self.eval_qrels: dict[str, dict[str, int]] = eval_qrels

        self.train_positives: dict[str, list[str]] = {}
        if require_train:
            for qid, rels in train_qrels.items():
                pos_ids = [
                    doc_id for doc_id, rel in rels.items() if rel > 0 and doc_id in self.doc_texts
                ]
                if pos_ids and qid in self.train_queries:
                    self.train_positives[qid] = pos_ids

        self.train_positive_sets: dict[str, set[str]] = {
            qid: set(doc_ids) for qid, doc_ids in self.train_positives.items()
        }
        self.train_query_terms: dict[str, list[str]] = {
            qid: self._analyze(q_text) for qid, q_text in self.train_queries.items()
        }
        self.train_qids: list[str] = list(self.train_positives.keys())
        if require_train and not self.train_qids:
            raise ValueError(
                f"No train positives found for dataset='{dataset}' split='{train_split}'. "
                "Check split name and dataset availability."
            )
        self._log_verbose(f"[data] init complete ({time.perf_counter() - init_t0:.1f}s)")

    def _log_verbose(self, message: str) -> None:
        if self.verbose:
            print(message)

    @classmethod
    def _load_split_cached(
        cls,
        dataset_dir: Path,
        split: str,
        *,
        verbose: bool = False,
    ) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
        key = (str(dataset_dir.resolve()), split)
        cached = cls._SPLIT_CACHE.get(key)
        if cached is not None:
            if verbose:
                print(f"[data] split cache hit split={split}")
            return cached
        if verbose:
            print(f"[data] split cache miss split={split}; reading from disk")
        try:
            loaded = cast(
                tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]],
                GenericDataLoader(data_folder=str(dataset_dir)).load(split=split),
            )
        except ValueError as exc:
            raise ValueError(
                f"Failed to load split='{split}' from dataset folder '{dataset_dir}'. "
                "Expected BEIR format files (corpus.jsonl, queries.jsonl, qrels/<split>.tsv). "
                "If this dataset has no train split (for example BEIR nq), provide a local "
                "converted training folder and point `data.train_datasets` to that folder path."
            ) from exc
        cls._SPLIT_CACHE[key] = loaded
        return loaded

    def _ensure_dataset(self) -> Path:
        raw = Path(self.dataset)
        if raw.exists():
            return raw.resolve()
        return resolve_beir_dataset_dir(self.dataset, str(self.data_dir))

    @staticmethod
    def _doc_to_text(doc: dict[str, str]) -> str:
        title = doc.get("title", "").strip()
        text = doc.get("text", "").strip()
        if title and text:
            return f"{title}. {text}"
        return title or text

    @staticmethod
    def _analyze(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _build_bm25_stats(self) -> None:
        build_t0 = time.perf_counter()
        n_docs_total = len(self.doc_ids)
        if n_docs_total == 0:
            self.avg_doc_len = 0.0
            return
        progress_every = max(50_000, n_docs_total // 40)
        total_len = 0
        for idx, (did, text) in enumerate(self.doc_texts.items(), start=1):
            terms = self._analyze(text)
            tf = Counter(terms)
            self.doc_term_freqs[did] = tf
            self.doc_lens[did] = len(terms)
            total_len += len(terms)
            for term in tf:
                self.doc_freq[term] += 1
            if idx % progress_every == 0 or idx == n_docs_total:
                elapsed = max(time.perf_counter() - build_t0, 1e-9)
                docs_per_sec = idx / elapsed
                self._log_verbose(
                    f"[data] bm25 build progress {idx}/{n_docs_total} "
                    f"({idx / n_docs_total:.1%}) {docs_per_sec:.0f} docs/s"
                )

        n_docs = max(1, len(self.doc_ids))
        self.avg_doc_len = total_len / float(n_docs)
        for term, df in self.doc_freq.items():
            # BM25 idf with +1 smoothing.
            self.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _load_or_build_bm25_stats(self, dataset_key: str) -> None:
        cached = self._BM25_STATS_CACHE.get(dataset_key)
        if cached is not None:
            (
                self.doc_term_freqs,
                self.doc_lens,
                self.doc_freq,
                self.idf,
                self.avg_doc_len,
            ) = cached
            self._log_verbose("[data] bm25 stats cache hit (in-process)")
            return

        self._log_verbose("[data] bm25 stats cache miss; building now")
        self._build_bm25_stats()
        self._BM25_STATS_CACHE[dataset_key] = (
            self.doc_term_freqs,
            self.doc_lens,
            self.doc_freq,
            self.idf,
            self.avg_doc_len,
        )

    def _tokenize(self, texts: list[str], max_length: int) -> tuple[Tensor, Tensor]:
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return tokens["input_ids"], tokens["attention_mask"]

    # ~1.6 GiB peak per chunk for the default 512-token width
    # (200 K × 512 × 2 tensors × 8 bytes).
    _TOKENIZE_CHUNK_SIZE: int = 200_000

    def _bm25_score(self, query_terms: list[str], doc_id: str) -> float:
        tf = self.doc_term_freqs[doc_id]
        dl = self.doc_lens[doc_id]
        denom_norm = self.bm25_k1 * (
            1.0 - self.bm25_b + self.bm25_b * dl / max(self.avg_doc_len, 1.0)
        )
        score = 0.0
        for t in query_terms:
            f_td = tf.get(t, 0)
            if f_td <= 0:
                continue
            idf_t = self.idf.get(t, 0.0)
            score += idf_t * (f_td * (self.bm25_k1 + 1.0)) / (f_td + denom_norm)
        return score

    def _rank_negative_candidates(
        self,
        query_text: str,
        query_terms: list[str],
        candidates: list[str],
    ) -> list[str]:
        return sorted(
            candidates,
            key=lambda did: self._bm25_score(query_terms, did),
            reverse=True,
        )

    def _sample_negative_candidates(self, pos_set: set[str]) -> list[str]:
        n_target = min(self.bm25_pool_size, max(1, len(self.doc_ids) - len(pos_set)))
        candidates: list[str] = []
        seen: set[str] = set()
        while len(candidates) < n_target:
            did = self.rng.choice(self.doc_ids)
            if did in pos_set or did in seen:
                continue
            seen.add(did)
            candidates.append(did)
        return candidates

    @staticmethod
    def _resolve_reranker_device(device: str) -> str:
        if device != "auto":
            return device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _resolve_reranker_backend(self) -> str:
        if self.reranker_type == "cross_encoder":
            return "cross_encoder"
        if self.reranker_type != "auto":
            raise ValueError(
                "Unsupported data.reranker_type. Expected one of: auto, cross_encoder."
            )
        if "cross-encoder" in self.reranker_name.lower():
            return "cross_encoder"
        raise ValueError(
            f"reranker_name={self.reranker_name!r} is not a cross-encoder; the "
            "bi-encoder mining backend was removed."
        )

    def _ensure_reranker(self) -> None:
        if self.reranker is not None:
            return
        resolved = self._resolve_reranker_device(self.reranker_device)
        backend = self._resolve_reranker_backend()
        self.reranker_backend = backend
        self._log_verbose(
            f"[data] loading reranker model={self.reranker_name} type={backend} device={resolved}"
        )
        from sentence_transformers import CrossEncoder

        self.reranker = load_cross_encoder_component(
            CrossEncoder,
            self.reranker_name,
            cache_dir=self.hf_cache_dir,
            local_files_only=self.hf_local_files_only,
            device=resolved,
        )

    def _rerank_with_reranker_many(
        self, query_texts: list[str], candidate_doc_ids_batch: list[list[str]]
    ) -> list[list[str]]:
        self._ensure_reranker()
        assert self.reranker is not None
        if len(query_texts) != len(candidate_doc_ids_batch):
            raise ValueError("query_texts and candidate_doc_ids_batch must have the same length.")

        pairs: list[tuple[str, str]] = []
        lengths: list[int] = []
        for query_text, candidate_doc_ids in zip(
            query_texts, candidate_doc_ids_batch, strict=False
        ):
            lengths.append(len(candidate_doc_ids))
            pairs.extend((query_text, self.doc_texts[did]) for did in candidate_doc_ids)
        if not pairs:
            return [[] for _ in query_texts]

        rerank_t0 = time.perf_counter()
        self._log_verbose(
            "[data] reranker "
            f"type={self.reranker_backend} "
            f"queries={len(query_texts)} pairs={len(pairs)} "
            f"batch_size={self.reranker_batch_size}"
        )
        scores = self.reranker.predict(
            pairs,
            batch_size=self.reranker_batch_size,
            show_progress_bar=False,
        )
        score_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        elapsed = max(time.perf_counter() - rerank_t0, 1e-9)
        self._log_verbose(
            f"[data] reranker done ({elapsed:.1f}s, {len(pairs) / elapsed:.0f} pairs/s)"
        )

        ranked_all: list[list[str]] = []
        cursor = 0
        for candidate_doc_ids, length in zip(candidate_doc_ids_batch, lengths, strict=False):
            split_scores = score_arr[cursor : cursor + length]
            cursor += length
            ranked = sorted(
                zip(candidate_doc_ids, split_scores.tolist(), strict=False),
                key=lambda x: float(x[1]),
                reverse=True,
            )
            ranked_all.append([did for did, _ in ranked])
        return ranked_all

    def maybe_refresh_hard_neg_cache(self, epoch: int) -> None:
        """Trainer hook: clear the cache at epoch boundaries divisible by K.

        Epoch 0 is treated as a fresh-cache state — we don't clear before
        the first epoch so subsequent reuse within the K-window keeps the
        first-touch mining cost amortised across all those epochs.
        """
        if not self.hard_neg_cache_enabled:
            return
        if epoch == 0:
            self._hard_neg_cache_epoch = 0
            return
        if epoch % self.hard_neg_cache_refresh_epochs == 0:
            total = self._hard_neg_cache_hits + self._hard_neg_cache_misses
            hit_rate = self._hard_neg_cache_hits / total if total > 0 else float("nan")
            self._log_verbose(
                f"[data] hard-neg cache refresh at epoch {epoch} "
                f"(window epochs {self._hard_neg_cache_epoch}..{epoch - 1}, "
                f"size={len(self._hard_neg_cache)}, hit_rate={hit_rate:.3f})"
            )
            self._hard_neg_cache.clear()
            self._hard_neg_cache_hits = 0
            self._hard_neg_cache_misses = 0
            self._hard_neg_cache_epoch = epoch

    def _populate_hard_neg_cache(self, missing_qids: list[str]) -> None:
        """Run BM25 + optional reranker for ``missing_qids`` and persist into
        ``self._hard_neg_cache``. Batches the reranker call across the whole
        chunk so the cross-encoder forward sees one large tensor instead of
        N=batch_size single-query calls.
        """
        if not missing_qids:
            return
        use_reranker = self.negative_mining == "bm25+reranker"
        per_qid_ranked: list[list[str]] = []
        rerank_queries: list[str] = []
        rerank_pools: list[list[str]] = []
        rerank_positions: list[int] = []
        rerank_tails: list[list[str]] = []
        for qid in missing_qids:
            query_text = self.train_queries[qid]
            pos_set = self.train_positive_sets[qid]
            neg_candidates = self._sample_negative_candidates(pos_set)
            q_terms = self.train_query_terms.get(qid, [])
            ranked = self._rank_negative_candidates(query_text, q_terms, neg_candidates)
            if use_reranker:
                rerank_pool = ranked[: min(self.reranker_pool_size, len(ranked))]
                rerank_queries.append(query_text)
                rerank_pools.append(rerank_pool)
                rerank_positions.append(len(per_qid_ranked))
                rerank_tails.append(ranked[len(rerank_pool) :])
            per_qid_ranked.append(ranked)
        if use_reranker and rerank_positions:
            reranked = self._rerank_with_reranker_many(rerank_queries, rerank_pools)
            for idx, pool, tail in zip(rerank_positions, reranked, rerank_tails, strict=False):
                per_qid_ranked[idx] = pool + tail
        for qid, ranked in zip(missing_qids, per_qid_ranked, strict=False):
            self._hard_neg_cache[qid] = ranked[: self.hard_neg_cache_pool_size]

    def get_train_batch(
        self, batch_size: int, *, return_texts: bool = False
    ) -> Batch | tuple[Batch, list[str], list[str], list[str]]:
        if not self.train_qids:
            raise RuntimeError(
                "Training batches requested, "
                "but this data module was initialized without train split data."
            )
        batch_t0 = time.perf_counter()
        q_texts: list[str] = []
        pos_texts: list[str] = []
        raw_q_texts: list[str] = []
        raw_pos_texts: list[str] = []
        neg_candidates_per_sample: list[list[str]] = []
        rerank_positions: list[int] = []
        rerank_queries: list[str] = []
        rerank_candidate_pools: list[list[str]] = []
        rerank_tail_per_sample: list[list[str]] = []
        use_reranker = self.negative_mining == "bm25+reranker"

        # Pre-draw all qids for the batch so the cache miss-list can be
        # populated with one batched reranker call. Without this, a hot
        # mini-batch with many cache misses would issue back-to-back
        # single-qid reranker forwards.
        batch_qids: list[str] = [self._sample_train_qid() for _ in range(batch_size)]
        if self.hard_neg_cache_enabled:
            missing = [qid for qid in batch_qids if qid not in self._hard_neg_cache]
            self._hard_neg_cache_hits += batch_size - len(missing)
            self._hard_neg_cache_misses += len(missing)
            if missing:
                self._populate_hard_neg_cache(missing)

        for qid in batch_qids:
            query_text = self.train_queries[qid]
            q_texts.append(f"{self.query_prefix}{query_text}")
            raw_q_texts.append(query_text)

            pos_doc_id = self.rng.choice(self.train_positives[qid])
            pos_texts.append(f"{self.doc_prefix}{self.doc_texts[pos_doc_id]}")
            raw_pos_texts.append(self.doc_texts[pos_doc_id])

            if self.hard_neg_cache_enabled:
                # Already populated above; cache hit guaranteed.
                neg_candidates_per_sample.append(self._hard_neg_cache[qid])
                continue

            pos_set = self.train_positive_sets[qid]
            neg_candidates = self._sample_negative_candidates(pos_set)
            q_terms = self.train_query_terms.get(qid, [])
            ranked_negs = self._rank_negative_candidates(query_text, q_terms, neg_candidates)
            if use_reranker:
                rerank_pool = ranked_negs[: min(self.reranker_pool_size, len(ranked_negs))]
                rerank_queries.append(query_text)
                rerank_candidate_pools.append(rerank_pool)
                rerank_positions.append(len(neg_candidates_per_sample))
                rerank_tail_per_sample.append(ranked_negs[len(rerank_pool) :])
            neg_candidates_per_sample.append(ranked_negs)

        if use_reranker and rerank_positions:
            total_pairs = sum(len(pool) for pool in rerank_candidate_pools)
            if total_pairs >= 8_192 and not self._warned_large_reranker_batch:
                self._warned_large_reranker_batch = True
                self._log_verbose(
                    "[data] large reranker mining workload detected "
                    f"(batch_size={batch_size}, queries={len(rerank_queries)}, "
                    f"reranker_pool_size={self.reranker_pool_size}, pairs={total_pairs}, "
                    f"model={self.reranker_name}, type={self._resolve_reranker_backend()}). "
                    "The first training step can take a long time before any epoch logs appear."
                )
            reranked_pools = self._rerank_with_reranker_many(rerank_queries, rerank_candidate_pools)
            for sample_idx, reranked_pool, tail in zip(
                rerank_positions, reranked_pools, rerank_tail_per_sample, strict=False
            ):
                neg_candidates_per_sample[sample_idx] = reranked_pool + tail

        # Draw ``negatives_per_step`` distinct hard negatives per query from
        # the top ``hard_negative_pool_size`` of the ranked pool. When the
        # configured step count is 1 this preserves the legacy "rotate
        # through the pool stochastically" behaviour; when > 1 each query
        # contributes negatives_per_step explicit negatives to the batch.
        neg_texts: list[str] = []  # length = batch_size * negatives_per_step
        raw_neg_texts: list[str] = []
        for ranked_negs in neg_candidates_per_sample:
            top_negs = ranked_negs[: self.hard_negative_pool_size]
            pool = top_negs if top_negs else ranked_negs
            if not pool:
                raise RuntimeError("empty hard-negative candidate pool for a training query")
            if self.negatives_per_step >= len(pool):
                chosen = list(pool)
                while len(chosen) < self.negatives_per_step:
                    chosen.append(self.rng.choice(pool))
            else:
                chosen = self.rng.sample(list(pool), self.negatives_per_step)
            for did in chosen:
                neg_texts.append(f"{self.doc_prefix}{self.doc_texts[did]}")
                raw_neg_texts.append(self.doc_texts[did])

        q_ids, q_mask = self._tokenize(q_texts, self.max_query_length)
        p_ids, p_mask = self._tokenize(pos_texts, self.max_doc_length)
        n_ids, n_mask = self._tokenize(neg_texts, self.max_doc_length)

        self._log_verbose(f"[data] train batch ready ({time.perf_counter() - batch_t0:.1f}s)")

        batch = Batch(
            q_input_ids=q_ids,
            q_attention_mask=q_mask,
            d_pos_input_ids=p_ids,
            d_pos_attention_mask=p_mask,
            d_neg_input_ids=n_ids,
            d_neg_attention_mask=n_mask,
        )
        if return_texts:
            return batch, raw_q_texts, raw_pos_texts, raw_neg_texts
        return batch

    def _sample_train_qid(self) -> str:
        return self.rng.choice(self.train_qids)

    def _eval_cache_fingerprint(self, cache_dir: Path) -> str:
        """Stable fingerprint of the exact tokenization recipe for this eval.

        The tokenized eval cache must not be shared across tokenizers or
        prefix configs: a cache built by one model (e.g. BGE with its
        instruction prefix) silently poisons another model's eval (e.g. E5)
        if the cache key ignores the recipe. Include tokenizer identity,
        both prefixes, and a corpus content fingerprint so every distinct
        recipe gets its own cache file and corpus edits invalidate it.
        """
        parts = [
            self.tokenizer.name_or_path or type(self.tokenizer).__name__,
            self.query_prefix or "",
            self.doc_prefix or "",
            # Padding/truncation recipe version: cache layout (widths/dtypes)
            # must match the tokenizer call that produced it. Bump this when
            # the padding strategy changes so stale caches rebuild instead of
            # being loaded with a mismatched layout.
            "doc-pad:corpus-longest",
        ]
        corpus_path = cache_dir / "corpus.jsonl"
        try:
            size = corpus_path.stat().st_size
            with corpus_path.open("rb") as fh:
                if size <= 256 * (1 << 20):
                    chunk = fh.read()
                else:
                    chunk = fh.read(16 * (1 << 20))  # large corpora: header + size
            parts.append(f"{hashlib.md5(chunk).hexdigest()}:{size}")
        except OSError:
            parts.append("no-corpus")
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def _ensure_eval_tokenized(self) -> None:
        """Build or load a pre-tokenized tensor cache for the eval set.

        The cache stores ``(input_ids, attention_mask)`` for every query and
        document so that subsequent eval runs skip CPU tokenization entirely.
        Cache key includes max_query_length, max_doc_length, the tokenizer
        identity, both prefixes, and a corpus fingerprint, so any change to
        the tokenization recipe triggers a rebuild. A stale or mismatched
        cache is never loaded silently: recipe mismatches (including legacy
        caches from before the fingerprint was introduced) are logged and
        rebuilt.
        """
        if self._eval_tokenized is not None:
            return
        cache_dir = self._ensure_dataset()
        cache_fp = self._eval_cache_fingerprint(cache_dir)
        cache_name = (
            f"eval_tokenized_{cache_fp}_q{self.max_query_length}"
            f"_d{self.max_doc_length}.pt"
        )
        cache_path = cache_dir / cache_name
        if os.environ.get("DEEPHASH_EVAL_CACHE_DIR"):  # data dir may sit on a full disk
            cache_path = Path(os.environ["DEEPHASH_EVAL_CACHE_DIR"]) / cache_dir.name / cache_name
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._eval_tokenized_cache_path = cache_path

        if cache_path.exists():
            t0 = time.perf_counter()
            self._eval_tokenized = torch.load(cache_path, map_location="cpu", weights_only=True)
            if self._eval_tokenized.get("_cache_fp") == cache_fp:
                self._log_verbose(
                    f"[data] eval tokenized cache loaded "
                    f"queries={len(self._eval_tokenized['qids']):,} "
                    f"docs={len(self._eval_tokenized['dids']):,} "
                    f"({time.perf_counter() - t0:.1f}s)"
                )
                return
            self._log_verbose(
                "[data] eval tokenized cache recipe mismatch "
                "(tokenizer/prefix/corpus changed); rebuilding"
            )
            self._eval_tokenized = None

        # ── Build cache ──
        t0 = time.perf_counter()
        self._log_verbose("[data] eval tokenized cache miss; building now")
        eval_queries = self.eval_queries
        eval_docs = self.doc_texts

        qids_all = list(eval_queries.keys())
        q_texts = [f"{self.query_prefix}{eval_queries[qid]}" for qid in qids_all]
        q_input_ids, q_attention_mask = self._tokenize(q_texts, self.max_query_length)

        dids_all = list(eval_docs.keys())
        # Build doc texts on-the-fly per chunk so we never hold a list of
        # 5M+ prefixed strings in addition to the tensors.
        chunk_size = max(1, self._TOKENIZE_CHUNK_SIZE)
        N = len(dids_all)
        if N <= chunk_size:
            d_texts = [f"{self.doc_prefix}{eval_docs[did]}" for did in dids_all]
            d_input_ids, d_attention_mask = self._tokenize(d_texts, self.max_doc_length)
        else:
            # Tokenize per chunk with dynamic padding ("longest" within each
            # chunk), then assemble one corpus-wide rectangular tensor padded
            # to the global max doc length. Identical semantics to the
            # single-call ``_tokenize`` path above (which pads to the batch
            # max), so trimming each eval batch to its longest row stays effective and the
            # cache does not balloon to a fixed ``max_doc_length`` width.
            # Preallocate the final tensors and copy chunk-by-chunk so we
            # never hold every padded chunk simultaneously.
            ids_chunks: list[Tensor] = []
            mask_chunks: list[Tensor] = []
            chunk_widths: list[int] = []
            n_chunks = (N + chunk_size - 1) // chunk_size
            for ci, start in enumerate(range(0, N, chunk_size)):
                end = min(start + chunk_size, N)
                chunk_texts = [
                    f"{self.doc_prefix}{eval_docs[dids_all[i]]}"
                    for i in range(start, end)
                ]
                tokens = self.tokenizer(
                    chunk_texts,
                    padding="longest",
                    truncation=True,
                    max_length=self.max_doc_length,
                    return_tensors="pt",
                )
                ids_chunks.append(tokens["input_ids"].to(torch.int32))
                mask_chunks.append(tokens["attention_mask"].to(torch.bool))
                chunk_widths.append(tokens["input_ids"].shape[1])
                if ci % 5 == 0 and ci > 0:
                    self._log_verbose(
                        f"[data] eval tokenized chunk {ci}/{n_chunks} "
                        f"({end}/{N:,} docs)"
                    )
            global_width = max(chunk_widths)
            if all(w == global_width for w in chunk_widths):
                d_input_ids = torch.cat(ids_chunks, dim=0)
                d_attention_mask = torch.cat(mask_chunks, dim=0).to(torch.int32)
            else:
                d_input_ids = torch.empty((N, global_width), dtype=torch.int32)
                d_attention_mask = torch.empty((N, global_width), dtype=torch.int32)
                pos = 0
                for width, ids_c, mask_c in zip(
                    chunk_widths, ids_chunks, mask_chunks, strict=True
                ):
                    n = ids_c.shape[0]
                    d_input_ids[pos : pos + n, :width] = ids_c
                    d_attention_mask[pos : pos + n, :width] = mask_c
                    pos += n

        self._eval_tokenized = {
            "_cache_fp": cache_fp,
            "qids": qids_all,
            "q_input_ids": q_input_ids,
            "q_attention_mask": q_attention_mask,
            "dids": dids_all,
            "d_input_ids": d_input_ids,
            "d_attention_mask": d_attention_mask,
        }
        # atomic write so concurrent processes don't read a half-written file
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch.save(self._eval_tokenized, tmp_path)
        tmp_path.rename(cache_path)
        self._log_verbose(
            f"[data] eval tokenized cache built and saved "
            f"queries={len(qids_all):,} docs={len(dids_all):,} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    def iter_eval_query_batches(
        self, batch_size: int
    ) -> Iterator[tuple[list[str], Tensor, Tensor]]:
        self._ensure_eval_tokenized()
        cache = self._eval_tokenized
        assert cache is not None
        qids: list[str] = cache["qids"]  # type: ignore[assignment]
        q_input_ids: Tensor = cache["q_input_ids"]  # type: ignore[assignment]
        q_attention_mask: Tensor = cache["q_attention_mask"]  # type: ignore[assignment]
        for i in range(0, len(qids), batch_size):
            mask = q_attention_mask[i : i + batch_size]
            width = max(1, int(mask.sum(dim=1).max()))  # trim corpus-wide right padding
            assert not mask[:, width:].any(), "eval cache must be right-padded to trim it"
            yield (
                qids[i : i + batch_size],
                q_input_ids[i : i + batch_size, :width],
                mask[:, :width],
            )

    def iter_eval_doc_batches(
        self, batch_size: int, length_bucketing: bool = False, return_positions: bool = False
    ) -> Iterator[tuple]:
        """Yield ``(ids, input_ids, mask)`` doc batches, each trimmed to its own
        longest row. ``length_bucketing`` sorts docs by length first, which is
        what makes the trim pay off (2-4x on BEIR; a random batch of 2048 almost
        always holds a max-length doc). Sorting permutes yield order; pass
        ``return_positions`` to also get each row's corpus position (LongTensor)
        so callers can write results back in corpus order."""
        self._ensure_eval_tokenized()
        cache = self._eval_tokenized
        assert cache is not None
        dids: list[str] = cache["dids"]  # type: ignore[assignment]
        d_input_ids: Tensor = cache["d_input_ids"]  # type: ignore[assignment]
        d_attention_mask: Tensor = cache["d_attention_mask"]  # type: ignore[assignment]
        order = torch.arange(len(dids))
        if length_bucketing:
            order = d_attention_mask.sum(dim=1).argsort()
            dids = [dids[i] for i in order.tolist()]
            d_input_ids = d_input_ids[order]
            d_attention_mask = d_attention_mask[order]
        for i in range(0, len(dids), batch_size):
            mask = d_attention_mask[i : i + batch_size]
            # The cache is right-padded to the corpus-wide max; trim each batch to
            # its own longest row so attention does not run over dead padding.
            width = max(1, int(mask.sum(dim=1).max()))
            assert not mask[:, width:].any(), "eval cache must be right-padded to trim it"
            batch = (dids[i : i + batch_size], d_input_ids[i : i + batch_size, :width], mask[:, :width])
            yield (*batch, order[i : i + batch_size]) if return_positions else batch
