"""Training and evaluation data for MHR.

``MHRDataModule`` adds to the BEIR loader the raw batch texts needed by
cross-encoder distillation and the cached frozen-teacher candidate pool.
``MixedTrainDataModule`` draws batches from several datasets.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

from torch import Tensor

from mhr.base.beir import Batch, BeirDataModule


@dataclass
class TeacherCandidateBatch:
    input_ids: Tensor
    attention_mask: Tensor
    texts: list[str]
    doc_ids: list[str]


def load_teacher_hard_negatives(
    path: str | Path,
) -> tuple[dict[str, object], dict[str, list[str]]]:
    """Load an offline corpus-global teacher candidate cache.

    The first JSONL record may contain ``{"_meta": ...}``; subsequent records
    must contain a query id and teacher-ranked document ids. Scores are allowed
    for diagnostics but are deliberately not required by the sampler.
    """
    cache_path = Path(path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Teacher hard-negative cache not found: {cache_path}")
    metadata: dict[str, object] = {}
    candidates: dict[str, list[str]] = {}
    with cache_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in teacher cache {cache_path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Teacher cache row {line_no} must be an object.")
            if "_meta" in row:
                if line_no != 1 or not isinstance(row["_meta"], dict):
                    raise ValueError("Teacher cache metadata must be an object on the first row.")
                metadata = row["_meta"]
                continue
            qid = str(row.get("qid", "")).strip()
            raw_doc_ids = row.get("doc_ids")
            if not qid or not isinstance(raw_doc_ids, list):
                raise ValueError(
                    f"Teacher cache row {line_no} requires non-empty qid and doc_ids list."
                )
            if qid in candidates:
                raise ValueError(f"Duplicate qid={qid!r} in teacher cache {cache_path}.")
            candidates[qid] = list(dict.fromkeys(str(did) for did in raw_doc_ids))
    if not candidates:
        raise ValueError(f"Teacher hard-negative cache is empty: {cache_path}")
    return metadata, candidates


class MHRDataModule(BeirDataModule):
    def __init__(self, *args: object, **kwargs: object) -> None:
        teacher_path = kwargs.pop("teacher_hard_negatives_path", None)
        require_train = bool(kwargs.get("require_train", True))
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._capture: list[list[str]] | None = None
        self._capture_qids: list[str] | None = None
        self.teacher_hard_negative_metadata: dict[str, object] = {}
        self._teacher_hard_negatives: dict[str, list[str]] = {}
        if teacher_path is not None and require_train:
            self.teacher_hard_negative_metadata, self._teacher_hard_negatives = (
                load_teacher_hard_negatives(str(teacher_path))
            )
            cached_dataset = self.teacher_hard_negative_metadata.get("dataset")
            if cached_dataset is not None and str(cached_dataset) != self.dataset:
                raise ValueError(
                    f"Teacher cache dataset={cached_dataset!r} does not match "
                    f"training dataset={self.dataset!r}."
                )
            self._log_verbose(
                f"[data] loaded global teacher candidates for "
                f"{len(self._teacher_hard_negatives)} queries from {teacher_path}"
            )
    @overload
    def get_train_batch(
        self, batch_size: int, *, return_texts: Literal[False] = False
    ) -> Batch: ...

    @overload
    def get_train_batch(
        self, batch_size: int, *, return_texts: Literal[True]
    ) -> tuple[Batch, list[str], list[str], list[str]]: ...

    @overload
    def get_train_batch(
        self, batch_size: int, *, return_texts: bool = False
    ) -> Batch | tuple[Batch, list[str], list[str], list[str]]: ...

    def get_train_batch(
        self, batch_size: int, *, return_texts: bool = False
    ) -> Batch | tuple[Batch, list[str], list[str], list[str]]:
        return super().get_train_batch(batch_size, return_texts=return_texts)

    def reseed(self, value: int) -> None:
        """Re-seed the sampling RNG (per-epoch reproducibility). Single-module
        counterpart to ``MixedTrainDataModule.reseed`` so the trainer can call
        ``self.data.reseed(...)`` uniformly."""
        self.rng.seed(value)

    def _sample_train_qid(self) -> str:
        qid = super()._sample_train_qid()
        if self._capture_qids is not None:
            self._capture_qids.append(qid)
        return qid

    def _tokenize(self, texts: list[str], max_length: int) -> tuple[Tensor, Tensor]:
        if self._capture is not None:
            self._capture.append(list(texts))
        return super()._tokenize(texts, max_length)

    def get_train_batch_with_texts(
        self, batch_size: int
    ) -> tuple[Batch, list[str], list[str], list[str]]:
        """Same as ``get_train_batch`` but also returns the raw query /
        positive / negative texts (with the E5 prefixes stripped, ready for a
        cross-encoder). Negatives are flattened ``[B * negatives_per_step]``,
        matching the negative tensor layout.
        """
        self._capture = []
        try:
            batch = self.get_train_batch(batch_size)
        finally:
            captured = self._capture
            self._capture = None
        if captured is None or len(captured) != 3:
            raise RuntimeError(
                f"Expected 3 tokenize calls (query/pos/neg) during get_train_batch, "
                f"captured {0 if captured is None else len(captured)}."
            )
        q_texts, pos_texts, neg_texts = captured
        return (
            batch,
            [self._strip_prefix(t, self.query_prefix) for t in q_texts],
            [self._strip_prefix(t, self.doc_prefix) for t in pos_texts],
            [self._strip_prefix(t, self.doc_prefix) for t in neg_texts],
        )

    def get_train_batch_with_teacher_candidates(
        self,
        batch_size: int,
        *,
        candidates_per_query: int,
        head_docs: int,
        include_batch_texts: bool,
    ) -> tuple[Batch, list[str], list[str], list[str], TeacherCandidateBatch]:
        """Build an ordinary ICT batch plus a separate global teacher pool."""
        if not self._teacher_hard_negatives:
            raise RuntimeError("Global teacher candidates were not loaded.")
        self._capture_qids = []
        try:
            if include_batch_texts:
                batch, q_texts, pos_texts, neg_texts = self.get_train_batch_with_texts(batch_size)
            else:
                batch = self.get_train_batch(batch_size)
                q_texts, pos_texts, neg_texts = [], [], []
        finally:
            qids = self._capture_qids
            self._capture_qids = None
        if qids is None or len(qids) != batch_size:
            raise RuntimeError(f"Expected {batch_size} captured query ids, got {len(qids or [])}.")

        candidate_ids = self._select_teacher_candidate_ids(
            qids, candidates_per_query=candidates_per_query, head_docs=head_docs
        )
        if not candidate_ids:
            raise RuntimeError("Global teacher candidate batch is empty.")
        raw_texts = [self.doc_texts[did] for did in candidate_ids]
        tokenized_texts = [f"{self.doc_prefix}{text}" for text in raw_texts]
        input_ids, attention_mask = self._tokenize(tokenized_texts, self.max_doc_length)
        candidates = TeacherCandidateBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            texts=raw_texts,
            doc_ids=candidate_ids,
        )
        return batch, q_texts, pos_texts, neg_texts, candidates

    def _select_teacher_candidate_ids(
        self, qids: list[str], *, candidates_per_query: int, head_docs: int
    ) -> list[str]:
        selected: list[str] = []
        for qid in qids:
            cached = self._teacher_hard_negatives.get(qid)
            if cached is None:
                raise RuntimeError(f"Global teacher cache has no entry for qid={qid!r}.")
            ranked = [did for did in cached if did in self.doc_texts]
            n_head = min(head_docs, candidates_per_query, len(ranked))
            chosen = ranked[:n_head]
            tail_count = min(candidates_per_query - len(chosen), len(ranked) - n_head)
            if tail_count > 0:
                chosen.extend(self.rng.sample(ranked[n_head:], tail_count))
            selected.extend(chosen)
        return list(dict.fromkeys(selected))

    @staticmethod
    def _strip_prefix(text: str, prefix: str) -> str:
        return text[len(prefix) :] if prefix and text.startswith(prefix) else text


class MixedTrainDataModule:
    """Train on a *mix* of BEIR datasets. Wraps one ``MHRDataModule`` per
    training dataset (each with its own corpus, BM25 index, and hard-negative
    mining) and draws each training batch from a single sub-module chosen with
    probability proportional to its train-set size — i.e. concatenate-and-shuffle
    semantics. The modern recipe (E5/BGE/GTE/arctic) trains on a diverse mix for
    better zero-shot generalization than MS MARCO alone.

    Only the *training* surface the trainer uses is implemented; evaluation is
    unaffected (the trainer builds a fresh per-dataset module for each eval set).
    One cross-encoder reranker is loaded and shared across sub-modules.
    """

    def __init__(self, submodules: list[MHRDataModule], seed: int, verbose: bool = False) -> None:
        if not submodules:
            raise ValueError("MixedTrainDataModule needs at least one sub-module.")
        self.subs = submodules
        self.rng = random.Random(seed)
        sizes = [max(1, len(s.train_qids)) for s in submodules]
        total = float(sum(sizes))
        self._weights = [n / total for n in sizes]
        if verbose:
            parts = ", ".join(
                f"{getattr(s, 'dataset', f'ds{i}')}={n}({w:.0%})"
                for i, (s, n, w) in enumerate(zip(submodules, sizes, self._weights, strict=True))
            )
            print(f"[data] training mix over {len(submodules)} datasets (size-weighted): {parts}")

    def _pick(self) -> MHRDataModule:
        return self.rng.choices(self.subs, weights=self._weights, k=1)[0]

    def get_train_batch(self, batch_size: int) -> Batch:
        return self._pick().get_train_batch(batch_size)

    def get_train_batch_with_texts(
        self, batch_size: int
    ) -> tuple[Batch, list[str], list[str], list[str]]:
        return self._pick().get_train_batch_with_texts(batch_size)

    def get_train_batch_with_teacher_candidates(
        self,
        batch_size: int,
        *,
        candidates_per_query: int,
        head_docs: int,
        include_batch_texts: bool,
    ) -> tuple[Batch, list[str], list[str], list[str], TeacherCandidateBatch]:
        return self._pick().get_train_batch_with_teacher_candidates(
            batch_size,
            candidates_per_query=candidates_per_query,
            head_docs=head_docs,
            include_batch_texts=include_batch_texts,
        )

    def reseed(self, value: int) -> None:
        self.rng.seed(value)
        for i, s in enumerate(self.subs):
            s.rng.seed(value + 7919 * (i + 1))

    def maybe_refresh_hard_neg_cache(self, epoch: int) -> None:
        for s in self.subs:
            s.maybe_refresh_hard_neg_cache(epoch)

    def _ensure_reranker(self) -> None:
        """Load the reranker once (on the first sub-module) and share it with
        the rest, so all datasets mine with a single cross-encoder copy."""
        self.subs[0]._ensure_reranker()
        for s in self.subs[1:]:
            s.reranker = self.subs[0].reranker
            s.reranker_backend = self.subs[0].reranker_backend

    @property
    def reranker(self) -> object:
        return self.subs[0].reranker

    @property
    def reranker_backend(self) -> str:
        return self.subs[0].reranker_backend

    @property
    def reranker_batch_size(self) -> int:
        return self.subs[0].reranker_batch_size

    @property
    def query_prefix(self) -> str:
        return self.subs[0].query_prefix

    @property
    def doc_prefix(self) -> str:
        return self.subs[0].doc_prefix
