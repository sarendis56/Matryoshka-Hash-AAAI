"""MixedTrainDataModule: size-weighted sampling + delegation, with lightweight
fake sub-modules (no BEIR download)."""

from __future__ import annotations

import random
from pathlib import Path

from mhr.data import (MHRDataModule, MixedTrainDataModule, load_teacher_hard_negatives)


class _FakeSub:
    def __init__(self, name: str, n_train: int) -> None:
        self.dataset = name
        self.train_qids = list(range(n_train))
        self.rng = random.Random(0)
        self.reranker: object | None = None
        self.reranker_backend = ""
        self.reranker_batch_size = 32
        self.query_prefix = "q: "
        self.doc_prefix = "d: "
        self.refreshed: list[int] = []
        self.ensured = 0

    def get_train_batch(self, batch_size: int) -> str:
        return f"{self.dataset}:batch{batch_size}"

    def get_train_batch_with_texts(self, _batch_size: int) -> tuple:
        return (f"{self.dataset}:batch", ["q"], ["p"], ["n"])

    def maybe_refresh_hard_neg_cache(self, epoch: int) -> None:
        self.refreshed.append(epoch)

    def _ensure_reranker(self) -> None:
        self.ensured += 1
        self.reranker = object()
        self.reranker_backend = "cross_encoder"


def test_mix_samples_proportional_to_train_size() -> None:
    subs = [_FakeSub("big", 800), _FakeSub("small", 200)]
    mix = MixedTrainDataModule(subs, seed=0)  # type: ignore[arg-type]
    counts = {"big": 0, "small": 0}
    for _ in range(4000):
        counts[mix.get_train_batch(8).split(":")[0]] += 1
    # ~80/20 split; allow slack for sampling noise.
    assert 0.74 < counts["big"] / 4000 < 0.86


def test_mix_reseed_cascades_and_is_deterministic() -> None:
    def seq() -> list[str]:
        subs = [_FakeSub("a", 100), _FakeSub("b", 100)]
        mix = MixedTrainDataModule(subs, seed=0)  # type: ignore[arg-type]
        mix.reseed(123)
        return [mix.get_train_batch(1).split(":")[0] for _ in range(20)]

    assert seq() == seq()  # reseed makes the stream reproducible


def test_mix_shares_one_reranker_across_submodules() -> None:
    subs = [_FakeSub("a", 10), _FakeSub("b", 10), _FakeSub("c", 10)]
    mix = MixedTrainDataModule(subs, seed=0)  # type: ignore[arg-type]
    mix._ensure_reranker()
    assert subs[0].ensured == 1  # loaded once
    assert subs[1].ensured == 0 and subs[2].ensured == 0  # others got it shared
    assert subs[1].reranker is subs[0].reranker is mix.reranker
    assert subs[2].reranker_backend == "cross_encoder"


def test_mix_refreshes_all_submodule_caches() -> None:
    subs = [_FakeSub("a", 10), _FakeSub("b", 10)]
    mix = MixedTrainDataModule(subs, seed=0)  # type: ignore[arg-type]
    mix.maybe_refresh_hard_neg_cache(4)
    assert subs[0].refreshed == [4] and subs[1].refreshed == [4]


def test_mix_requires_submodules() -> None:
    import pytest

    with pytest.raises(ValueError, match="at least one"):
        MixedTrainDataModule([], seed=0)


def test_load_teacher_hard_negatives(tmp_path: Path) -> None:
    path = tmp_path / "teacher.jsonl"
    path.write_text(
        '{"_meta":{"start_rank":10}}\n'
        '{"qid":"q1","doc_ids":["d2","d3","d2"],"scores":[0.8,0.7,0.8]}\n',
        encoding="utf-8",
    )
    metadata, candidates = load_teacher_hard_negatives(path)
    assert metadata == {"start_rank": 10}
    assert candidates == {"q1": ["d2", "d3"]}


def test_global_teacher_pool_keeps_head_samples_tail_and_deduplicates() -> None:
    data = MHRDataModule.__new__(MHRDataModule)
    data._teacher_hard_negatives = {
        "q1": ["shared", "q1-head", "q1-tail-a", "q1-tail-b"],
        "q2": ["shared", "q2-head", "q2-tail-a", "q2-tail-b"],
    }
    data.doc_texts = {
        did: did for ranked in data._teacher_hard_negatives.values() for did in ranked
    }
    data.rng = random.Random(0)

    selected = data._select_teacher_candidate_ids(
        ["q1", "q2"], candidates_per_query=3, head_docs=2
    )

    assert selected[:2] == ["shared", "q1-head"]
    assert "q2-head" in selected
    assert selected.count("shared") == 1
    assert len(selected) == 5
