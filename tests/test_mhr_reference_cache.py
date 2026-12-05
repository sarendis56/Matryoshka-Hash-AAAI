from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch

from mhr.reference_cache import (load_embedding_rows, load_reference_floats, reference_cache_key, reference_cache_path, rows_for_ids, save_embedding_rows, save_reference_floats, shared_document_cache_dataset, sibling_document_dataset)
from mhr.trainer import (MHRTrainer)


def _key(**overrides: str | int) -> dict[str, str | int]:
    base: dict[str, str | int] = {
        "encoder_name": "intfloat/e5-base-v2",
        "dataset": "scifact",
        "split": "test",
        "side": "doc",
        "prefix": "passage: ",
        "max_length": 512,
        "pooling": "mean",
        "similarity": "cosine",
        "autocast_dtype": "bf16",
    }
    base.update(overrides)
    return reference_cache_key(**base)  # type: ignore[arg-type]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    key = _key()
    path = reference_cache_path(tmp_path, key)
    ids = ["d1", "d2", "d3"]
    floats = torch.randn(3, 8)
    save_reference_floats(path, key, ids, floats)
    loaded = load_reference_floats(path, key)
    assert loaded is not None
    loaded_ids, loaded_floats = loaded
    assert loaded_ids == ids
    assert torch.equal(loaded_floats, floats)
    assert not list(tmp_path.glob("*.tmp*")), "atomic write must not leave tmp files"


def test_embedding_rows_preserve_int8(tmp_path: Path) -> None:
    key = _key(side="doc-hard")
    path = reference_cache_path(tmp_path, key)
    values = torch.tensor([[1, -1], [-1, 1]], dtype=torch.int8)
    save_embedding_rows(path, key, ["d1", "d2"], values)
    loaded = load_embedding_rows(path, key)
    assert loaded is not None
    assert loaded[0] == ["d1", "d2"]
    assert torch.equal(loaded[1], values)


def test_fever_document_cache_pair() -> None:
    assert shared_document_cache_dataset("fever") == "fever-climate-fever"
    assert shared_document_cache_dataset("climate-fever") == "fever-climate-fever"
    assert sibling_document_dataset("fever") == "climate-fever"
    assert sibling_document_dataset("climate-fever") == "fever"
    assert shared_document_cache_dataset("nq") is None
    assert sibling_document_dataset("nq") is None


class _CacheModel:
    encoder = SimpleNamespace(config=SimpleNamespace(hidden_size=2))

    def __init__(self) -> None:
        self.rows_encoded = 0

    def encode_with_binary_logits(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del attention_mask
        self.rows_encoded += input_ids.shape[0]
        values = input_ids[:, 0].float()
        embeddings = torch.stack([values, values + 1], dim=1)
        logits = torch.stack([values - 1.5, 1.5 - values], dim=1)
        return embeddings, logits, embeddings

    @staticmethod
    def hard_hash_from_logits(logits: torch.Tensor) -> torch.Tensor:
        return torch.where(logits >= 0, 1.0, -1.0)


def _shared_cache_trainer(tmp_path: Path, checkpoint: Path, dataset: str) -> Any:
    trainer = cast(Any, MHRTrainer.__new__(MHRTrainer))
    trainer.cfg = SimpleNamespace(
        data=SimpleNamespace(dataset=dataset),
        eval=SimpleNamespace(reference_float_cache_dir=str(tmp_path)),
        model=SimpleNamespace(code_bits=2),
    )
    trainer.loaded_checkpoint_path = str(checkpoint)
    trainer.device = torch.device("cpu")
    trainer.verbose = False
    trainer.model = _CacheModel()
    trainer.reference_rows_encoded = 0
    trainer._eval_autocast = nullcontext
    trainer._flush_eval_allocator = lambda _batch: None

    def reference_float(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        del attention_mask
        trainer.reference_rows_encoded += input_ids.shape[0]
        values = input_ids[:, 0].float()
        return torch.stack([values + 100, values + 200], dim=1)

    trainer._reference_float = reference_float
    return trainer


def _batch(ids: list[str], values: list[int]) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    input_ids = torch.tensor(values).unsqueeze(1)
    return ids, input_ids, torch.ones_like(input_ids)


def test_fever_and_climate_share_document_embeddings(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"model")
    fever_key = _key(dataset="fever")
    fever_path = reference_cache_path(tmp_path, fever_key)
    fever = _shared_cache_trainer(tmp_path, checkpoint, "fever")
    fever._encode_shared_fever_documents(
        batches=iter([_batch(["a", "b", "fever-only"], [1, 2, 3])]),
        num_batches=1,
        reference_rows=None,
        reference_cache_key_value=fever_key,
        reference_cache_path_value=fever_path,
        verbose_every=1,
    )
    assert fever.model.rows_encoded == 3
    assert fever.reference_rows_encoded == 3

    climate_key = _key(dataset="climate-fever")
    climate = _shared_cache_trainer(tmp_path, checkpoint, "climate-fever")
    climate._encode_shared_fever_documents(
        batches=iter([_batch(["b", "a", "climate-only"], [2, 1, 4])]),
        num_batches=1,
        reference_rows=load_reference_floats(fever_path, fever_key),
        reference_cache_key_value=climate_key,
        reference_cache_path_value=reference_cache_path(tmp_path, climate_key),
        verbose_every=1,
    )
    assert climate.model.rows_encoded == 1
    assert climate.reference_rows_encoded == 1

    fever_again = _shared_cache_trainer(tmp_path, checkpoint, "fever")
    ids, floats, hashes = fever_again._encode_shared_fever_documents(
        batches=iter([_batch(["a", "b", "fever-only"], [1, 2, 3])]),
        num_batches=1,
        reference_rows=load_reference_floats(fever_path, fever_key),
        reference_cache_key_value=fever_key,
        reference_cache_path_value=fever_path,
        verbose_every=1,
    )
    assert ids == ["a", "b", "fever-only"]
    assert floats.tolist() == [[101, 201], [102, 202], [103, 203]]
    assert hashes.tolist() == [[-1, 1], [1, -1], [1, -1]]
    assert fever_again.model.rows_encoded == 0


def test_load_missing_returns_none(tmp_path: Path) -> None:
    key = _key()
    assert load_reference_floats(reference_cache_path(tmp_path, key), key) is None


def test_key_mismatch_returns_none(tmp_path: Path) -> None:
    key = _key()
    path = reference_cache_path(tmp_path, key)
    save_reference_floats(path, key, ["d1"], torch.zeros(1, 4))
    other = _key(autocast_dtype="fp32")
    assert load_reference_floats(path, other) is None


def test_different_keys_get_different_paths(tmp_path: Path) -> None:
    assert reference_cache_path(tmp_path, _key()) != reference_cache_path(
        tmp_path, _key(max_length=48)
    )
    assert reference_cache_path(tmp_path, _key()) != reference_cache_path(
        tmp_path, _key(side="query")
    )


def test_rows_for_ids_reorders() -> None:
    cached_ids = ["a", "b", "c"]
    floats = torch.tensor([[1.0], [2.0], [3.0]])
    out = rows_for_ids(cached_ids, floats, ["c", "a", "b"])
    assert out is not None
    assert out.flatten().tolist() == [3.0, 1.0, 2.0]


def test_rows_for_ids_missing_id_returns_none() -> None:
    out = rows_for_ids(["a", "b"], torch.zeros(2, 1), ["a", "z"])
    assert out is None


def test_corrupt_entry_returns_none(tmp_path: Path) -> None:
    key = _key()
    path = reference_cache_path(tmp_path, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not an npz file")
    assert load_reference_floats(path, key) is None
