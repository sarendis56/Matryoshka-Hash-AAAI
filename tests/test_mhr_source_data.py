from __future__ import annotations

import json

import numpy as np
import pytest

from mhr.source_data import (dataset_dir, iter_corpus, load_source_floats)


def test_load_source_floats_validates_and_normalizes(tmp_path) -> None:
    path = tmp_path / "source.npy"
    np.save(path, np.arange(12, dtype=np.float64).reshape(3, 4))

    values = load_source_floats(path, expected_rows=3, expected_dimension=4)

    assert values.shape == (3, 4)
    assert values.dtype == np.float32
    assert values.flags.c_contiguous


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.arange(4, dtype=np.float32), "2-D"),
        (np.empty((0, 4), dtype=np.float32), "non-empty"),
        (np.array([[np.nan]], dtype=np.float32), "non-finite"),
    ],
)
def test_load_source_floats_rejects_invalid_arrays(tmp_path, values, message) -> None:
    path = tmp_path / "invalid.npy"
    np.save(path, values)

    with pytest.raises(ValueError, match=message):
        load_source_floats(path)


def test_load_source_floats_rejects_wrong_shape(tmp_path) -> None:
    path = tmp_path / "source.npy"
    np.save(path, np.zeros((3, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected 2 source vectors"):
        load_source_floats(path, expected_rows=2)
    with pytest.raises(ValueError, match="Expected source dimension 5"):
        load_source_floats(path, expected_dimension=5)


def test_dataset_dir_and_iter_corpus(tmp_path) -> None:
    root = tmp_path / "beir"
    dataset = root / "toy"
    dataset.mkdir(parents=True)
    corpus = dataset / "corpus.jsonl"
    rows = [
        {"_id": "d1", "title": "Title", "text": "Body"},
        {"_id": 2, "title": "", "text": "Only body"},
    ]
    corpus.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    assert dataset_dir(str(root), "toy") == dataset
    assert list(iter_corpus(corpus)) == [("d1", "Title. Body"), ("2", "Only body")]
