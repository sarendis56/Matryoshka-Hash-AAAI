from __future__ import annotations

import faiss  # type: ignore[import-untyped]
import numpy as np
import torch

from mhr.jpq import (JPQConfig, build_balanced_jpq_hierarchy, coarsen_nested_codes, initialize_nested_centroids, jpq_storage_bytes, jpq_weighted_pairwise_loss, permute_leaf_centroids, remap_pq_codes, reconstruct_pq_codes)


def test_reconstruct_pq_codes() -> None:
    centroids = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 2.0]],
            [[3.0, 4.0], [5.0, 6.0]],
        ]
    )
    codes = torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8)
    actual = reconstruct_pq_codes(codes, centroids)
    expected = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 6.0]])
    torch.testing.assert_close(actual, expected)


def test_pairwise_loss_rewards_positive_above_negative() -> None:
    centroids = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    codes = torch.tensor([[0], [1]], dtype=torch.uint8)
    neighbors = torch.tensor([[0, 1]])
    positives = [[0]]
    good = jpq_weighted_pairwise_loss(
        torch.tensor([[2.0, 0.0]]), neighbors, positives, codes, centroids, lambda_cut=2
    )
    bad = jpq_weighted_pairwise_loss(
        torch.tensor([[-2.0, 0.0]]), neighbors, positives, codes, centroids, lambda_cut=2
    )
    assert good.loss < bad.loss
    assert good.mrr_at_10 == 1.0


def test_pairwise_loss_appends_missing_positive() -> None:
    centroids = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
    codes = torch.tensor([[0], [1]], dtype=torch.uint8)
    result = jpq_weighted_pairwise_loss(
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[1]]),
        [[0]],
        codes,
        centroids,
        lambda_cut=2,
    )
    assert torch.isfinite(result.loss)
    assert result.valid_queries == 1


def test_storage_includes_metadata() -> None:
    storage = jpq_storage_bytes(num_documents=1_000, dimension=768, subquantizers=32)
    assert storage["code_payload_bytes_per_doc"] == 32
    assert storage["logical_bytes_per_doc"] > 40  # codes + 8-byte row id + shared metadata


def test_default_config_is_matching_32_bytes() -> None:
    cfg = JPQConfig()
    assert cfg.quantizer.subquantizers == 32
    assert cfg.quantizer.bits_per_code == 8
    assert cfg.model.encoder_tuning == "full"
    assert cfg.eval.datasets[-1] == "climate-fever"


def test_jpq_config_accepts_lora_tuning() -> None:
    cfg = JPQConfig.model_validate(
        {
            "model": {
                "encoder_tuning": "lora",
                "lora_r": 16,
                "lora_alpha": 16,
                "lora_target_modules": "all-linear",
            }
        }
    )
    assert cfg.model.encoder_tuning == "lora"
    assert cfg.model.lora_r == 16


def test_nested_config_normalizes_joint_loss_weights() -> None:
    cfg = JPQConfig.model_validate(
        {
            "nested": {
                "enabled": True,
                "source_output_dir": "prepared",
                "bits_per_subquantizer": [2, 4, 8],
                "loss_weights": [2, 3, 5],
            }
        }
    )
    assert cfg.nested.bits_per_subquantizer == [2, 4, 8]
    assert cfg.nested.loss_weights == [0.2, 0.3, 0.5]


def test_hierarchical_leaf_permutation_preserves_full_scores() -> None:
    rng = np.random.default_rng(7)
    assignment = rng.normal(size=(2, 256, 3)).astype(np.float32)
    old_to_new_np = build_balanced_jpq_hierarchy(assignment, seed=11)
    for mapping in old_to_new_np:
        np.testing.assert_array_equal(np.sort(mapping), np.arange(256))
        assert len(np.unique(mapping >> 6)) == 4
        assert len(np.unique(mapping >> 4)) == 16

    old_to_new = torch.from_numpy(old_to_new_np.astype(np.int64))
    old_codes = torch.from_numpy(rng.integers(0, 256, size=(9, 2), dtype=np.uint8))
    old_centroids = torch.from_numpy(rng.normal(size=(2, 256, 3)).astype(np.float32))
    new_codes = remap_pq_codes(old_codes, old_to_new)
    new_centroids = permute_leaf_centroids(old_centroids, old_to_new)
    torch.testing.assert_close(
        reconstruct_pq_codes(old_codes, old_centroids),
        reconstruct_pq_codes(new_codes, new_centroids),
    )


def test_nested_parent_initialization_and_codes_cover_full_dimension() -> None:
    leaf = torch.arange(2 * 256 * 3, dtype=torch.float32).reshape(2, 256, 3)
    codes = torch.tensor([[0, 255], [1, 254], [2, 253]], dtype=torch.uint8)
    levels = initialize_nested_centroids(leaf, codes, [2, 4, 8])
    assert levels[2].shape == (2, 4, 3)
    assert levels[4].shape == (2, 16, 3)
    assert levels[8].shape == (2, 256, 3)
    assert coarsen_nested_codes(codes, 2).tolist() == [[0, 3], [0, 3], [0, 3]]
    assert coarsen_nested_codes(codes, 4).tolist() == [[0, 15], [0, 15], [0, 15]]
    assert reconstruct_pq_codes(coarsen_nested_codes(codes, 2), levels[2]).shape == (
        3,
        6,
    )


def test_faiss_keeps_assignments_when_scoring_centroids_change() -> None:
    dimension, subquantizers, ksub = 4, 2, 256
    assignment = np.full((subquantizers, ksub, 2), 100.0, dtype=np.float32)
    assignment[:, 0] = 0.0
    assignment[:, 1] = 1.0
    index = faiss.IndexPQ(dimension, subquantizers, 8, faiss.METRIC_INNER_PRODUCT)
    faiss.copy_array_to_vector(assignment.ravel(), index.pq.centroids)
    index.is_trained = True
    index.add(np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32))
    codes_before = faiss.vector_to_array(index.codes).copy()

    scoring = assignment.copy()
    scoring[:, 0] = -1.0
    scoring[:, 1] = 2.0
    faiss.copy_array_to_vector(scoring.ravel(), index.pq.centroids)
    index.pq.sync_transposed_centroids()
    _scores, result = index.search(np.ones((1, dimension), dtype=np.float32), 2)

    np.testing.assert_array_equal(faiss.vector_to_array(index.codes), codes_before)
    assert result.tolist() == [[1, 0]]
