import torch

from mhr.containment import (blockwise_topk, exact_containment_curve, summarize_containment, summarize_ranking_containment)


def test_blockwise_topk_matches_dense() -> None:
    generator = torch.Generator().manual_seed(7)
    queries = torch.randn(7, 5, generator=generator)
    documents = torch.randn(23, 5, generator=generator)

    values, indices = blockwise_topk(
        queries,
        documents,
        6,
        query_chunk_size=3,
        document_chunk_size=8,
    )
    dense_values, dense_indices = torch.topk(queries @ documents.T, k=6, dim=1)

    assert torch.allclose(values, dense_values)
    assert torch.equal(indices, dense_indices)


def test_blockwise_topk_ties_are_invariant_to_document_chunks() -> None:
    queries = torch.ones(2, 8)
    documents = torch.ones(5000, 8)
    expected_indices = torch.arange(100).expand(2, -1)

    for query_chunk_size in (1, 2):
        for document_chunk_size in (1000, 1234, 2500, 5000):
            values, indices = blockwise_topk(
                queries,
                documents,
                100,
                query_chunk_size=query_chunk_size,
                document_chunk_size=document_chunk_size,
            )
            assert torch.equal(indices, expected_indices)
            assert torch.equal(values, torch.full((2, 100), 8.0))


def test_blockwise_topk_resolves_ties_across_document_chunks() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    documents = torch.tensor(
        [
            [3.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [2.0, 0.0],
            [0.0, 0.0],
        ]
    )

    values, indices = blockwise_topk(
        queries,
        documents,
        3,
        query_chunk_size=1,
        document_chunk_size=2,
    )

    assert torch.equal(indices, torch.tensor([[0, 1, 3]]))
    assert torch.equal(values, torch.tensor([[3.0, 2.0, 2.0]]))


def test_exact_containment_curve_and_thresholds() -> None:
    signal = torch.tensor([[9, 1, 8, 2, 7], [4, 6, 5, 3, 2]])
    reference = torch.tensor([[1, 2], [3, 4]])

    curve = exact_containment_curve(signal, reference, query_chunk_size=1)
    summary = summarize_containment(
        curve,
        sampled_k=[1, 2, 3, 4, 5],
        targets=[0.25, 0.5, 0.75, 1.0],
    )

    assert torch.allclose(curve, torch.tensor([0.25, 0.5, 0.5, 1.0, 1.0], dtype=torch.float64))
    assert summary["k_at_containment"] == {
        "0.25": 1,
        "0.50": 2,
        "0.75": 4,
        "1.00": 4,
    }


def test_containment_target_not_reached() -> None:
    signal = torch.tensor([[1, 8, 7]])
    reference = torch.tensor([[1, 2]])

    summary = summarize_containment(
        exact_containment_curve(signal, reference),
        sampled_k=[1, 2, 3],
        targets=[0.5, 0.9],
    )

    assert summary["k_at_containment"] == {"0.50": 1, "0.90": None}
    assert summary["target_status"] == {
        "0.50": "reached",
        "0.90": "not_reached_within_kmax",
    }


def test_shared_ranking_containment_protocol() -> None:
    signal = torch.arange(1, 2001).unsqueeze(0)
    reference = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 100, 2000]])

    summary = summarize_ranking_containment(signal, reference)

    assert summary["sampled_curve"] == {
        "10": 0.8,
        "20": 0.8,
        "50": 0.8,
        "100": 0.9,
        "200": 0.9,
        "500": 0.9,
        "1000": 0.9,
        "2000": 1.0,
    }
    assert summary["k_at_containment"] == {"0.80": 8, "0.90": 100, "0.95": 2000}
