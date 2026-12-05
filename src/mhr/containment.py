"""Top-k and exact-float containment utilities for large-corpus MHR evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from mhr.base.topk import deterministic_topk

DEFAULT_CONTAINMENT_K: tuple[int, ...] = (10, 20, 50, 100, 200, 500, 1000, 2000)
DEFAULT_CONTAINMENT_TARGETS: tuple[float, ...] = (0.8, 0.9, 0.95)


def blockwise_topk(
    queries: Tensor,
    documents: Tensor,
    k: int,
    *,
    query_chunk_size: int = 64,
    document_chunk_size: int = 131_072,
) -> tuple[Tensor, Tensor]:
    """Return exact inner-product top-k without materializing the full score matrix."""
    if queries.ndim != 2 or documents.ndim != 2:
        raise ValueError("queries and documents must be rank-2 tensors")
    if queries.shape[1] != documents.shape[1]:
        raise ValueError("query and document dimensions must match")
    if k <= 0:
        raise ValueError("k must be positive")
    if query_chunk_size <= 0 or document_chunk_size <= 0:
        raise ValueError("chunk sizes must be positive")
    k_eff = min(k, documents.shape[0])
    if k_eff == 0:
        raise ValueError("documents must be non-empty")

    all_values: list[Tensor] = []
    all_indices: list[Tensor] = []
    for q_start in range(0, queries.shape[0], query_chunk_size):
        q = queries[q_start : q_start + query_chunk_size]
        best_values = torch.empty((q.shape[0], 0), dtype=q.dtype, device=q.device)
        best_indices = torch.empty((q.shape[0], 0), dtype=torch.long, device=q.device)
        for d_start in range(0, documents.shape[0], document_chunk_size):
            d = documents[d_start : d_start + document_chunk_size]
            scores = q @ d.T
            local_k = min(k_eff, d.shape[0])
            local_values, local_indices = deterministic_topk(scores, local_k)
            local_indices = local_indices + d_start
            merged_values = torch.cat([best_values, local_values], dim=1)
            merged_indices = torch.cat([best_indices, local_indices], dim=1)
            keep = min(k_eff, merged_values.shape[1])
            positions = torch.argsort(
                merged_values, dim=1, descending=True, stable=True
            )[:, :keep]
            best_values = merged_values.gather(1, positions)
            best_indices = merged_indices.gather(1, positions)
        all_values.append(best_values)
        all_indices.append(best_indices)
    return torch.cat(all_values, dim=0), torch.cat(all_indices, dim=0)


def exact_containment_curve(
    signal_topk: Tensor,
    reference_topn: Tensor,
    *,
    query_chunk_size: int = 512,
) -> Tensor:
    """Mean exact-reference containment at every shortlist depth from 1..K.

    ``signal_topk`` is ordered best-to-worst with shape ``[Q, K]`` and
    ``reference_topn`` contains the exact-float reference set ``[Q, N]``.
    The returned tensor has shape ``[K]`` and entry ``k-1`` equals
    ``mean_q |signal_topk[q, :k] intersect reference_topn[q]| / N``.
    """
    if signal_topk.ndim != 2 or reference_topn.ndim != 2:
        raise ValueError("rankings must be rank-2 tensors")
    if signal_topk.shape[0] != reference_topn.shape[0]:
        raise ValueError("signal and reference query counts must match")
    if signal_topk.shape[0] == 0 or reference_topn.shape[1] == 0:
        raise ValueError("rankings must be non-empty")
    if query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be positive")

    k = signal_topk.shape[1]
    cumulative_sum = torch.zeros(k, dtype=torch.float64, device=signal_topk.device)
    for start in range(0, signal_topk.shape[0], query_chunk_size):
        signal = signal_topk[start : start + query_chunk_size]
        reference = reference_topn[start : start + query_chunk_size]
        hits = (signal.unsqueeze(-1) == reference.unsqueeze(1)).any(dim=-1)
        cumulative_sum += hits.cumsum(dim=1).sum(dim=0, dtype=torch.float64)
    denominator = float(signal_topk.shape[0] * reference_topn.shape[1])
    return cumulative_sum / denominator


def summarize_containment(
    full_curve: Tensor,
    *,
    sampled_k: Sequence[int],
    targets: Sequence[float] = (0.8, 0.9, 0.95),
) -> dict[str, object]:
    """Serialize sampled curve points and exact first-rank target crossings."""
    if full_curve.ndim != 1 or full_curve.numel() == 0:
        raise ValueError("full_curve must be a non-empty rank-1 tensor")
    curve = full_curve.detach().cpu()
    sampled: dict[str, float] = {}
    for k in sampled_k:
        if k <= 0:
            raise ValueError("sampled K values must be positive")
        if k <= curve.numel():
            sampled[str(k)] = round(float(curve[k - 1]), 6)

    k_at: dict[str, int | None] = {}
    status: dict[str, str] = {}
    for target in targets:
        if not 0.0 < target <= 1.0:
            raise ValueError("containment targets must be in (0, 1]")
        crossing = torch.nonzero(curve >= target, as_tuple=False)
        key = f"{target:.2f}"
        if crossing.numel() == 0:
            k_at[key] = None
            status[key] = "not_reached_within_kmax"
        else:
            k_at[key] = int(crossing[0, 0]) + 1
            status[key] = "reached"
    return {
        "sampled_curve": sampled,
        "k_at_containment": k_at,
        "target_status": status,
        "k_max": int(curve.numel()),
    }


def summarize_ranking_containment(
    signal_topk: Tensor,
    reference_topn: Tensor,
    *,
    sampled_k: Sequence[int] = DEFAULT_CONTAINMENT_K,
    targets: Sequence[float] = DEFAULT_CONTAINMENT_TARGETS,
) -> dict[str, object]:
    """Compute and serialize shortlist containment under the shared protocol."""
    return summarize_containment(
        exact_containment_curve(signal_topk, reference_topn),
        sampled_k=sampled_k,
        targets=targets,
    )
