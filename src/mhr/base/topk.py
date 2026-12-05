from __future__ import annotations

import torch
from torch import Tensor


def deterministic_topk(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Return score-descending, index-ascending top-k without changing scores.

    ``torch.topk`` supplies the fast initial selection.  When equal scores
    straddle the kth boundary, replace its arbitrary tied subset with the
    lowest column indices.  Only the selected k entries are then stably
    ordered, avoiding a full sort of every score in the row.
    """
    if k <= 0 or k > scores.shape[1]:
        raise ValueError(f"k must be in [1, {scores.shape[1]}], got {k}")

    values, indices = torch.topk(scores, k=k, dim=1)
    cutoffs = values[:, -1]
    selected_at_cutoff = (values == cutoffs[:, None]).sum(dim=1)
    total_at_cutoff = (scores == cutoffs[:, None]).sum(dim=1)
    ambiguous_rows = torch.nonzero(
        total_at_cutoff > selected_at_cutoff, as_tuple=False
    ).flatten()

    for row_idx in ambiguous_rows.tolist():
        row = scores[row_idx]
        cutoff = cutoffs[row_idx]
        strict_indices = torch.nonzero(row > cutoff, as_tuple=False).flatten()
        needed_ties = max(0, k - int(strict_indices.numel()))
        tied_indices = torch.nonzero(row == cutoff, as_tuple=False).flatten()
        indices[row_idx] = torch.cat(
            [strict_indices, tied_indices[:needed_ties]], dim=0
        )

    # Canonicalise all selected rows. Sorting indices first means the stable
    # score sort breaks every remaining tie toward the lower document index.
    indices = torch.sort(indices, dim=1).values
    values = scores.gather(1, indices)
    order = torch.argsort(values, dim=1, descending=True, stable=True)
    return values.gather(1, order), indices.gather(1, order)
