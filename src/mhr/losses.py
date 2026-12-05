"""Matryoshka hash losses.

The same objective is applied to every nested prefix of the code and summed with
per-width weights. Hash similarities are normalised by prefix length, so a prefix
slice behaves like a shorter code.
"""

from __future__ import annotations

import torch
from torch import Tensor

def softplus_binary_ranking(
    q_h: Tensor, d_pos_h: Tensor, d_neg_h: Tensor, bin_temperature: float = 0.1,
    neg_mask: Tensor | None = None,
) -> Tensor:
    """Listwise softplus margin loss in the bit-normalised hash space.

    ``d_neg_h`` may carry one negative per query (shape ``[B, L]``) or N
    negatives per query (shape ``[B, N, L]``). The N>1 case applies a
    logsumexp over negatives, equivalent to softplus(margin) in the N==1
    case but differentiable across all negatives in the listwise case.

    When ``neg_mask`` (shape ``[B, N]``, True = keep) is given, masked
    negatives (e.g. cross-encoder-flagged false negatives) are excluded
    from the logsumexp; queries whose negatives are all masked contribute
    no loss.
    """
    if bin_temperature <= 0:
        raise ValueError("bin_temperature must be > 0.")
    pos = torch.sum(q_h * d_pos_h, dim=-1) / q_h.shape[-1]  # (B,)
    if d_neg_h.dim() == 3:
        # (B, N, L) — neg_per_query = (q . n_i) / L → logsumexp over N
        neg_scores = torch.einsum("bl,bnl->bn", q_h, d_neg_h) / q_h.shape[-1]
        if neg_mask is not None:
            neg_scores = neg_scores.masked_fill(~neg_mask, float("-inf"))
        worst_neg = torch.logsumexp(neg_scores / bin_temperature, dim=1) * bin_temperature
        valid_q = torch.isfinite(worst_neg)
        if not bool(valid_q.any()):
            return torch.zeros((), device=q_h.device)
        return torch.nn.functional.softplus(
            (worst_neg[valid_q] - pos[valid_q]) / bin_temperature
        ).mean()
    neg = torch.sum(q_h * d_neg_h, dim=-1) / q_h.shape[-1]  # (B,)
    return torch.nn.functional.softplus((neg - pos) / bin_temperature).mean()


def hash_ranking_distillation(
    q_f: Tensor,
    d_all_f: Tensor,
    q_h: Tensor,
    d_all_h: Tensor,
    temperature: float = 0.05,
) -> Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0.")
    teacher_scores = torch.matmul(q_f.detach(), d_all_f.detach().T) / temperature
    teacher_probs = torch.nn.functional.softmax(teacher_scores, dim=-1)
    student_scores = torch.matmul(q_h, d_all_h.T) / (q_h.shape[-1] * temperature)
    student_log_probs = torch.nn.functional.log_softmax(student_scores, dim=-1)
    return torch.nn.functional.kl_div(student_log_probs, teacher_probs, reduction="batchmean")


def balance_loss(codes: Tensor) -> Tensor:
    """Bit-balance: each bit dimension's batch mean should be ~0 (bits are
    used ~equally across the batch; avoids all-ones/starved bits)."""
    return torch.mean(torch.mean(codes, dim=0) ** 2)


def gor_loss(codes: Tensor) -> Tensor:
    """Global Orthogonal Regularizer / spread-out loss: mean squared cosine
    similarity between *distinct* L2-normalised codes in the batch.

    Drives non-matching items toward orthogonality (uniform spread on the
    unit sphere) so that ``sign()`` binarisation loses less — the geometry-
    first quantisation-robustness prior from jina-embeddings-v5 (Eq. 3),
    itself the "spread-out" descriptor idea (Zhang et al. 2017).
    """
    b = codes.shape[0]
    if b < 2:
        return torch.zeros((), device=codes.device)
    x = torch.nn.functional.normalize(codes, p=2, dim=-1)
    sim = x @ x.T
    # mean over off-diagonal of sim^2 (diagonal is b ones, since each self-cos=1)
    off_diag_sq_sum = (sim**2).sum() - float(b)
    return off_diag_sq_sum / (b * (b - 1))


def resolve_granularity_weights(granularities: list[int], weights: list[float]) -> list[float]:
    """Per-granularity weights, normalised to mean 1 so the matryoshka sum
    has the same scale as a single-granularity loss regardless of how many
    granularities are trained. Empty ``weights`` means uniform (MRL default).
    """
    if not weights:
        return [1.0] * len(granularities)
    if len(weights) != len(granularities):
        raise ValueError(f"Expected {len(granularities)} granularity weights, got {len(weights)}.")
    total = sum(weights)
    if total <= 0:
        raise ValueError("granularity weights must not sum to 0.")
    scale = len(weights) / total
    return [w * scale for w in weights]


def ste_sign(x: Tensor) -> Tensor:
    """Straight-through sign: forward = hard sign (``0 -> +1``, matching
    ``hard_hash_from_logits``), backward = identity. Used to binarize the doc
    side of the ranking loss so a binarized doc code still carries gradient
    back to its soft code."""
    hard = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (hard - x).detach()


def matryoshka_binary_ranking(
    q_h: Tensor,
    p_h: Tensor,
    n_h_per_query: Tensor,
    granularities: list[int],
    weights: list[float],
    bin_temperature: float = 0.1,
    neg_mask: Tensor | None = None,
    asymmetric: bool = False,
) -> tuple[Tensor, dict[int, float]]:
    """Weighted mean over granularities of the listwise softplus binary
    ranking loss on bit-prefixes. Returns the loss and a detached
    per-granularity breakdown for logging.

    When ``neg_mask`` (shape ``[B, N]``) is given and there is more than one
    negative per query, false-negative-masked ranking is used per granularity.

    Asymmetric (``asymmetric=True``): the DOC side (positives and negatives) is
    binarized via a straight-through ``sign`` while the query stays soft, so the
    loss scores ``q_h · sign(doc)`` — exactly how docs are scored at deploy
    (1-bit database, continuous query). This trains the codes to binarize
    *gracefully* on the doc side (train/deploy match) rather than only optimizing
    the fully-soft ranking. The query is left soft (bounded) for stability.
    """
    mask = neg_mask if (neg_mask is not None and n_h_per_query.dim() == 3) else None
    per_granularity: dict[int, float] = {}
    total = torch.zeros((), device=q_h.device)
    for bits, weight in zip(granularities, weights, strict=True):
        p_slice = p_h[..., :bits]
        n_slice = n_h_per_query[..., :bits]
        if asymmetric:
            p_slice = ste_sign(p_slice)
            n_slice = ste_sign(n_slice)
        term = softplus_binary_ranking(
            q_h[..., :bits], p_slice, n_slice, bin_temperature=bin_temperature, neg_mask=mask
        )
        per_granularity[bits] = float(term.detach().cpu())
        total = total + weight * term
    return total / len(granularities), per_granularity


def matryoshka_ce_distillation(
    q_h: Tensor,
    cand_h: Tensor,
    ce_logits: Tensor,
    granularities: list[int],
    weights: list[float],
    temperature: float = 1.0,
) -> tuple[Tensor, dict[int, float]]:
    """Weighted mean over granularities of listwise KL distillation from a
    cross-encoder teacher into each prefix's hash ranking.

    ``cand_h`` is ``[B, C, L]`` — each query's candidate soft codes (column 0
    is the positive, the rest its sampled negatives). ``ce_logits`` is
    ``[B, C]`` cross-encoder scores for those (query, candidate) pairs. The
    teacher distribution (softmax over candidates) is shared across
    granularities; the student matches it via KL at each prefix.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0.")
    teacher_probs = torch.softmax(ce_logits.detach() / temperature, dim=1)
    per_granularity: dict[int, float] = {}
    total = torch.zeros((), device=q_h.device)
    for bits, weight in zip(granularities, weights, strict=True):
        student_scores = torch.einsum("bd,bcd->bc", q_h[..., :bits], cand_h[..., :bits]) / (
            bits * temperature
        )
        student_logprobs = torch.log_softmax(student_scores, dim=1)
        term = torch.nn.functional.kl_div(student_logprobs, teacher_probs, reduction="batchmean")
        per_granularity[bits] = float(term.detach().cpu())
        total = total + weight * term
    return total / len(granularities), per_granularity


def matryoshka_hash_rank_distillation(
    q_f_teacher: Tensor,
    d_all_f_teacher: Tensor,
    q_h: Tensor,
    d_all_h: Tensor,
    granularities: list[int],
    weights: list[float],
    temperature: float = 0.05,
    asymmetric: bool = False,
) -> tuple[Tensor, dict[int, float]]:
    """Weighted mean over granularities of KL distillation from the frozen
    reference encoder's float ranking into each prefix's hash ranking. The
    teacher distribution is computed once and shared by all granularities.
    With asymmetric mode, document codes are hard-signed in the forward pass
    with a straight-through backward, matching deployment scoring.
    """
    per_granularity: dict[int, float] = {}
    total = torch.zeros((), device=q_h.device)
    for bits, weight in zip(granularities, weights, strict=True):
        docs = d_all_h[..., :bits]
        if asymmetric:
            docs = ste_sign(docs)
        term = hash_ranking_distillation(
            q_f_teacher,
            d_all_f_teacher,
            q_h[..., :bits],
            docs,
            temperature=temperature,
        )
        per_granularity[bits] = float(term.detach().cpu())
        total = total + weight * term
    return total / len(granularities), per_granularity


def matryoshka_source_code_rank_distillation(
    q_source_logits: Tensor,
    d_source_logits: Tensor,
    q_adapted_logits: Tensor,
    d_adapted_logits: Tensor,
    granularities: list[int],
    weights: list[float],
    temperature: float = 0.1,
    active_granularities: set[int] | None = None,
) -> tuple[Tensor, dict[int, float]]:
    """Distill a frozen full-width binary-code ranking into adapted prefixes.

    The teacher and student both use the deployed asymmetric score: continuous
    query logits against hard-signed document logits. The teacher distribution
    is computed once at the full source width; every adapted prefix, including
    the full-width endpoint, matches it. With a zero-initialized residual
    adaptor, the full-width term is exactly zero before the first update.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if len(granularities) != len(weights) or not granularities:
        raise ValueError("granularities and weights must be non-empty and aligned")
    if active_granularities is not None:
        unknown = active_granularities - set(granularities)
        if unknown:
            raise ValueError(
                f"active_granularities contains unknown widths: {sorted(unknown)}"
            )
    full_bits = q_source_logits.shape[-1]
    if (
        d_source_logits.shape[-1] != full_bits
        or q_adapted_logits.shape[-1] != full_bits
        or d_adapted_logits.shape[-1] != full_bits
    ):
        raise ValueError("source and adapted code widths must match")
    if granularities[-1] != full_bits:
        raise ValueError("largest granularity must equal the source code width")

    with torch.no_grad():
        source_docs = torch.where(
            d_source_logits >= 0,
            torch.ones_like(d_source_logits),
            -torch.ones_like(d_source_logits),
        )
        source_scores = torch.einsum("bd,nd->bn", q_source_logits, source_docs) / (
            full_bits * temperature
        )
        source_probs = torch.softmax(source_scores, dim=1)

    per_granularity: dict[int, float] = {}
    total = torch.zeros((), device=q_adapted_logits.device)
    for bits, weight in zip(granularities, weights, strict=True):
        if active_granularities is not None and bits not in active_granularities:
            continue
        adapted_docs = ste_sign(d_adapted_logits[..., :bits])
        adapted_scores = torch.einsum("bd,nd->bn", q_adapted_logits[..., :bits], adapted_docs) / (
            bits * temperature
        )
        term = torch.nn.functional.kl_div(
            torch.log_softmax(adapted_scores, dim=1),
            source_probs,
            reduction="batchmean",
        )
        per_granularity[bits] = float(term.detach().cpu())
        total = total + weight * term
    # Keep the full-grid denominator even when an ablation masks widths. This
    # removes only the selected terms instead of amplifying the survivors.
    return total / len(granularities), per_granularity


def matryoshka_gor(
    q_h: Tensor,
    p_h: Tensor,
    granularities: list[int],
    weights: list[float],
) -> tuple[Tensor, dict[int, float]]:
    """Weighted mean over granularities of the GOR spread-out loss applied
    to each bit-prefix of the query and positive-document soft codes.

    Per-granularity (not on the full code) is the key choice: plain GOR wants
    *uniform* use of all dimensions, which fights matryoshka's *front-loading*.
    Applied to each prefix ``[:m]`` independently, it spreads codes uniformly
    *within* every prefix while preserving the nesting *across* prefixes.
    """
    per_granularity: dict[int, float] = {}
    total = torch.zeros((), device=q_h.device)
    for bits, weight in zip(granularities, weights, strict=True):
        term = 0.5 * (gor_loss(q_h[..., :bits]) + gor_loss(p_h[..., :bits]))
        per_granularity[bits] = float(term.detach().cpu())
        total = total + weight * term
    return total / len(granularities), per_granularity
