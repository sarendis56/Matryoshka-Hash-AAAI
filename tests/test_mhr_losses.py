import pytest
import torch

from mhr.losses import (hash_ranking_distillation, softplus_binary_ranking)
from mhr.losses import (gor_loss, matryoshka_binary_ranking, matryoshka_ce_distillation, matryoshka_gor, matryoshka_hash_rank_distillation, matryoshka_source_code_rank_distillation, resolve_granularity_weights, ste_sign)


GRANULARITIES = [8, 16, 32]


def test_resolve_granularity_weights_uniform_default() -> None:
    assert resolve_granularity_weights(GRANULARITIES, []) == [1.0, 1.0, 1.0]


def test_resolve_granularity_weights_normalised_to_mean_one() -> None:
    weights = resolve_granularity_weights(GRANULARITIES, [1.0, 2.0, 3.0])
    assert weights == pytest.approx([0.5, 1.0, 1.5])
    assert sum(weights) / len(weights) == pytest.approx(1.0)


def test_resolve_granularity_weights_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="granularity weights"):
        resolve_granularity_weights(GRANULARITIES, [1.0, 2.0])
    with pytest.raises(ValueError, match="sum to 0"):
        resolve_granularity_weights(GRANULARITIES, [0.0, 0.0, 0.0])


def test_matryoshka_binary_ranking_matches_manual_mean() -> None:
    torch.manual_seed(0)
    batch, n_neg, bits = 4, 3, 32
    q = torch.tanh(torch.randn(batch, bits))
    p = torch.tanh(torch.randn(batch, bits))
    n = torch.tanh(torch.randn(batch, n_neg, bits))
    total, per_g = matryoshka_binary_ranking(
        q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], bin_temperature=0.1
    )
    manual_terms = [
        softplus_binary_ranking(q[:, :m], p[:, :m], n[..., :m], bin_temperature=0.1)
        for m in GRANULARITIES
    ]
    manual = torch.stack(manual_terms).mean()
    assert total.item() == pytest.approx(manual.item(), rel=1e-5)
    assert set(per_g.keys()) == set(GRANULARITIES)
    for m, term in zip(GRANULARITIES, manual_terms, strict=True):
        assert per_g[m] == pytest.approx(term.item(), rel=1e-5)


def test_matryoshka_binary_ranking_single_negative_shape() -> None:
    torch.manual_seed(1)
    q = torch.tanh(torch.randn(4, 32))
    p = torch.tanh(torch.randn(4, 32))
    n = torch.tanh(torch.randn(4, 32))  # [B, L]: one negative per query
    total, per_g = matryoshka_binary_ranking(
        q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], bin_temperature=0.1
    )
    assert total.ndim == 0
    assert len(per_g) == len(GRANULARITIES)


def test_matryoshka_binary_ranking_weights_scale_terms() -> None:
    torch.manual_seed(2)
    q = torch.tanh(torch.randn(4, 32))
    p = torch.tanh(torch.randn(4, 32))
    n = torch.tanh(torch.randn(4, 3, 32))
    # All weight on the largest granularity: total should equal that term / len.
    total, per_g = matryoshka_binary_ranking(
        q, p, n, GRANULARITIES, [0.0, 0.0, 3.0], bin_temperature=0.1
    )
    assert total.item() == pytest.approx(3.0 * per_g[32] / 3, rel=1e-5)


def test_matryoshka_hash_rank_distillation_matches_manual_mean() -> None:
    torch.manual_seed(3)
    batch, n_docs, dim, bits = 4, 8, 16, 32
    q_t = torch.nn.functional.normalize(torch.randn(batch, dim), dim=-1)
    d_t = torch.nn.functional.normalize(torch.randn(n_docs, dim), dim=-1)
    q_h = torch.tanh(torch.randn(batch, bits))
    d_h = torch.tanh(torch.randn(n_docs, bits))
    total, per_g = matryoshka_hash_rank_distillation(
        q_t, d_t, q_h, d_h, GRANULARITIES, [1.0, 1.0, 1.0], temperature=0.05
    )
    manual = torch.stack(
        [
            hash_ranking_distillation(q_t, d_t, q_h[:, :m], d_h[:, :m], temperature=0.05)
            for m in GRANULARITIES
        ]
    ).mean()
    assert total.item() == pytest.approx(manual.item(), rel=1e-5)
    assert set(per_g.keys()) == set(GRANULARITIES)


def test_source_code_distillation_preserves_identity_full_width() -> None:
    torch.manual_seed(29)
    q_source = torch.randn(4, 32)
    d_source = torch.randn(9, 32)
    q_adapted = q_source.detach().clone().requires_grad_(True)
    d_adapted = d_source.detach().clone().requires_grad_(True)
    total, per_g = matryoshka_source_code_rank_distillation(
        q_source,
        d_source,
        q_adapted,
        d_adapted,
        GRANULARITIES,
        [1.0, 1.0, 1.0],
    )
    assert per_g[32] == pytest.approx(0.0, abs=1e-7)
    assert total >= 0
    total.backward()  # type: ignore[no-untyped-call]
    assert q_adapted.grad is not None and torch.isfinite(q_adapted.grad).all()
    assert d_adapted.grad is not None and torch.isfinite(d_adapted.grad).all()


def test_source_code_distillation_rejects_mismatched_widths() -> None:
    with pytest.raises(ValueError, match="widths must match"):
        matryoshka_source_code_rank_distillation(
            torch.randn(2, 16),
            torch.randn(3, 16),
            torch.randn(2, 8),
            torch.randn(3, 16),
            [8, 16],
            [1.0, 1.0],
        )


def test_source_code_distillation_masks_without_rescaling() -> None:
    torch.manual_seed(31)
    q_source = torch.randn(4, 32)
    d_source = torch.randn(9, 32)
    q_adapted = q_source + 0.2 * torch.randn_like(q_source)
    d_adapted = d_source + 0.2 * torch.randn_like(d_source)
    masked, per_masked = matryoshka_source_code_rank_distillation(
        q_source,
        d_source,
        q_adapted,
        d_adapted,
        GRANULARITIES,
        [1.0, 0.75, 1.25],
        active_granularities={32},
    )
    zero_weighted, _ = matryoshka_source_code_rank_distillation(
        q_source,
        d_source,
        q_adapted,
        d_adapted,
        GRANULARITIES,
        [0.0, 0.0, 1.25],
    )
    assert set(per_masked) == {32}
    assert masked.item() == pytest.approx(zero_weighted.item(), rel=1e-6)


def test_gor_loss_lower_for_spread_than_collapsed() -> None:
    # Orthogonal rows -> off-diagonal cosine 0 -> GOR ~ 0.
    orthogonal = torch.eye(4, 8)
    # Identical rows -> off-diagonal cosine 1 -> GOR = 1.
    collapsed = torch.ones(4, 8)
    assert gor_loss(orthogonal).item() < 1e-6
    assert gor_loss(collapsed).item() == pytest.approx(1.0, abs=1e-5)


def test_gor_loss_scale_invariant() -> None:
    torch.manual_seed(7)
    codes = torch.randn(6, 16)
    assert gor_loss(codes).item() == pytest.approx(gor_loss(codes * 5.0).item(), rel=1e-5)


def test_gor_loss_degenerate_batch() -> None:
    assert gor_loss(torch.randn(1, 8)).item() == 0.0


def test_matryoshka_gor_matches_manual_mean() -> None:
    torch.manual_seed(8)
    q = torch.tanh(torch.randn(5, 32))
    p = torch.tanh(torch.randn(5, 32))
    total, per_g = matryoshka_gor(q, p, GRANULARITIES, [1.0, 1.0, 1.0])
    manual = torch.stack(
        [0.5 * (gor_loss(q[:, :m]) + gor_loss(p[:, :m])) for m in GRANULARITIES]
    ).mean()
    assert total.item() == pytest.approx(manual.item(), rel=1e-5)
    assert set(per_g.keys()) == set(GRANULARITIES)


def test_matryoshka_gor_propagates_gradients() -> None:
    torch.manual_seed(9)
    logits = torch.randn(5, 32, requires_grad=True)
    q = torch.tanh(logits)
    p = torch.tanh(torch.randn(5, 32))
    total, _ = matryoshka_gor(q, p, GRANULARITIES, [1.0, 1.0, 1.0])
    total.backward()  # type: ignore[no-untyped-call]
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_matryoshka_binary_ranking_accepts_mask() -> None:
    torch.manual_seed(12)
    q = torch.tanh(torch.randn(4, 32))
    p = torch.tanh(torch.randn(4, 32))
    n = torch.tanh(torch.randn(4, 3, 32))
    mask = torch.ones(4, 3, dtype=torch.bool)
    mask[0, 0] = False
    total, per_g = matryoshka_binary_ranking(
        q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], bin_temperature=0.1, neg_mask=mask
    )
    assert total.ndim == 0
    assert set(per_g) == set(GRANULARITIES)


def test_matryoshka_ce_distillation_matches_manual() -> None:
    torch.manual_seed(13)
    batch, n_neg, bits = 4, 3, 32
    q = torch.tanh(torch.randn(batch, bits))
    cand = torch.tanh(torch.randn(batch, 1 + n_neg, bits))
    ce = torch.randn(batch, 1 + n_neg)
    total, per_g = matryoshka_ce_distillation(q, cand, ce, GRANULARITIES, [1.0, 1.0, 1.0], 1.0)
    # Manual: per-granularity KL(student_logsoftmax || softmax(ce)).
    teacher = torch.softmax(ce, dim=1)
    terms = []
    for m in GRANULARITIES:
        s = torch.einsum("bd,bcd->bc", q[:, :m], cand[:, :, :m]) / (m * 1.0)
        lp = torch.log_softmax(s, dim=1)
        terms.append(torch.nn.functional.kl_div(lp, teacher, reduction="batchmean"))
    manual = torch.stack(terms).mean()
    assert total.item() == pytest.approx(manual.item(), rel=1e-5)
    assert set(per_g) == set(GRANULARITIES)


def test_matryoshka_ce_distillation_propagates_to_student_only() -> None:
    torch.manual_seed(14)
    q_logits = torch.randn(4, 32, requires_grad=True)
    q = torch.tanh(q_logits)
    cand = torch.tanh(torch.randn(4, 4, 32))
    ce = torch.randn(4, 4, requires_grad=True)  # teacher should be detached
    total, _ = matryoshka_ce_distillation(q, cand, ce, GRANULARITIES, [1.0, 1.0, 1.0], 1.0)
    total.backward()  # type: ignore[no-untyped-call]
    assert q_logits.grad is not None and torch.isfinite(q_logits.grad).all()
    assert ce.grad is None  # teacher logits detached


def test_matryoshka_losses_propagate_gradients() -> None:
    torch.manual_seed(4)
    logits = torch.randn(4, 32, requires_grad=True)
    q = torch.tanh(logits)
    p = torch.tanh(torch.randn(4, 32))
    n = torch.tanh(torch.randn(4, 3, 32))
    total, _ = matryoshka_binary_ranking(
        q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], bin_temperature=0.1
    )
    total.backward()  # type: ignore[no-untyped-call]
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_ste_sign_forward_is_hard_backward_is_identity() -> None:
    x = torch.tensor([-0.7, -0.0, 0.0, 0.3], requires_grad=True)
    out = ste_sign(x)
    # forward = hard sign with 0 -> +1 (matches hard_hash_from_logits)
    assert torch.equal(out.detach(), torch.tensor([-1.0, 1.0, 1.0, 1.0]))
    out.sum().backward()  # type: ignore[no-untyped-call]
    assert x.grad is not None
    assert torch.equal(x.grad, torch.ones_like(x))  # straight-through identity


def test_asymmetric_ranking_scores_against_binarized_docs() -> None:
    # With asymmetric=True the doc side is hard-signed in the forward, so the
    # loss must equal the symmetric loss computed on already-signed docs.
    torch.manual_seed(30)
    q = torch.tanh(torch.randn(6, 32))
    p = torch.tanh(torch.randn(6, 32))
    n = torch.tanh(torch.randn(6, 3, 32))
    asym, _ = matryoshka_binary_ranking(q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], asymmetric=True)
    ref, _ = matryoshka_binary_ranking(
        q, torch.sign(p), torch.sign(n), GRANULARITIES, [1.0, 1.0, 1.0], asymmetric=False
    )
    assert asym.item() == pytest.approx(ref.item(), rel=1e-6)


def test_asymmetric_ranking_differs_from_symmetric_and_flows_gradient() -> None:
    torch.manual_seed(31)
    logits = torch.randn(5, 32, requires_grad=True)
    q = torch.tanh(logits)
    p = torch.tanh(torch.randn(5, 32))
    n = torch.tanh(torch.randn(5, 3, 32))
    sym, _ = matryoshka_binary_ranking(q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], asymmetric=False)
    asym, _ = matryoshka_binary_ranking(q, p, n, GRANULARITIES, [1.0, 1.0, 1.0], asymmetric=True)
    assert sym.item() != pytest.approx(asym.item(), rel=1e-4)
    asym.backward()  # type: ignore[no-untyped-call]
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_asymmetric_hash_rank_distillation_uses_signed_docs_and_flows_gradient() -> None:
    torch.manual_seed(41)
    q_teacher = torch.randn(4, 24)
    d_teacher = torch.randn(9, 24)
    q_hash = torch.tanh(torch.randn(4, 32, requires_grad=True))
    d_logits = torch.randn(9, 32, requires_grad=True)
    d_hash = torch.tanh(d_logits)

    asymmetric, _ = matryoshka_hash_rank_distillation(
        q_teacher,
        d_teacher,
        q_hash,
        d_hash,
        GRANULARITIES,
        [1.0, 1.0, 1.0],
        asymmetric=True,
    )
    signed_reference, _ = matryoshka_hash_rank_distillation(
        q_teacher,
        d_teacher,
        q_hash.detach(),
        torch.where(d_hash.detach() >= 0, 1.0, -1.0),
        GRANULARITIES,
        [1.0, 1.0, 1.0],
    )
    assert asymmetric.item() == pytest.approx(signed_reference.item(), rel=1e-6)

    asymmetric.backward()  # type: ignore[no-untyped-call]
    assert d_logits.grad is not None
    assert torch.isfinite(d_logits.grad).all()
    assert torch.count_nonzero(d_logits.grad) > 0
