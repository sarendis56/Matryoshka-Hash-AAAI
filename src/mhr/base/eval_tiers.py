"""Named bundles of BEIR evaluation datasets and candidate-K resolution.

``resolve_candidate_ks`` can scale K with the corpus size (ratio plus a floor),
because a fixed K means very different things on 25K and 380K documents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mhr.config import DataConfig


EVAL_TIERS: dict[str, list[str]] = {
    # Five small corpora across five distinct domains; ~99K total docs.
    # Designed for ablation sweeps where evaluator wall-clock per variant
    # dominates the total cost.
    "lightweight": ["nfcorpus", "scifact", "arguana", "scidocs", "fiqa"],
    # Default for normal experiments: small-to-large corpora that exercise
    # the candidate-pool stage across two orders of magnitude in corpus size.
    # Superset of ``lightweight`` plus the two medium-to-large BEIR sets used
    # for realistic candidate-K behaviour (~734K total docs).
    "standard": [
        "nfcorpus",
        "scifact",
        "arguana",
        "scidocs",
        "fiqa",
        "trec-covid",
        "webis-touche2020",
    ],
    # Large corpora (500K–5M docs) for scalability experiments. Subset of
    # ``complete``; omits small corpora that are already covered by
    # ``lightweight``.
    "large": [
        "quora",
        "nq",
        "hotpotqa",
        "dbpedia-entity",
        "climate-fever",
        "fever",
        "trec-covid",
    ],
    # Paper-grade: every publicly-downloadable BEIR dataset that doesn't
    # require a manual reproduction step, excluding the training set
    # (``msmarco``) and the multi-subdomain ``cqadupstack`` bundle.
    "complete": [
        "nfcorpus",
        "scifact",
        "arguana",
        "scidocs",
        "fiqa",
        "quora",
        "trec-covid",
        "webis-touche2020",
        "dbpedia-entity",
        "climate-fever",
        "fever",
        "hotpotqa",
        "nq",
    ],
}

VALID_TIERS: frozenset[str] = frozenset({"custom", *EVAL_TIERS.keys()})


def resolve_eval_datasets(cfg: DataConfig) -> list[str]:
    """Return the list of eval datasets implied by ``cfg``.

    - ``eval_dataset_tier == "custom"`` (default): honour ``cfg.eval_datasets``
      exactly; if it is empty, fall back to ``[cfg.dataset]`` matching the
      pre-tier behaviour.
    - ``eval_dataset_tier`` in ``EVAL_TIERS``: return that tier's list and
      ignore ``cfg.eval_datasets``.
    """
    tier = cfg.eval_dataset_tier
    if tier == "custom":
        return list(cfg.eval_datasets) if cfg.eval_datasets else [cfg.dataset]
    if tier in EVAL_TIERS:
        return list(EVAL_TIERS[tier])
    raise ValueError(f"Unknown eval_dataset_tier={tier!r}. Expected one of: {sorted(VALID_TIERS)}.")


def _clamp_k(value: int, *, k_min: int, num_docs: int) -> int:
    return max(k_min, min(int(value), num_docs))


def resolve_candidate_ks(cfg: DataConfig, *, num_docs: int) -> tuple[list[int], int]:
    """Return ``(sweep, primary)`` candidate-K values for a corpus of size
    ``num_docs``.

    Resolution rules:

    - If ``cfg.binary_candidate_k_ratios`` is non-empty, sweep K's are
      ``clamp(round(r * num_docs), k_min, num_docs)`` for each ratio.
      Otherwise the legacy fixed ``cfg.binary_candidate_ks`` list is used.
    - If ``cfg.binary_candidate_k_ratio`` is set, the primary K is
      ``clamp(round(ratio * num_docs), k_min, num_docs)``. Otherwise the
      legacy fixed ``cfg.binary_candidate_k`` value is used.
    - Results are deduplicated and sorted ascending; the primary K is also
      clamped to ``num_docs``.

    Backward compatibility: when neither ratio field is set the behaviour
    is identical to the pre-ratio code path.
    """
    k_min = max(1, int(cfg.binary_candidate_k_min))

    cap = cfg.binary_candidate_k_cap
    cap = int(cap) if cap and cap > 0 else num_docs

    ratio_ks = [
        _clamp_k(round(ratio * num_docs), k_min=k_min, num_docs=num_docs)
        for ratio in cfg.binary_candidate_k_ratios
        if ratio > 0
    ]
    fixed_ks = [min(int(k), num_docs) for k in cfg.binary_candidate_ks if int(k) > 0]

    mode = (cfg.candidate_k_mode or "ratio").lower()
    if mode == "both":
        sweep_raw = ratio_ks + fixed_ks
    elif mode == "fixed":
        sweep_raw = fixed_ks
    else:  # "ratio": ratios take precedence, fall back to fixed when unset
        sweep_raw = ratio_ks if ratio_ks else fixed_ks
    sweep = sorted({min(k, cap) for k in sweep_raw if k > 0})

    if cfg.binary_candidate_k_ratio is not None:
        primary = _clamp_k(
            round(cfg.binary_candidate_k_ratio * num_docs),
            k_min=k_min,
            num_docs=num_docs,
        )
    else:
        primary = min(int(cfg.binary_candidate_k), num_docs)
    primary = min(primary, cap)

    return sweep, primary
