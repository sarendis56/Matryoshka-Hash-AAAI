"""Paired per-query bootstrap for retrieval metrics.

Inputs are per-query metric dicts as written by the evaluators
(``{query_id: {"ndcg@10": ..., "recall@100": ...}}``). Only queries present in
both systems are compared, so the test is paired by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PairedResult:
    delta: float  # observed mean (macro) difference a - b
    lo: float  # 2.5th percentile of the bootstrap distribution
    hi: float  # 97.5th percentile
    p_le0: float  # bootstrap probability that the difference is <= 0
    per_dataset: dict[str, tuple[float, int]]  # dataset -> (mean difference, paired queries)

    @property
    def sign(self) -> str:
        """'+' if the 95% interval is above zero, '-' if below, '=' otherwise."""
        return "+" if self.lo > 0 else "-" if self.hi < 0 else "="


def query_diffs(pq_a: dict, pq_b: dict, metric: str) -> np.ndarray:
    qs = sorted(set(pq_a) & set(pq_b))
    if not qs:
        raise ValueError("no overlapping query ids")
    return np.array([pq_a[q][metric] - pq_b[q][metric] for q in qs])


def paired_bootstrap(
    per_query_a: dict[str, dict],
    per_query_b: dict[str, dict],
    metric: str = "ndcg@10",
    reps: int = 10_000,
    seed: int = 0,
) -> PairedResult:
    """Macro-averaged paired bootstrap over datasets.

    ``per_query_a[ds]`` / ``per_query_b[ds]`` are per-query metric dicts. Queries are
    resampled within each dataset and the macro mean of the resampled dataset means is
    the bootstrap statistic, matching how the paper reports macro scores.
    """
    rng = np.random.default_rng(seed)
    boots, per_ds = [], {}
    for ds in per_query_a:
        x = query_diffs(per_query_a[ds], per_query_b[ds], metric)
        per_ds[ds] = (float(x.mean()), len(x))
        boots.append(x[rng.integers(0, len(x), size=(reps, len(x)))].mean(axis=1))
    boot = np.mean(boots, axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    delta = float(np.mean([m for m, _ in per_ds.values()]))
    return PairedResult(delta, float(lo), float(hi), float(np.mean(boot <= 0)), per_ds)


if __name__ == "__main__":
    # self-check: a constant +0.1 shift is detected; identical systems are not
    a = {"d": {str(i): {"ndcg@10": 0.5 + 0.1 * (i % 2)} for i in range(200)}}
    b = {"d": {str(i): {"ndcg@10": a["d"][str(i)]["ndcg@10"] - 0.1} for i in range(200)}}
    r = paired_bootstrap(a, b, reps=500)
    assert abs(r.delta - 0.1) < 1e-9 and r.sign == "+" and r.p_le0 == 0.0
    r0 = paired_bootstrap(a, a, reps=500)
    assert r0.delta == 0.0 and r0.sign == "="
    print("ok")
