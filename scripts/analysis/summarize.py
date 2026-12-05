"""Summarize runs: macro NDCG@10/Recall@100 per budget, seed mean/std, paired bootstrap.

A system is a run directory holding fast_eval.json (``python -m mhr.fast_eval``) or a JPQ output
directory holding eval_multibudget_metrics_<ds>.json.

  python scripts/analysis/summarize.py table outputs/mhr_bge outputs/direct_nested_bge ...
  python scripts/analysis/summarize.py seeds outputs/mhr_bge,outputs/mhr_bge_seed43 outputs/direct_nested_bge
  python scripts/analysis/summarize.py paired outputs/mhr_bge outputs/baselines/jpq_bge_msmarco_32B --bits 256
"""

import argparse
import json
import statistics as st
from pathlib import Path

from mhr.stats import paired_bootstrap

D7 = ["quora", "nq", "hotpotqa", "dbpedia-entity", "fever", "trec-covid", "climate-fever"]


def load(system: str, fname: str = "fast_eval.json") -> dict:
    """-> {dataset: {bits: {"ndcg@10", "recall@100", "per_query"}}}"""
    d = Path(system)
    if (d / fname).exists():
        raw = json.loads((d / fname).read_text())
        return {ds: {int(b): v for b, v in e.items() if b.isdigit()} for ds, e in raw.items()}
    out = {}
    for f in d.glob("eval_multibudget_metrics_*.json"):
        raw = json.loads(f.read_text())
        out[raw["dataset"]] = {int(b) * 8: v for b, v in raw["per_budget"].items()}
    return out


def macro(res: dict, bits: int, metric: str, datasets=D7) -> float | None:
    vals = [res[ds][bits][metric] for ds in datasets if ds in res and bits in res[ds]]
    return sum(vals) / len(vals) if len(vals) == len(datasets) else None


def fmt(x):
    return "  -   " if x is None else f"{x:.4f}"


def table(systems, datasets, bits_list=(64, 128, 256)):
    print(f"{'system':32s}" + "".join(f" {b:>4}b nDCG/R@100   " for b in bits_list))
    for s in systems:
        r = load(s)
        print(f"{s:32s}" + "".join(f" {fmt(macro(r, b, 'ndcg@10', datasets))}/{fmt(macro(r, b, 'recall@100', datasets))}" for b in bits_list))


def seeds(groups, datasets, bits_list=(64, 128, 256)):
    for g in groups:
        names = g.split(",")
        rs = [load(n) for n in names]
        row = []
        for b in bits_list:
            v = [macro(r, b, "ndcg@10", datasets) for r in rs]
            v = [x for x in v if x is not None]
            row.append(f"{st.mean(v):.4f}±{st.stdev(v):.4f}(n={len(v)})" if len(v) > 1 else fmt(v[0] if v else None))
        print(f"{names[0]:28s}", *row)


def paired(a, b, bits, metric, datasets, reps=10000, seed=0):
    ra, rb = load(a), load(b)
    r = paired_bootstrap({ds: ra[ds][bits]["per_query"] for ds in datasets},
                         {ds: rb[ds][bits]["per_query"] for ds in datasets}, metric, reps, seed)
    print(f"{a} - {b} @ {bits}b {metric}: macro delta {r.delta:+.4f} 95% CI [{r.lo:+.4f}, {r.hi:+.4f}] "
          f"P(delta<=0)={r.p_le0:.4f}")
    for ds, (m, n) in r.per_dataset.items():
        print(f"   {ds:16s} {m:+.4f} (n={n})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["table", "seeds", "paired"])
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--datasets", nargs="+", default=D7)
    ap.add_argument("--bits", type=int, default=256)
    ap.add_argument("--metric", default="ndcg@10")
    a = ap.parse_args()
    if a.mode == "table":
        table(a.systems, a.datasets)
    elif a.mode == "seeds":
        seeds(a.systems, a.datasets)
    else:
        paired(a.systems[0], a.systems[1], a.bits, a.metric, a.datasets)
