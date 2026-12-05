"""Paired per-query bootstrap of NDCG@10, an MHR run vs JPQ-FT / JPQ-Nested on the 13 BEIR sets.

  python scripts/analysis/bootstrap_jpq_beir13.py --mhr outputs/mhr_bge --jpq <jpq dir> <jpq-nested dir>
Per dataset: mean difference and +/-/= for a 95% interval above/below/around zero.
"""

import argparse
import json

import numpy as np

from mhr.stats import paired_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--mhr", default="outputs/mhr_bge")
ap.add_argument("--jpq", nargs="+", required=True, help="JPQ output directories")
ap.add_argument("--reps", type=int, default=2000)
args = ap.parse_args()
m = json.load(open(f"{args.mhr}/fast_eval.json"))
for base in args.jpq:
    print("==", args.mhr, "vs", base)
    tot = {b: {"+": 0, "-": 0, "=": 0} for b in ("8", "16", "32")}
    macro = {b: ([], []) for b in tot}
    for ds in m:
        j = json.load(open(f"{base}/eval_multibudget_metrics_{ds}_test.json"))["per_budget"]
        row = []
        for b, mb in (("8", "64"), ("16", "128"), ("32", "256")):
            qa, qb = m[ds][mb]["per_query"], j[b]["per_query"]
            r = paired_bootstrap({ds: qa}, {ds: qb}, reps=args.reps)
            ks = sorted(set(qa) & set(qb))
            macro[b][0].append(np.mean([qa[k]["ndcg@10"] for k in ks]))
            macro[b][1].append(np.mean([qb[k]["ndcg@10"] for k in ks]))
            tot[b][r.sign] += 1
            row.append(f"{r.delta:+.3f}{r.sign}")
        print(f"{ds:17s}", " ".join(row), f"n={len(ks)}")
    for b, t in tot.items():
        print(f"{b}B macro MHR {np.mean(macro[b][0]):.3f} vs {np.mean(macro[b][1]):.3f} | "
              f"sig win/loss/tie {t['+']}/{t['-']}/{t['=']}")
