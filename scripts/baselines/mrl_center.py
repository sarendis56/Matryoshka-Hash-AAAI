"""Centered-sign variant of the MRL+sign baseline.

sign(x - mu) instead of sign(x), with mu the per-dimension mean of 20K MS MARCO documents encoded
by the same model (source-only, like every fitted component in the paper). Reuses the embedding
cache written by scripts/baselines/mrl_sign_baseline.py; reports hamming/asym rows at 64/128/256 dims.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mhr.search.binary_mrl import DATASETS, MODELS, chunked, evaluate, load_qrels as _qrels, source_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--dims", nargs="+", type=int, default=[64, 128, 256])
    ap.add_argument("--emb-dir", default="outputs/baseline_emb")
    ap.add_argument("--per-query-out", help="also write asym_centered with per-query metrics in fast_eval.json layout")
    args = ap.parse_args()
    emb_dir = Path(args.emb_dir) / args.model
    layer_norm = MODELS[args.model][3]
    mu = source_mean(args.model, emb_dir)
    out = Path(f"outputs/results/mrl_centered_{args.model}.json")
    report = json.loads(out.read_text()) if out.exists() else {}
    pq_out = Path(args.per_query_out) if args.per_query_out else None
    pq_report = json.loads(pq_out.read_text()) if pq_out and pq_out.exists() else {}
    for ds in args.datasets:
        if not (emb_dir / f"{ds}_query.npy").exists():
            print(f"skip {ds}: embeddings not cached yet", flush=True)
            continue
        ids = json.loads((emb_dir / f"{ds}_ids.json").read_text())
        qrels = _qrels(ds)
        D = torch.from_numpy(np.load(emb_dir / f"{ds}_doc.npy"))  # stays on CPU; chunked() streams to GPU
        Q = torch.from_numpy(np.load(emb_dir / f"{ds}_query.npy")).cuda()
        if layer_norm:
            D = chunked(lambda x: F.layer_norm(x, (x.shape[1],)), D)
            Q = chunked(lambda x: F.layer_norm(x, (x.shape[1],)), Q)
        entry = {}
        for m in args.dims:
            c = mu[:m]
            q = F.normalize(Q[:, :m].float() - c, dim=-1)
            d_sign = chunked(lambda x: torch.where(x - c >= 0, 1.0, -1.0), D[:, :m])
            if pq_out:
                pq_report.setdefault(ds, {})[str(m)] = evaluate(q.half(), d_sign, ids["qids"], ids["dids"], qrels, per_query=True)
                print(ds, m, pq_report[ds][str(m)]["ndcg@10"], flush=True)
                continue
            entry[str(m)] = {
                "hamming_centered": evaluate(torch.where(q >= 0, 1.0, -1.0).half(), d_sign, ids["qids"], ids["dids"], qrels),
                "asym_centered": evaluate(q.half(), d_sign, ids["qids"], ids["dids"], qrels),
            }
            print(ds, m, json.dumps(entry[str(m)]), flush=True)
        if pq_out:
            pq_out.parent.mkdir(parents=True, exist_ok=True)
            pq_out.write_text(json.dumps(pq_report))
        else:
            report[ds] = entry
            out.write_text(json.dumps(report, indent=1))
        del D, Q
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
