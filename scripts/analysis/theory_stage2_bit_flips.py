"""Stage-II mechanism probe on cached Stage-I logits (CPU, eval only).

For each dataset: (1) per-coordinate doc sign-flip rate sign(z0) vs sign(z_phi), by prefix block;
(2) 2x2 channel decomposition of asymmetric NDCG@10 at 64/128/256 bits:
    query logits in {z0, z_phi} x doc bits in {sign z0, sign z_phi}.
The (phi, phi) cell must reproduce the paper's MHR numbers (sanity anchor).
"""
import hashlib, json, sys
from pathlib import Path

import pytrec_eval
import torch
from beir.datasets.data_loader import GenericDataLoader

sys.path.insert(0, "src")
from mhr.models import ResidualCodeAdaptorCascade, ResidualCodeAdaptor  # noqa: E402

torch.set_num_threads(24)
CKPT = sys.argv[1]
DATASETS = sys.argv[2].split(",")
OUT = sys.argv[3]
CACHE = Path("outputs/z0_cache")

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model_state"]
h = hashlib.sha1()
for name, p in sorted(sd.items()):
    if name.startswith("code_adaptor"):
        continue
    h.update(name.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
fp = h.hexdigest()[:16]
ad_sd = {k[len("code_adaptor."):]: v for k, v in sd.items() if k.startswith("code_adaptor.")}
depth = len({k.split(".")[0] for k in ad_sd})
ad = ResidualCodeAdaptorCascade(256, 256, depth) if "0.fc1.weight" in ad_sd else ResidualCodeAdaptor(256, 256)
ad.load_state_dict(ad_sd); ad.eval()
print("fingerprint", fp, "adaptor keys", len(ad_sd), flush=True)


@torch.no_grad()
def adapt(z):
    return torch.cat([ad(z[i:i + 262144].float()) for i in range(0, len(z), 262144)])


@torch.no_grad()
def topk(q, d, k=101):
    vals, idx = [], []
    for i in range(0, len(q), 512):
        bv, bi = None, None
        for j in range(0, len(d), 262144):
            s = q[i:i + 512] @ d[j:j + 262144].T
            v, ix = s.topk(min(k, s.shape[1]), dim=1); ix += j
            if bv is None:
                bv, bi = v, ix
            else:
                cv, ci = torch.cat([bv, v], 1), torch.cat([bi, ix], 1)
                bv, o = cv.topk(k, dim=1); bi = ci.gather(1, o)
        vals.append(bv); idx.append(bi)
    return torch.cat(vals), torch.cat(idx)


def ndcg(qrels, qids, dids, vals, idx):
    res = {}
    for r, qid in enumerate(qids):
        res[qid] = {dids[c]: float(v) for v, c in zip(vals[r].tolist(), idx[r].tolist()) if dids[c] != qid}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"}).evaluate(res)
    n = [v["ndcg_cut_10"] for v in ev.values()]
    rc = [v["recall_100"] for v in ev.values()]
    return sum(n) / len(n), sum(rc) / len(rc)


report = json.loads(Path(OUT).read_text()) if Path(OUT).exists() else {}
for ds in DATASETS:
    loader = GenericDataLoader(data_folder=f"data/beir/{ds}")
    loader.qrels_file = f"{loader.qrels_folder}/test.tsv"; loader._load_qrels()
    qrels = loader.qrels
    bq = torch.load(CACHE / f"{fp}_{ds}_test_query.pt", weights_only=False)
    bd = torch.load(CACHE / f"{fp}_{ds}_test_doc.pt", weights_only=False)
    qids, zq0 = bq["ids"], bq["z0"].float()
    dids, zd0 = bd["ids"], bd["z0"].float()
    zqp, zdp = adapt(zq0), adapt(zd0)
    s0, sp = zd0.ge(0), zdp.ge(0)
    flip = (s0 != sp).float().mean(0)  # per coordinate
    dz = (zdp - zd0).abs()
    entry = {"n_docs": len(dids), "n_q": len(qids),
             "flip_by_block": {b: float(flip[a:c].mean()) for b, (a, c) in {"1-64": (0, 64), "65-128": (64, 128), "129-256": (128, 256)}.items()},
             "flip_per_coord": flip.tolist(),
             "median_abs_z0_doc": {b: float(zd0[:200000, a:c].abs().median()) for b, (a, c) in {"1-64": (0, 64), "65-128": (64, 128), "129-256": (128, 256)}.items()},
             "median_abs_dz_doc": {b: float(dz[:200000, a:c].median()) for b, (a, c) in {"1-64": (0, 64), "65-128": (64, 128), "129-256": (128, 256)}.items()},
             "rel_dq_query": {b: float(((zqp - zq0)[:, a:c].norm(dim=1) / zq0[:, a:c].norm(dim=1)).mean()) for b, (a, c) in {"1-64": (0, 64), "65-128": (64, 128), "129-256": (128, 256)}.items()},
             "cells": {}}
    print(ds, "flip", entry["flip_by_block"], "|z0|", entry["median_abs_z0_doc"], "|dz|", entry["median_abs_dz_doc"], "rel dq", entry["rel_dq_query"], flush=True)
    bits0, bitsp = s0.float() * 2 - 1, sp.float() * 2 - 1
    del s0, sp, dz, zdp
    for qn, zq in (("q0", zq0), ("qphi", zqp)):
        for dn, db in (("d0", bits0), ("dphi", bitsp)):
            for m in (64, 128, 256):
                v, ix = topk(zq[:, :m].contiguous(), db[:, :m].contiguous())
                n10, r100 = ndcg(qrels, qids, dids, v, ix)
                entry["cells"][f"{qn}_{dn}_{m}"] = [n10, r100]
                print(ds, qn, dn, m, f"{n10:.4f} {r100:.4f}", flush=True)
    report[ds] = entry
    Path(OUT).write_text(json.dumps(report))
    del bits0, bitsp, zd0
