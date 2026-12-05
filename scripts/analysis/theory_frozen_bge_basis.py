"""Training-free test of the sign-quantization conflict on frozen BGE.
Nested 64/128/256-bit codes from MS MARCO-fitted PCA-256:
  pca : sign of PCA coordinates in eigenvalue order (variance-concentrating, prefix-optimal in theory)
  rot : PCA-256 then one fixed random rotation (variance-balancing, endpoint-optimal in theory)
Asymmetric scoring: query = same projection of the raw query (no centering), docs = sign of centered projection.
"""
import sys, glob
import numpy as np, torch, pytrec_eval
from beir.datasets.data_loader import GenericDataLoader

torch.set_num_threads(16)
src = np.load("outputs/source_samples/msmarco_source_20000_s0.npy").astype(np.float64)
mu = src.mean(0)
ev, V = np.linalg.eigh(np.cov((src - mu).T))
P = V[:, ::-1][:, :256]                     # 768x256, eigenvalue order
lam = ev[::-1][:256]
Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((256, 256)))
proj = {"pca": P, "rot": P @ Q.T}
print("top/64th/256th eigenvalue", lam[0], lam[63], lam[255], flush=True)


def topk(q, d, k=101):
    vals, idx = [], []
    for i in range(0, len(q), 512):
        bv = bi = None
        for j in range(0, len(d), 262144):
            s = q[i:i + 512] @ d[j:j + 262144].T
            v, ix = s.topk(min(k, s.shape[1]), dim=1); ix += j
            if bv is None: bv, bi = v, ix
            else:
                cv, ci = torch.cat([bv, v], 1), torch.cat([bi, ix], 1); bv, o = cv.topk(k, dim=1); bi = ci.gather(1, o)
        vals.append(bv); idx.append(bi)
    return torch.cat(vals), torch.cat(idx)


for ds in sys.argv[1].split(","):
    loader = GenericDataLoader(data_folder=f"data/beir/{ds}"); loader.qrels_file = f"{loader.qrels_folder}/test.tsv"; loader._load_qrels()
    zq = np.load(glob.glob(f"outputs/reference_float_cache/{ds}_test_query_*.npz")[0])
    zd = np.load(glob.glob(f"outputs/reference_float_cache/{ds}_test_doc_*.npz")[0])
    qids, dids = list(zq["ids"]), list(zd["ids"])
    xq, xd = zq["floats"], zd["floats"]
    for name, M in proj.items():
        Mt = torch.from_numpy(M.astype(np.float32))
        q = torch.from_numpy(xq) @ Mt
        d = torch.sign(torch.from_numpy(xd - mu.astype(np.float32)) @ Mt)
        row = []
        for m in (64, 128, 256):
            v, ix = topk(q[:, :m].contiguous(), d[:, :m].contiguous())
            res = {qid: {dids[c]: float(s) for s, c in zip(v[r].tolist(), ix[r].tolist()) if dids[c] != qid} for r, qid in enumerate(qids)}
            e = pytrec_eval.RelevanceEvaluator(loader.qrels, {"ndcg_cut.10"}).evaluate(res)
            row.append(np.mean([x["ndcg_cut_10"] for x in e.values()]))
        print(ds, name, " ".join(f"{x:.4f}" for x in row), flush=True)
