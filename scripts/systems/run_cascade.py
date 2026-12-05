"""Time the popcount prefix cascade (mhr.search.prefix_cascade.PopcountCascade, single thread) and check quality.

  taskset -c <core> .venv/bin/python scripts/systems/run_cascade.py <dir from dump_codes.py> <dataset> [16]

With a trailing 16: 8-byte prefix -> exact asymmetric re-score over the first 16 bytes only
(query dims 128.. zeroed, so the 32-byte re-score equals the 16-byte score; timing is conservative).
"""
import json, sys, time
from pathlib import Path

import numpy as np
from beir.retrieval.evaluation import EvaluateRetrieval

from mhr.search.prefix_cascade import PopcountCascade

D, ds = Path(sys.argv[1]), sys.argv[2]
q = np.load(D / f"{ds}_q.npy").astype(np.float32)
within16 = sys.argv[3:] == ["16"]
if within16:
    q[:, 128:] = 0
packed = np.load(D / f"{ds}_packed.npy")
meta = json.loads((D / f"{ds}_meta.json").read_text())
K = 100


def ev(s, i):
    res = {qq: {meta["dids"][j]: float(x) for x, j in zip(s[n], i[n]) if j >= 0} for n, qq in enumerate(meta["qids"])}
    nd, _, rc, _ = EvaluateRetrieval.evaluate(meta["qrels"], res, [10, 100])
    return round(nd["NDCG@10"], 4), round(rc["Recall@100"], 4)


for W in ((1,) if within16 else (1, 2)):
    cas = PopcountCascade(packed, W)
    for Kp in (100, 200, 500, 1000, 2000, 5000):
        cas.search(q, Kp, K)  # warm-up
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); s, i = cas.search(q, Kp, K); ts.append(time.perf_counter() - t0)
        print(f"{ds:10s} Hamming {8 * W}B -> exact asym {16 if within16 else 32}B K'={Kp:5d} ms/q={1000 * np.median(ts) / len(q):.4f} ndcg/R@100={ev(s, i)}", flush=True)
