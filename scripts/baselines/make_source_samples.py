"""Encode disjoint random MS MARCO passage samples with BGE for source-fitted baselines.

  .venv/bin/python scripts/baselines/make_source_samples.py --n-samples 5 --size 20000

Writes <out>/msmarco_source_20000_s<i>.npy (L2-normalized float32, BGE document encoding), one per disjoint sample drawn with --seed.
"""
import argparse, json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="data/beir/msmarco/corpus.jsonl")
ap.add_argument("--n-samples", type=int, default=5)
ap.add_argument("--size", type=int, default=20_000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--out", default="outputs/source_samples")
args = ap.parse_args()

with open(args.corpus, encoding="utf-8") as f:
    n = sum(1 for _ in f)
pick = np.random.default_rng(args.seed).choice(n, args.n_samples * args.size, replace=False)
want = {int(r): i for i, r in enumerate(pick)}
texts = [None] * len(pick)
with open(args.corpus, encoding="utf-8") as f:
    for r, line in enumerate(f):
        if r in want:
            row = json.loads(line)
            title, text = str(row.get("title", "")).strip(), str(row.get("text", "")).strip()
            texts[want[r]] = f"{title}. {text}" if title and text else title or text

enc = SentenceTransformer("BAAI/bge-base-en-v1.5", device=args.device)
enc.max_seq_length = 512
emb = enc.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for i in range(args.n_samples):
    np.save(out / f"msmarco_source_{args.size}_s{i}.npy", emb[i * args.size : (i + 1) * args.size])
print("saved", args.n_samples, "samples to", out)
