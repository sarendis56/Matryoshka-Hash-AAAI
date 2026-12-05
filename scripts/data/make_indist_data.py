"""In-distribution Stage II training data, from official train splits only.

Writes <out>/<name>-train/{corpus.jsonl, queries.jsonl, qrels/train.tsv}. No test/dev qrels are
written, so these dirs cannot leak eval labels, and the distinct names pass the trainer's
train/eval name-overlap guard while the eval sets stay the untouched BEIR test splits.

hotpotqa/fever: BEIR train qrels; corpus = all train positives + a seeded random sample of the
rest. Negative mining samples a random pool (bm25_pool_size) and reranks it, so a uniform
corpus subsample leaves the negative distribution unchanged while cutting the in-RAM BM25 stats.
nq: BEIR ships no NQ train split; use sentence-transformers/natural-questions (NQ train
question/answer-passage pairs); corpus = the unique answer passages.
Eval dataset dirs are symlinked so data.data_dir can point here for both training and eval.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

EVAL = ["quora", "nq", "hotpotqa", "dbpedia-entity", "fever", "trec-covid", "climate-fever",
        "msmarco", "fiqa", "scifact", "arguana", "nfcorpus", "scidocs", "webis-touche2020"]


def write_split(out: Path, corpus_lines, queries: dict[str, str], qrels: list[tuple[str, str]]) -> None:
    (out / "qrels").mkdir(parents=True, exist_ok=True)
    with open(out / "corpus.jsonl", "w") as f:
        f.writelines(corpus_lines)
    with open(out / "queries.jsonl", "w") as f:
        f.writelines(json.dumps({"_id": q, "text": t}) + "\n" for q, t in queries.items())
    with open(out / "qrels" / "train.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        f.writelines(f"{q}\t{d}\t1\n" for q, d in qrels)


def beir_train(src: Path, out: Path, n_extra: int, seed: int) -> None:
    rows = list(csv.reader(open(src / "qrels" / "train.tsv"), delimiter="\t"))[1:]
    qrels = [(q, d) for q, d, s in rows if int(s) > 0]
    pos = {d for _, d in qrels}
    qids = {q for q, _ in qrels}
    queries = {r["_id"]: r["text"] for r in map(json.loads, open(src / "queries.jsonl")) if r["_id"] in qids}
    n = sum(1 for _ in open(src / "corpus.jsonl"))
    keep_idx = set(random.Random(seed).sample(range(n), min(n_extra, n)))
    lines = [l for i, l in enumerate(open(src / "corpus.jsonl"))
             if i in keep_idx or json.loads(l)["_id"] in pos]
    write_split(out, lines, queries, qrels)
    print(f"{out.name}: queries={len(queries)} qrels={len(qrels)} corpus={len(lines)}/{n}")


def nq_train(out: Path, beir_nq_test_queries: Path) -> None:
    df = pd.read_parquet(hf_hub_download("sentence-transformers/natural-questions",
                                         "pair/train-00000-of-00001.parquet", repo_type="dataset"))
    test_q = {json.loads(l)["text"].strip().lower() for l in open(beir_nq_test_queries)}
    passages: dict[str, str] = {}
    queries, qrels, dropped = {}, [], 0
    for i, (q, a) in enumerate(zip(df["query"], df["answer"])):
        if q.strip().lower() in test_q:  # belt-and-braces: NQ train vs BEIR NQ test (= NQ dev) questions
            dropped += 1
            continue
        did = passages.setdefault(a, f"nqp{len(passages)}")
        queries[f"nqtrain{i}"] = q
        qrels.append((f"nqtrain{i}", did))
    lines = [json.dumps({"_id": d, "title": "", "text": t}) + "\n" for t, d in passages.items()]
    write_split(out, lines, queries, qrels)
    print(f"{out.name}: queries={len(queries)} corpus={len(lines)} dropped_test_overlap={dropped}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beir", default="data/beir")
    ap.add_argument("--out", default="data/indist")
    ap.add_argument("--extra-docs", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    beir, out = Path(args.beir).resolve(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for ds in EVAL:
        if (beir / ds).exists() and not (out / ds).exists():
            (out / ds).symlink_to(beir / ds)
    for ds in ["hotpotqa", "fever"]:
        beir_train(beir / ds, out / f"{ds}-train", args.extra_docs, args.seed)
    nq_train(out / "nq-train", beir / "nq" / "queries.jsonl")


if __name__ == "__main__":
    main()
