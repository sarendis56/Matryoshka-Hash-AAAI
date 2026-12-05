"""Off-the-shelf Matryoshka (MRL) encoder + sign binarization at matched bytes.

For each dims m in {64,128,256} (= 8/16/32 bytes of 1-bit document codes):
  float_trunc : normalized m-dim prefix, float docs (no quantization; reference)
  hamming     : sign(query prefix) . sign(doc prefix)  (symmetric binary MRL)
  asym        : continuous query prefix . sign(doc prefix)  (MHR's deployment protocol)
plus the full-dimension float model. Document embeddings are cached as fp16 .npy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from beir.datasets.data_loader import GenericDataLoader
from sentence_transformers import SentenceTransformer

from mhr.search.binary_mrl import DATASETS, MODELS, chunked, encode, evaluate
from mhr.source_data import iter_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--dims", nargs="+", type=int, default=[64, 128, 256])
    ap.add_argument("--data-dir", default="data/beir")
    ap.add_argument("--emb-dir", default="outputs/baseline_emb")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    hf_id, qp, dp, layer_norm = MODELS[args.model]
    model = SentenceTransformer(hf_id, trust_remote_code=True, device="cuda")
    model.max_seq_length = 512
    model.half()
    emb_dir = Path(args.emb_dir) / args.model
    emb_dir.mkdir(parents=True, exist_ok=True)
    out = Path(args.out or f"outputs/results/mrl_sign_{args.model}.json")
    report = json.loads(out.read_text()) if out.exists() else {}

    for ds in args.datasets:
        if ds in report:
            continue
        loader = GenericDataLoader(f"{args.data_dir}/{ds}")
        loader.qrels_file = f"{loader.qrels_folder}/{args.split}.tsv"
        loader._load_qrels()
        qrels = loader.qrels
        qrows = ((r["_id"], qp + r["text"]) for r in map(json.loads, open(f"{args.data_dir}/{ds}/queries.jsonl"))
                 if r["_id"] in qrels)
        drows = ((i, dp + t) for i, t in iter_corpus(Path(f"{args.data_dir}/{ds}/corpus.jsonl")))
        dids, D = encode(model, drows, emb_dir / f"{ds}_doc.npy", args.batch_size)
        tag = ds if args.split == "test" else f"{ds}_{args.split}"  # query set depends on the split
        qids, Q = encode(model, qrows, emb_dir / f"{tag}_query.npy", args.batch_size)
        (emb_dir / f"{tag}_ids.json").write_text(json.dumps({"dids": dids, "qids": qids}))
        D, Q = torch.from_numpy(D), torch.from_numpy(Q).cuda()  # 5M-doc matrices stay on CPU
        unit = lambda x: F.normalize(x, dim=-1)  # noqa: E731
        if layer_norm:
            D = chunked(lambda x: F.layer_norm(x, (x.shape[1],)), D)
            Q = chunked(lambda x: F.layer_norm(x, (x.shape[1],)), Q)
        entry = {"full_float": evaluate(chunked(unit, Q), chunked(unit, D), qids, dids, qrels),
                 "full_dim": int(D.shape[1]), "num_docs": len(dids)}
        for m in args.dims:
            q = F.normalize(Q[:, :m].float(), dim=-1)
            d_float = chunked(unit, D[:, :m])
            d_sign = chunked(lambda x: torch.where(x >= 0, 1.0, -1.0), D[:, :m])
            entry[str(m)] = {
                "float_trunc": evaluate(q.half(), d_float, qids, dids, qrels),
                "hamming": evaluate(torch.where(q >= 0, 1.0, -1.0).half(), d_sign, qids, dids, qrels),
                "asym": evaluate(q.half(), d_sign, qids, dids, qrels),
            }
            del d_float, d_sign
            print(ds, m, json.dumps(entry[str(m)]), flush=True)
        report[ds] = entry
        out.write_text(json.dumps(report, indent=1))
        del D, Q
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
