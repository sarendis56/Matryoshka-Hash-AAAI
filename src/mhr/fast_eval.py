"""Fast deployed-score eval for Stage-II checkpoints over a frozen Stage-I model.

Stage II only trains the code adaptor, so the encoder + hash-head logits z0 are
identical across every Stage-II run sharing a Stage-I source. We cache z0 once
per (frozen-parameter fingerprint, dataset, side) and apply each adaptor to it,
reproducing ``mhr eval``'s ``binary_asym_*`` metrics in minutes instead of hours.
Also dumps per-query NDCG@10 / Recall@100 for paired significance tests (``mhr.stats``).

  python -m mhr.fast_eval --config <cfg> --checkpoint <stage2 ckpt> [--datasets ...] [--out ...]

ponytail: asymmetric deployed metrics only; symmetric/hybrid/float rows stay in `mhr eval`.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import itertools
import json
from pathlib import Path

import pytrec_eval
import torch
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from transformers import AutoTokenizer

from mhr.config import load_config
from mhr.data import MHRDataModule
from mhr.source_data import iter_corpus
from mhr.trainer import MHRTrainer

DATASETS = ["quora", "nq", "hotpotqa", "dbpedia-entity", "fever", "trec-covid", "climate-fever"]


def frozen_fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha1()
    for name, p in sorted(model.state_dict().items()):
        if name.startswith("code_adaptor"):
            continue
        h.update(name.encode())
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


@torch.no_grad()
def cached_z0(trainer: MHRTrainer, side: str, cache_dir: Path, fp: str) -> tuple[list[str], torch.Tensor]:
    path = cache_path(cache_dir, fp, trainer.cfg, side)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one builder per cache entry; others wait then load
        if path.exists():
            blob = torch.load(path, weights_only=False)
            return blob["ids"], blob["z0"]
        return _build_z0(trainer, side, path)


def _build_z0(trainer: MHRTrainer, side: str, path: Path) -> tuple[list[str], torch.Tensor]:
    """Stream the corpus (or queries) from disk: ~2 GB RAM instead of the data module's ~45 GB
    (corpus dict + text copy + corpus-wide 512-column token tensors on FEVER)."""
    cfg = trainer.cfg
    tok = AutoTokenizer.from_pretrained(cfg.model.encoder_name)
    ds_dir = Path(cfg.data.data_dir) / cfg.data.dataset
    if side == "query":
        qrels = set(trainer.data.eval_qrels)
        rows = ((r["_id"], cfg.data.query_prefix + r["text"]) for r in map(json.loads, open(ds_dir / "queries.jsonl"))
                if r["_id"] in qrels)
        max_len, chunk = cfg.optim.max_query_length, 1_000_000
    else:
        rows = ((i, cfg.data.doc_prefix + t) for i, t in iter_corpus(ds_dir / "corpus.jsonl"))
        max_len, chunk = cfg.optim.max_doc_length, 100_000
    ids, chunks = [], []
    for block in iter(lambda: list(itertools.islice(rows, chunk)), []):
        enc = tok([t for _, t in block], padding=False, truncation=True, max_length=max_len)["input_ids"]
        order = sorted(range(len(block)), key=lambda i: len(enc[i]))  # length bucketing within the chunk
        bs = trainer._eval_batch_size()
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            batch = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt")
            with trainer._eval_autocast():
                emb = trainer.model.encode(
                    input_ids=batch["input_ids"].to(trainer.device),
                    attention_mask=batch["attention_mask"].to(trainer.device),
                )
                z0 = trainer.model.base_binary_logits(emb)
            ids.extend(block[i][0] for i in idx)
            chunks.append(z0.detach().cpu())
    z0 = torch.cat(chunks)
    tmp = path.with_suffix(".tmp")
    torch.save({"ids": ids, "z0": z0}, tmp)
    tmp.rename(path)
    return ids, z0


@torch.no_grad()
def adapt(trainer: MHRTrainer, z0: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    out = torch.empty(z0.shape, dtype=torch.float32, device=trainer.device)  # no list+cat double copy
    for i in range(0, z0.shape[0], chunk):
        with trainer._eval_autocast():
            out[i : i + chunk] = trainer.model.code_adaptor(z0[i : i + chunk].to(trainer.device)).float()
    return out


def hard_sign_(z: torch.Tensor) -> torch.Tensor:
    """In-place hard_hash_from_logits (0 -> +1) without the ones_like/where copies."""
    return z.ge_(0).mul_(2).sub_(1)


class QrelsOnly:
    """Stand-in data module when z0 is cached: the eval needs qrels, not corpus text (saves ~30 GB RAM)."""

    def __init__(self, data_dir: str, dataset: str, split: str) -> None:
        loader = GenericDataLoader(data_folder=f"{data_dir}/{dataset}")
        loader.qrels_file = f"{loader.qrels_folder}/{split}.tsv"
        loader._load_qrels()
        self.eval_qrels = loader.qrels


def light_trainer(cfg, device: str) -> MHRTrainer:
    build = MHRTrainer._build_train_data_module
    MHRTrainer._build_train_data_module = lambda self, ds, for_training: None  # type: ignore[method-assign]
    try:
        return MHRTrainer(cfg, device=device, for_training=False)
    finally:
        MHRTrainer._build_train_data_module = build  # type: ignore[method-assign]


def cache_path(cache_dir: Path, fp: str, cfg, side: str) -> Path:
    return cache_dir / f"{fp}_{cfg.data.dataset}_{cfg.data.eval_split}_{side}.pt"


def per_query(qrels: dict, results: dict) -> dict[str, dict[str, float]]:
    # Mirror BEIR's ignore_identical_ids so per-query means match the aggregate.
    results = {q: {d: s for d, s in r.items() if d != q} for q, r in results.items()}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
    top10 = {q: dict(sorted(r.items(), key=lambda x: -x[1])[:10]) for q, r in results.items()}
    rr = pytrec_eval.RelevanceEvaluator(qrels, {"recip_rank"}).evaluate(top10)  # MRR@10 (MS MARCO metric)
    return {q: {"ndcg@10": v["ndcg_cut_10"], "recall@100": v["recall_100"], "mrr@10": rr[q]["recip_rank"]}
            for q, v in ev.evaluate(results).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache-dir", default="outputs/z0_cache")
    ap.add_argument("--out", help="output json (default: <ckpt dir>/fast_eval.json)")
    ap.add_argument("--split", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.split:
        cfg.data.eval_split = args.split
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out or Path(args.checkpoint).parent / "fast_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(out_path.read_text()) if out_path.exists() else {}

    for ds in args.datasets:
        cfg.data.dataset = ds
        cfg.output_dir = str(cache_dir / "_scratch")
        trainer = light_trainer(cfg, args.device)
        trainer.load_checkpoint(args.checkpoint)
        trainer.model.eval()
        fp = frozen_fingerprint(trainer.model)
        trainer.data = QrelsOnly(cfg.data.data_dir, ds, cfg.data.eval_split)
        qids, zq = cached_z0(trainer, "query", cache_dir, fp)
        dids, zd = cached_z0(trainer, "doc", cache_dir, fp)
        assert len(set(dids)) == len(dids) and set(qids) <= set(trainer.data.eval_qrels)
        q = adapt(trainer, zq)
        d = hard_sign_(adapt(trainer, zd))
        del zd
        entry: dict[str, object] = {"frozen_fingerprint": fp, "checkpoint": args.checkpoint, "num_docs": len(dids)}
        for bits in cfg.model.granularities:
            vals, idx = trainer._chunked_topk(q[:, :bits], d[:, :bits], cfg.data.eval_top_k)
            results = trainer._results_from_prefetched_topk(vals, idx, qids, dids, cfg.data.eval_top_k)
            ndcg, _, recall, _ = EvaluateRetrieval.evaluate(trainer.data.eval_qrels, results, [10, 100])
            entry[str(bits)] = {
                "ndcg@10": ndcg["NDCG@10"],
                "recall@100": recall["Recall@100"],
                "per_query": per_query(trainer.data.eval_qrels, results),
            }
            print(f"{ds} {bits}b NDCG@10={ndcg['NDCG@10']:.5f} R@100={recall['Recall@100']:.5f}", flush=True)
        report[ds] = entry
        out_path.write_text(json.dumps(report))
        del trainer, q, d
        MHRDataModule._SPLIT_CACHE.clear()  # class-level corpus cache would otherwise hold every dataset
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
