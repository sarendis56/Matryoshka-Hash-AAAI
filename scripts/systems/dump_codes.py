"""Dump MHR query floats, packed doc codes and qrels for speed micro-benchmarks."""
import json
from pathlib import Path
import numpy as np
from mhr.fast_eval import QrelsOnly, adapt, cached_z0, frozen_fingerprint, light_trainer
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import load_config

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("datasets", nargs="+")
ap.add_argument("--config", required=True, help="run config; checkpoint = output_dir/model_last.pt unless --checkpoint")
ap.add_argument("--checkpoint", default=None, help="explicit checkpoint override (must exist)")
args = ap.parse_args()
out = Path(args.out)
for ds in args.datasets:
    cfg = load_config(args.config)
    cfg.data.dataset = ds
    cfg.output_dir = "outputs/z0_cache/_scratch"
    tr = light_trainer(cfg, "cuda:0"); tr.load_checkpoint(resolve_eval_checkpoint(cfg.output_dir, override=args.checkpoint)); tr.model.eval()
    tr.data = QrelsOnly(cfg.data.data_dir, ds, cfg.data.eval_split)
    fp = frozen_fingerprint(tr.model)
    qids, zq = cached_z0(tr, "query", Path("outputs/z0_cache"), fp)
    dids, zd = cached_z0(tr, "doc", Path("outputs/z0_cache"), fp)
    np.save(out / f"{ds}_q.npy", adapt(tr, zq).cpu().numpy().astype(np.float32))
    np.save(out / f"{ds}_packed.npy", np.packbits((adapt(tr, zd) >= 0).cpu().numpy(), axis=1))
    (out / f"{ds}_meta.json").write_text(json.dumps({"qids": list(qids), "dids": list(dids), "qrels": tr.data.eval_qrels}))
    print(ds, "done", flush=True)
