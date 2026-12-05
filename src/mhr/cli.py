"""``mhr download``, ``mhr train`` and ``mhr eval``."""

from __future__ import annotations

from pathlib import Path

import torch
import typer
import yaml

from mhr.base.beir_download import resolve_beir_dataset_dir
from mhr.base.eval_tiers import EVAL_TIERS, resolve_eval_datasets
from mhr.base.seed import set_seed
from mhr.checkpoints import resolve_eval_checkpoint
from mhr.config import MHRConfig, load_config
from mhr.trainer import MHRTrainer

app = typer.Typer(help="Matryoshka Hash Representations (MHR) training and evaluation.")

VALID_TIERS = {*EVAL_TIERS.keys(), "custom"}


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _write_run_config_snapshot(
    cfg: MHRConfig,
    *,
    config_path: str,
    output_dir: str | Path,
    run_metadata: dict[str, object] | None = None,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "source_config": str(config_path),
        **cfg.model_dump(),
    }
    if run_metadata:
        snapshot["run_metadata"] = run_metadata
    with (out / "run_config_resolved.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot, f, sort_keys=False)


@app.command()
def train(
    config: str = typer.Option(..., "--config", "-c"),
    device: str = "auto",
    steps_per_epoch: int | None = typer.Option(
        None, "--steps-per-epoch", help="Override optim.steps_per_epoch."
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help=(
            "Continue from <output_dir>/model_last.pt (model and optimizer; the data RNG is "
            "re-seeded per epoch). Without it, training starts over and replaces the checkpoint."
        ),
    ),
    verbose: bool = typer.Option(False, "--verbose"),
    seed: int | None = typer.Option(
        None, "--seed", help="Override the seed and append _seed<N> to output_dir."
    ),
) -> None:
    cfg = load_config(config)
    if seed is not None:
        cfg.seed = seed
        cfg.output_dir = f"{cfg.output_dir}_seed{seed}"
    set_seed(cfg.seed)
    resolved_device = _resolve_device(device)
    _write_run_config_snapshot(cfg, config_path=config, output_dir=cfg.output_dir)
    print(f"Using device={resolved_device}")
    trainer = MHRTrainer(cfg, device=resolved_device, for_training=True, verbose=verbose)

    start_epoch = 0
    if resume:
        ckpt = Path(cfg.output_dir) / "model_last.pt"
        if not ckpt.exists():
            raise typer.BadParameter(
                f"--resume requires {ckpt} to exist. Run without --resume first.",
                param_hint="--resume",
            )
        start_epoch = trainer.load_for_resume(ckpt)
        if start_epoch >= cfg.optim.num_epochs:
            print(
                f"[resume] checkpoint already at epoch {start_epoch} >= "
                f"num_epochs={cfg.optim.num_epochs}; nothing to do."
            )
            return
        print(
            f"[resume] continuing from epoch {start_epoch + 1}/{cfg.optim.num_epochs} "
            f"(checkpoint={ckpt})"
        )
    else:
        # Remove any earlier checkpoint so an interrupted run cannot be evaluated by mistake.
        (Path(cfg.output_dir) / "model_last.pt").unlink(missing_ok=True)

    trainer.train(steps_per_epoch=steps_per_epoch, start_epoch=start_epoch)


@app.command()
def eval(
    config: str = typer.Option(..., "--config", "-c"),
    device: str = "auto",
    checkpoint: str | None = typer.Option(None, "--checkpoint"),
    output_dir: str | None = typer.Option(None, "--output-dir"),
    eval_dataset: str | None = typer.Option(None, "--eval-dataset"),
    eval_split: str | None = typer.Option(None, "--eval-split"),
    eval_tier: str | None = typer.Option(
        None,
        "--eval-tier",
        help=(
            "Override data.eval_dataset_tier. "
            f"Choices: {', '.join(sorted(VALID_TIERS))}. "
            "Default (None) honours the YAML."
        ),
    ),
    rerank_float_source: str | None = typer.Option(
        None,
        "--rerank-float-source",
        help="Override eval.rerank_float_source: backbone | trained.",
    ),
    cascade: bool | None = typer.Option(
        None,
        "--cascade/--no-cascade",
        help="Override eval.cascade without changing the training config.",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Match a `mhr train --seed <N>` run (resolves <output_dir>_seed<N>).",
    ),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    cfg = load_config(config)
    if seed is not None:
        cfg.seed = seed
        cfg.output_dir = f"{cfg.output_dir}_seed{seed}"
    checkpoint_output_dir = cfg.output_dir
    if eval_tier is not None:
        if eval_tier not in VALID_TIERS:
            raise typer.BadParameter(
                f"Unknown tier '{eval_tier}'. Choices: {', '.join(sorted(VALID_TIERS))}.",
                param_hint="--eval-tier",
            )
        cfg.data.eval_dataset_tier = eval_tier
    if rerank_float_source is not None:
        if rerank_float_source not in {"backbone", "trained"}:
            raise typer.BadParameter(
                "Expected 'backbone' or 'trained'.", param_hint="--rerank-float-source"
            )
        cfg.eval.rerank_float_source = rerank_float_source  # type: ignore[assignment]
    if cascade is not None:
        cfg.eval.cascade = cascade
    try:
        checkpoint_path = resolve_eval_checkpoint(checkpoint_output_dir, checkpoint)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc), param_hint="--checkpoint") from exc
    if output_dir is not None:
        cfg.output_dir = output_dir
    set_seed(cfg.seed)
    resolved_device = _resolve_device(device)
    _write_run_config_snapshot(
        cfg,
        config_path=config,
        output_dir=cfg.output_dir,
        run_metadata={"checkpoint": str(checkpoint_path)},
    )
    print(f"[eval] using checkpoint: {checkpoint_path}")

    if eval_dataset is not None:
        target_datasets = [eval_dataset]
    else:
        target_datasets = resolve_eval_datasets(cfg.data)

    for ds in target_datasets:
        cfg.data.dataset = ds
        if eval_split is not None:
            cfg.data.eval_split = eval_split
        trainer = MHRTrainer(cfg, device=resolved_device, for_training=False, verbose=verbose)
        trainer.load_checkpoint(checkpoint_path)
        print(
            f"=== Evaluating dataset={ds} split={cfg.data.eval_split} device={resolved_device} ==="
        )
        trainer.evaluate()

@app.command()
def download(
    datasets: list[str] = typer.Argument(None, help="BEIR names. Default: MS MARCO and the seven."),
    data_dir: str = "data/beir",
) -> None:
    """Download BEIR datasets (some scripts read the files directly, so fetch them first)."""
    for name in datasets or ["msmarco", *EVAL_TIERS["large"]]:
        print(resolve_beir_dataset_dir(name, data_dir))


if __name__ == "__main__":
    app()
