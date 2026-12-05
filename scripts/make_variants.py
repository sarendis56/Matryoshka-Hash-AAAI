"""Write the paper's variant configs (ablations, sensitivity, seeds, backbones) to configs/variants/.

Each variant is one of the three base configs with only the listed keys changed.
Stage II variants need the Stage I checkpoint named in their ``init_checkpoint``.
"""

from copy import deepcopy
from pathlib import Path

import yaml

OUT = Path("configs/variants")


def derive(base: dict, name: str, changes: dict) -> dict:
    cfg = deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    cfg["output_dir"] = f"outputs/variants/{name}"
    (OUT / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stage1, mhr, direct = (
        yaml.safe_load(Path(f"configs/{n}.yaml").read_text())
        for n in ("stage1_bge", "stage2_bge", "direct_nested_bge")
    )

    # Ablations of the selected model (two blocks, raw query).
    for name, changes in {
        "tanh_query": {"losses": {"query_score_transform": "tanh"}},
        "uniform_alpha": {"losses": {"granularity_weights": [1.0, 1.0, 1.0]}},
        "no_src": {"losses": {"lambda_source_code_rank_distill": 0.0}},
        "no_rel": {"losses": {"lambda_bin": 0.0}},
        "no_ce": {"losses": {"lambda_ce_distill": 0.0}},
        "no_gor": {"losses": {"lambda_gor": 0.0}},
        "no_bal": {"losses": {"lambda_bal": 0.0}},
        "depth3": {"model": {"code_adaptor_depth": 3}},
    }.items():
        derive(mhr, name, changes)

    # One-block recipe: the base of the anchor-width ablation and the sensitivity table.
    one = derive(
        mhr,
        "one_block",
        {"model": {"code_adaptor_type": "residual_mlp"}, "losses": {"query_score_transform": "tanh"}},
    )
    for name, changes in {
        "anchor_none": {"losses": {"lambda_source_code_rank_distill": 0.0}},
        "anchor_full_width": {"losses": {"source_code_distill_active_granularities": [256]}},
        "anchor_short_widths": {"losses": {"source_code_distill_active_granularities": [64, 128]}},
        **{f"alpha64_{a}": {"losses": {"granularity_weights": [a, 0.75, 1.25]}} for a in (0.5, 1.5, 2.0)},
        "alpha_uniform": {"losses": {"granularity_weights": [1.0, 1.0, 1.0]}},
        "src_x0.5": {"losses": {"lambda_source_code_rank_distill": 1.5}},
        "src_x2": {"losses": {"lambda_source_code_rank_distill": 6.0}},
        "rel_x0.5": {"losses": {"lambda_bin": 1.5}},
        "rel_x2": {"losses": {"lambda_bin": 6.0}},
        "ce_x0": {"losses": {"lambda_ce_distill": 0.0}},
        "ce_x2": {"losses": {"lambda_ce_distill": 1.0}},
        "gor_x0": {"losses": {"lambda_gor": 0.0}},
        "gor_x2": {"losses": {"lambda_gor": 2.0}},
        "bal_x0": {"losses": {"lambda_bal": 0.0}},
        "anchor_temperature_x2": {"losses": {"source_code_distill_temperature": 0.2}},
        "hidden128": {"model": {"code_adaptor_hidden_dim": 128}},
        "hidden512": {"model": {"code_adaptor_hidden_dim": 512}},
        "widths_64_256": {
            "model": {"granularities": [64, 256]},
            "losses": {"granularity_weights": [1.0, 1.25], "gor_granularity_weights": [1.0, 0.0]},
        },
        "widths_32_64_128_256": {
            "model": {"granularities": [32, 64, 128, 256]},
            "losses": {
                "granularity_weights": [1.0, 1.0, 0.75, 1.25],
                "gor_granularity_weights": [1.0, 1.0, 0.5, 0.0],
            },
        },
        "sequential_widths": {
            "stages": {"progressive_ranking_widths": [128, 64]},
            "losses": {"source_code_distill_granularity_weights": [0.0, 1.5, 1.5]},
        },
    }.items():
        derive(one, name, changes)

    # Controlled MRL: direct nesting trained on relaxed codes, binarized only at search time.
    derive(direct, "mrl_relaxed", {"losses": {"asymmetric_ranking": False}})

    # Nomic backbone (set MHR_TRUST_REMOTE_CODE=1): 12-epoch Stage I, one-block Stage II.
    nomic = {
        "model": {"encoder_name": "nomic-ai/nomic-embed-text-v1.5", "pooling": "mean"},
        "data": {"query_prefix": "search_query: ", "doc_prefix": "search_document: "},
    }
    cache = "outputs/teacher_candidates/msmarco_nomic-v1.5_train-positives_ranks0-128.jsonl"
    derive(
        stage1,
        "nomic_stage1",
        {
            "model": nomic["model"],
            "optim": {"num_epochs": 12},
            "data": {**nomic["data"], "teacher_hard_negatives_path": cache},
        },
    )
    nomic_stage2 = derive(
        one,
        "nomic_stage2",
        {**nomic, "init_checkpoint": "outputs/variants/nomic_stage1/model_last.pt"},
    )

    # In-distribution supplement (data prepared by scripts/data/make_indist_data.py).
    indist = {
        "train_datasets": ["msmarco", "hotpotqa-train", "fever-train", "nq-train"],
        "data": {"data_dir": "data/indist"},
    }
    derive(one, "indist", indist)
    derive(nomic_stage2, "nomic_indist", indist)
    print(f"wrote {len(list(OUT.glob('*.yaml')))} configs to {OUT}/")


if __name__ == "__main__":
    main()
