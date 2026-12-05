# Matryoshka Hash Representations

Code for **Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval** (Peichun Hua and Yunming Xiao, AAAI 2027).

MHR learns one 256-bit document code whose 64-, 128- and 256-bit prefixes are all searchable, so a corpus can be served at 8, 16 or 32 bytes per document without re-encoding. Training has two stages. Stage I adapts BGE-base with LoRA and learns a full-width binary code. Stage II freezes that model and trains a small residual adaptor that organises the code into useful prefixes. Documents are stored at one bit per coordinate, queries keep their continuous logits, and search runs on FAISS FastScan.

Trained on MS MARCO only and evaluated zero-shot on seven BEIR datasets (NDCG@10 / Recall@100):

| Method | 8 B | 16 B | 32 B |
|---|---|---|---|
| OPQ | .166 / .337 | .355 / .536 | .507 / .648 |
| JPQ-FT | .217 / .342 | .404 / .537 | .524 / .638 |
| **MHR** | **.376 / .518** | **.502 / .616** | **.556 / .653** |

The float BGE retriever reaches .637 / .720.

## Setup

You need [uv](https://docs.astral.sh/uv/), Linux and an NVIDIA GPU. The paper used one A100 80 GB; Stage I takes about 29 GPU-hours and Stage II about 2.

```bash
uv sync
uv run mhr download      # MS MARCO and the seven evaluation datasets, into data/beir
```

Models are fetched from Hugging Face on first use. All commands are run from the repository root.

## Reproducing the main result

```bash
# 1. For each MS MARCO training query, cache the frozen teacher's top 128 training passages.
uv run python scripts/data/mine_teacher_candidates.py --config configs/stage1_bge.yaml \
    --start-rank 0 --end-rank 128 --corpus-scope train-positives \
    --out outputs/teacher_candidates/msmarco_bge-base_train-positives_ranks0-128.jsonl

# 2. Stage I, then Stage II.
uv run mhr train -c configs/stage1_bge.yaml
uv run mhr train -c configs/stage2_bge.yaml

# 3. Evaluate on the seven datasets.
uv run mhr eval -c configs/stage2_bge.yaml
```

Each run writes its checkpoint (`model_last.pt`), resolved configuration and metrics to the `output_dir` named in the config. `--resume` continues an interrupted training run and `--device cuda:1` selects a GPU.

Evaluation writes one `eval_metrics_<dataset>.json` per dataset. The paper's MHR numbers are the `binary_asym_*` metrics at 64, 128 and 256 bits (continuous query against binary documents). To evaluate another checkpoint, add `--checkpoint path/to/model_last.pt`; `--eval-dataset <name>` restricts the run to one dataset. Expect differences of a few thousandths between machines.

To check an installation in a few minutes, train for a handful of steps on SciFact. The resulting metrics are meaningless.

```bash
uv run mhr download scifact
uv run python scripts/data/mine_teacher_candidates.py --config configs/smoke/stage1.yaml \
    --start-rank 0 --end-rank 128 --corpus-scope train-positives \
    --out outputs/teacher_candidates_scifact.jsonl
uv run mhr train -c configs/smoke/stage1.yaml
uv run mhr train -c configs/smoke/stage2.yaml
uv run mhr eval -c configs/smoke/stage2.yaml
```

## Other experiments

Run a script with `--help` or read its header for its options.

**Model variants.** `uv run python scripts/make_variants.py` writes the ablation, sensitivity, controlled-MRL, nomic-backbone and in-distribution configs to `configs/variants/`. Train and evaluate them like the main configs, and use `--seed` for seed runs. `configs/direct_nested_bge.yaml` is the direct nested training baseline. The nomic variants need `MHR_TRUST_REMOTE_CODE=1` and their own teacher candidates. The in-distribution variants need data from `scripts/data/make_indist_data.py`.

**Quantizer baselines** (`scripts/baselines/`). The source-fitted methods use 20,000 random MS MARCO passages: `make_source_samples.py` writes the samples and `--source-floats` selects one.

| Script | Methods |
|---|---|
| `mhr_paper_baselines.py`, `merge_mhr_paper_baselines.py` | PQ, OPQ, SRP-LSH, Super-Bit |
| `mhr_itq_baseline.py` | ITQ, PCA-RR |
| `mhr_rabitq_quality.py` | RaBitQ |
| `mhr_jpq_baseline.py` with `configs/jpq/` (usage in the header) | JPQ-FT, JPQ-Nested |
| `jpq_msmarco_stream_eval.py` | JPQ on MS MARCO dev |
| `mrl_sign_baseline.py`, `mrl_center.py` | binarized Matryoshka embeddings |

**Search systems** (`scripts/systems/`).

| Script | Experiment |
|---|---|
| `mhr_speed_breakdown.py` | FastScan latency (the paper uses `--implem 15 --threads 1`) |
| `mhr_ivf_multidataset.py` | IVF search |
| `mhr_rerank_sweep.py` | coarse search with float reranking |
| `dump_codes.py`, then `run_cascade.py` and `faiss_kernels.py` | popcount prefix cascade (needs AVX-512) |
| `prefix_cascade_bench.py` | cascade quality and latency sweep |
| `mhr_leann_hnsw_compare.py` | LEANN graph pruning |

The LEANN comparison needs a build of [LEANN](https://github.com/yichuan-w/LEANN) at commit `7a34d885` (Faiss submodule `f7082dc4`) with `patches/leann_hnsw_dual_query.patch` applied.

**Analysis.** `uv run python -m mhr.fast_eval` caches the Stage I outputs so that many Stage II variants can be scored quickly, with per-query results. `scripts/analysis/summarize.py` tabulates those results and runs paired bootstrap tests, `bootstrap_jpq_beir13.py` compares them with JPQ, and the `theory_*.py` scripts reproduce the appendix analyses.

## Layout

```
configs/    training and evaluation configs (smoke/ for quick checks, jpq/ for the baseline)
src/mhr/    model, losses, trainer, evaluation and search kernels
scripts/    data preparation, baselines, systems and analysis experiments
patches/    LEANN patch
tests/      unit tests (uv run pytest)
```

## Citation

```bibtex
@inproceedings{hua2027matryoshka,
  title     = {Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval},
  author    = {Hua, Peichun and Xiao, Yunming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT. See [LICENSE](LICENSE).
