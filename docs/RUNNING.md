# Running Medha

The code picks the device itself (CUDA → Apple MPS → CPU) and, on a GPU, places each model with
`medha/compute/memory.py`: 16-bit when it fits, NF4 (QLoRA) otherwise, the same for training, judging and serving.

## On a laptop (CPU or Apple Silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                     # add ".[models]" for transformers, ".[mac]" for MLX
python -m pytest -q                          # ~10 minutes on a CPU
python scripts/run/run_cac.py --preset smoke --seeds 0 --out /tmp/cac_smoke
python scripts/run/diagnose_leads.py --arm ladder-w1-hier-finish-new --seeds 0 --cycles 40 --out /tmp/ladder
python scripts/eval/cost_per_level.py /tmp/ladder --arms ladder-w1-hier-finish-new --seeds 0 0 --max-depth 96
```

Several CPU runs at once: cap the number by measured memory per process (a ladder run stays well under 1 GB).

## On free GPUs (Kaggle, then Colab)

Through the GitHub workflow `gpu-run`: `check` (free, nothing starts), `launch`, then `collect` when the kernel ends.
Results land on the orphan branch `gpu-results`. Full steps, secrets and limits: [`GPU_KAGGLE_COLAB.md`](GPU_KAGGLE_COLAB.md).

```bash
python scripts/infra/gpu_run.py check --rung listfn-bases        # what it costs, whether it fits a 12 h Kaggle session
```

## On GitHub runners (CPU studies with many seeds)

The `ladder` and `leads` workflows run arms × seeds in parallel and write to `ladder-results` / `lead-results`; the
registered judges read them (`scripts/eval/judge_ladder.py`, `scripts/eval/ablate_report.py`).

## Where to run what

See [`WHERE_TO_RUN.md`](WHERE_TO_RUN.md) for the flavour table and [`VALIDATION_AT_SCALE.md`](VALIDATION_AT_SCALE.md) for
the CPS/CSE benches on a pretrained model.
