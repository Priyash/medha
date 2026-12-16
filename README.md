# Medha (मेधा)

*Medha* is Sanskrit for the faculty of intellect and memory that retains what is learned.

Medha is a research codebase for **machine learning where an exact checker is the only teacher**. A program either passes
the checker or it does not, so a gain cannot come from a lenient judge.

## Results

- **A new upper bound for the first autocorrelation inequality: C ≤ 1.5027841281** (16 Dec 2026), below TTT-Discover's 1.50286. Certified exactly; it refines AlphaEvolve V2's construction with a CPU optimiser. Write-up, certificate and reproduction: [`docs/RESULTS_6_2.md`](docs/RESULTS_6_2.md).
- **Problem 6.6: C ≥ 0.395713540571** (16 Dec 2026), certified exactly, from scratch on a CPU. The comparison with the published 0.37 is on hold: under the paper's stated definition the published arcsine construction gives only 1/π, so Barnard-Steinerberger's exact theorem must be checked first. Write-up and scope: [`docs/RESULTS_6_6.md`](docs/RESULTS_6_6.md).

## Tracks

| track | question | status |
|---|---|---|
| **Discovery** | Can a small open model, inside an evolutionary search with an exact scorer, find programs and constructions that match or beat published results, at a small fraction of AlphaEvolve's cost? | papers in `research/paper/`; digests and a registration come before any code (`medha/discovery/`) |
| **RL science** | Does reinforcement learning with verifiable rewards teach a model new skills, or only sharpen skills it already has? The task world knows the ground-truth program for every task, so this can be answered under control. | papers in `research/paper/`; registration next (`medha/rlscience/`) |
| **Self-play study 1** | Does GRPO on self-proposed tasks beat GRPO on world tasks? | registered (`research/UNBOUNDED.md` 21-21e); the 15 Dec pilot had 62% of updates with no gradient, so the **signal census** of four bases runs first |

Every study before these (compounding libraries, certified memory slots, self-directed consolidation) is in the tag
`archive/cac-cps-cse-2026-12-15`, with its records in `research/archive/`.

## Layout

```
medha/
  core/        sandbox (runs and checks untrusted programs), LLM backends (HF, vLLM), vLLM rollout server, GRPO,
               statistics, the open-licence gate
  tasks/       the task world with ground truth (dsl.py), BIG-bench list_functions, the solver, the graded reward, judging
  selfplay/    self-play study 1: proposer and loop
  compute/     model registry, memory planner (16-bit or NF4 per model and GPU), cost model, the rungs (plan.py) and the
               live list (studies.py), Kaggle / Colab / HF Jobs runners
scripts/
  run/         run_selfplay
  eval/        census, judge_selfplay, rejudge_persample, selfplay_report, canary_check
  analysis/    selfplay_logs
  infra/       gpu_run (Kaggle, then Colab), hf_job (paid GPUs), gpu_probe, auto_collect, fetch_list_functions, repo_map
research/      UNBOUNDED.md (registrations and results, in order), digests/ (papers read end to end), paper/ (the PDFs),
               archive/ (earlier records)
docs/          RUNS.md (the live rungs, generated), GPU_KAGGLE_COLAB.md, GPU_ON_HF_JOBS.md, REPO_MAP.md (every module)
tests/         the test suite (about a minute on a CPU)
```

## Quick start

```bash
pip install -e ".[dev]"             # torch + pytest; add [models] for transformers, [gpu] for vLLM, peft, bitsandbytes
python -m pytest -q                  # the whole suite on a CPU
python scripts/infra/gpu_run.py check --rung census      # whether a rung fits each GPU and what it costs (nothing starts)
```

GPU runs go through the GitHub workflow `gpu-run`. It tries Kaggle's free T4s first and Colab second
([`docs/GPU_KAGGLE_COLAB.md`](docs/GPU_KAGGLE_COLAB.md)). Paid A100s go through `gpu-hf`
([`docs/GPU_ON_HF_JOBS.md`](docs/GPU_ON_HF_JOBS.md)). Finished Kaggle runs are collected to the `gpu-results` branch every 20
minutes.

The live rungs, in order, with what each result decides, are in [`docs/RUNS.md`](docs/RUNS.md). That file is generated from
`medha/compute/studies.py`, the only list to edit. The `gpu-run` dropdown shows exactly that list; any other rung can be
launched by name with `other` and `rung_other`.

## License

Apache 2.0 (`LICENSE`). Security reporting: `SECURITY.md`.
