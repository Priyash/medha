# Medha (मेधा)

*Medha* is Sanskrit for the faculty of intellect and memory that retains what is learned.

Medha is a research testbed for **systems that improve themselves against an exact verifier**. It has three lines of work:

| line | question | where |
|---|---|---|
| **CAC**, certified abstraction compounding | Does what a solver learns from its own verified programs make the next, harder task cheaper, and does it generalise beyond what it was taught? | `medha/compounding/` |
| **CPS**, certified pattern-separated slots | Can a model write new facts into its weights one after another without damaging what it knew? | `medha/cortex/`, `medha/consolidation/`, `medha/hippocampus/` |
| **CSE**, certified self-evolution | Can it decide by itself what to learn, test each write, and undo it exactly? | `medha/evolution/`, `medha/autonomy/`, `medha/safety/` |

**Where the research stands** is in [`research/FRONTIER_REVIEW.md`](research/FRONTIER_REVIEW.md), reviewed the way a lab would review it. In short, the engineering and the experimental hygiene are strong, but the scientific claim is still exploratory. Strong here means pre-registered judges, paired seeds, a calibrated cost model and runs from 4B to 32B on free GPUs. The strongest results so far are about worlds this project built, and the model-level result that generalises beyond its training corpus is still a single run.

## Results so far (each with its caveat)

- **CAC, compounding in a built world.** In the ladder world, the price per level stayed roughly flat from level 1 to 84.7 (slope +0.018 [+0.015, +0.021], retention 0.97; pre-registered `confirm4`, 20 seeds, `research/UNBOUNDED.md` section 19).
  - The world is a single chain where each level is the previous one plus one step.
  - With 4 or 8 chains, or with random tasks, the effect disappears.
- **CAC, routines with parameters (14 Dec).** The mechanism was built and tested, but it had nothing to act on: the shared structure first appears deeper than the loop can climb (section 20b).
  - This is the same wall the 13 Dec miners hit: a learner that abstracts only what it has solved cannot reach structure that first appears beyond its frontier.
- **CAC, expert iteration into the weights.** A Qwen3-4B student distilled from the system's verified programs solved 0.56 of fresh tasks, against 0.11 for its base and 0.22 for a control distilled from random programs.
  - Over three generations, the gain was mostly recall: on tasks no training program computes, the students solved 1–2 of 30.
  - The 14 Dec generalisation study (`selfteach5-*`, three 14B families) is built to settle this.
- **CPS (1.2M-parameter test bench, synthetic facts, 6 seeds):**
  - Facts kept after 100 sequential writes: 0.996 ± 0.004.
  - Old knowledge kept: 0.971, against 0.158 for LoRA + replay.
  - Every prompt in the bank stays bit-identical (`tests/test_certified_slots.py`).
  - On Qwen3-4B, subject-keyed slots kept every write but generalised to 0 of the new phrasings (`facts-subject` rung).
- **CSE (synthetic stream, 3 seeds):**
  - True facts learned: 73.8%, against 41.7% for writing everything.
  - Rumours adopted: 0%, against 44%.

The result files from before 14 Dec 2026 are kept under the git tag `archive/pre-restructure-2026-12-14` (see `results/README.md`).

## Repository layout

```
medha/                 the library (see docs/REPO_MAP.md for every module)
  compounding/         CAC: DSL and worlds, the loop, symbolic search and library, solver, backends, expert iteration,
                       self-play (proposer.py, rl.py: GRPO, selfplay.py, ttt.py), external benchmarks
  compute/             model registry, memory planner (16-bit / NF4), cost model, GPU rungs (plan.py), Kaggle/Colab runners
  cortex/ hippocampus/ consolidation/ experiments/      CPS and CSE on test-bench and pretrained models
  autonomy/ curriculum/ evolution/ grounding/ verification/ safety/ privacy/ inference/ world/ utils/
  stats.py             the statistics every verdict uses
scripts/
  run/                 produce results: run_selfplay, run_selfteach, run_compile, run_cac, cac_gate, validate_at_scale,
                       ablate_leads, diagnose_leads
  eval/                judge them: judge_selfplay, selfplay_report, judge_ttt, judge_students, bench_listfn,
                       selfteach_report, student_report, judge_ladder, cost_per_level, ablate_report, diagnose_report,
                       diagnose_long, canary_check
  infra/               run them somewhere: gpu_run (Kaggle -> Colab), gpu_probe, hf_job (profiles, estimates),
                       fetch_list_functions, repo_map
  analysis/            study-specific diagnostics behind registered results (13-14 Dec)
research/              the lab notebook: FRONTIER_REVIEW.md (status and plan), UNBOUNDED.md (pre-registrations and
                       results, in order), LEADS.md (the lead-by-lead record); archive/ (older reports and notes)
docs/                  how to run things: RUNNING.md, GPU_KAGGLE_COLAB.md, WHERE_TO_RUN.md, VALIDATION_AT_SCALE.md,
                       ARCHITECTURE.md, REPO_MAP.md, experiments/ (older pre-registrations)
infra/hf/              measured workload profiles and calibration for the cost model
tests/                 the test suite (pytest), including every judge's rules on made-up data
results/               run outputs, never committed (results/README.md says where finished results live)
```

## Quick start

```bash
pip install -e ".[dev]"            # torch + pytest; add [models] for transformers, [gpu] for vLLM/peft/bitsandbytes
python -m pytest -q                 # the whole suite, on a CPU, ~10 minutes
python scripts/run/run_cac.py --preset smoke --seeds 0 --out /tmp/cac_smoke      # the CAC loop end to end, no model

# a ladder arm on the CPU, as the GitHub `ladder` workflow runs it
python scripts/run/diagnose_leads.py --arm ladder-w1-hier-finish-new --seeds 0 --cycles 40 --out /tmp/ladder

# what a GPU rung costs and whether it fits a free Kaggle session (nothing is started)
python scripts/infra/gpu_run.py check --rung selfteach5-s1
```

GPU runs go through the GitHub workflow `gpu-run` (launch → collect), which tries Kaggle's free T4s first and Colab second; the steps are in [`docs/GPU_KAGGLE_COLAB.md`](docs/GPU_KAGGLE_COLAB.md). The memory planner (`medha/compute/memory.py`) places each model: 16-bit when training and serving fit, otherwise NF4 (QLoRA) for training, judging and serving alike. Qwen3-14B, Qwen2.5-Coder-14B and Phi-4 run on two T4s that way. Run the `selfteach-14b-canary` rung before any long 14B run.

## The next runs, in order (research/FRONTIER_REVIEW.md, section 4)

0. Fetch the external yardstick once, where github.com is reachable, and commit it: `python scripts/infra/fetch_list_functions.py`. The rungs below read `data/list_functions`.
1. `listfn-bases`: the yardstick on every base model.
2. `selfplay-canary`, then `selfplay-4b-s1`, `-s2`, `-s3`: the self-play study, where the model proposes tasks and GRPO learns from the verifier (registered in `research/UNBOUNDED.md` section 21). Read it with `scripts/eval/selfplay_report.py`.
3. `selfplay-qwen3-14b-s1`, `selfplay-qwen25-coder-14b-s1` and `selfplay-phi4-14b-s1`: the replication across 14B families. Run `selfteach-14b-canary` first if the 14B path has not run yet.
4. `selfteach5-s1`, `-s2`, `-s3` and `ttt-4b`: the expert-iteration generalisation study and the test-time training pilot.

## License

Apache 2.0 (`LICENSE`). Security reporting: `SECURITY.md`.
