# CAC Stage 1: does each new skill get cheaper to learn?

**Certified Abstraction Compounding (CAC)** is the primary lead from the research report *Unbounded self-evolving intelligence* (29 Nov 2026). Stage 1 tests its central claim on list-program synthesis: a loop that mines abstractions and admits them under ground truth makes later tasks cheaper to solve. Code: `medha/compounding/`, runner: `scripts/run/run_cac.py`.

This file is the **pre-registration**. It was written before any real-model run. Do not change the hypotheses or endpoints after seeing results; record any deviation at the bottom.

## Design

**Domain.** Each task is a hidden composition of 12 list primitives (add, multiply, filter, sort, take, cumsum, ...), with depth 1–8.
- The solver sees 4 input/output examples and must write `solve(xs)`.
- Correctness is checked only by executing the code on 8 hidden tests in a sandbox. No model judges.
- The space is combinatorially unbounded, so the domain cannot be exhausted.

**Cycle (one wake–sleep round).**
1. **Wake.** Solve 24–48 training tasks at the *frontier*: depths the solver currently solves 10–60% of the time, plus the next depth up.
2. **Sleep.**
   - The model proposes helper functions from its verified solutions.
   - A helper is admitted only if, on a fresh *validation* stream the miner never saw, all three hold:
     - **safe:** it passes the sandbox's static check and runs deterministically;
     - **extends:** the solver solves at least as many validation tasks at lower total cost, with the helper's own prompt tokens included (amortised compression);
     - **used:** the solver actually calls it.
3. **Sealed evaluation.** Attempt the next 10–20 tasks of a *sealed* stream, a fixed depth mix of 2–5 that is never used for training or admission. Record each task's cost.

**Cost.** Prompt tokens plus output tokens across all sampled attempts, up to and including the first attempt that passes the hidden tests. Unsolved tasks enter at the full budget spent (censored).

**Arms.** Same backend, budgets and task streams for each.

| Arm | What it does |
| --- | --- |
| `cac` | Mine helpers, admit only those that pass the admission test. |
| `exemplars` | No abstraction. The prompt holds the 3 latest verified solutions (Voyager-style memory). |
| `everything` | Mine helpers, admit every safe one, with no extension or use test. |
| `matched` | No library and no exemplars, but compute-matched to `cac`: each cycle it may spend the tokens `cac` spent on mining and admission as extra samples on the sealed tasks. |

**Streams.** Training, validation and sealed streams use disjoint seeds: `1000·seed + 1/2/3`.

## Hypotheses and endpoints

**Primary (H1).** Fit log c(k) = α + β·log k over the sealed stream (k = 1…K in order).

| | |
| --- | --- |
| **Prediction** | β_cac < 0, with the 95% bootstrap CI below 0 in every seed, and mean β_cac < mean β_exemplars. |
| **Falsified if** | β_cac ≥ 0, or β_cac ≥ β_exemplars. Either means admitted abstractions do not make later tasks cheaper than plain example memory does. |

**Secondary endpoints.**
- **H2.** Metaproductivity elasticity > 0 over cycles 5–20. Elasticity = the slope of log(admitted helpers per 1M tokens) against log(library size).
- **H3.** Non-saturation: the sealed solve-rate gain in cycles 11–20 is at least 50% of the gain in cycles 1–10.
- **H4.** `everything` has a higher β than `cac`. Bloat costs tokens, so admission must matter.
- **H5 (anti-sharpening check, Colab main run only).** On 50 sealed depth-5 tasks after cycle 20, pass@64 with the library exceeds the base model's pass@64 without it. If not, gains are only sharpening, as in Yue et al. 2025.

**Analysis.** Mean β over seeds is reported with per-seed bootstrap CIs (`scripts/run/run_cac.py --report`). No outlier removal; every seed and arm is reported, including failed runs.

## How to run

### Anywhere: pipeline check (no model, about 1 minute; results are NOT evidence)

```bash
pip install -e ".[dev]"
python scripts/run/run_cac.py --preset smoke --seeds 0 1
```

The `scripted` backend is a test double that reads the hidden program. It exists only to check the machinery.

### Mac (Apple Silicon, M2 Max 32 GB): pilot

```bash
pip install -e ".[dev]" mlx-lm
python scripts/run/run_cac.py --preset mac --seeds 0          # Qwen3-1.7B 4-bit via MLX, ~1 day for 3 arms
# without MLX: transformers on MPS (slower)
PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/run/run_cac.py --preset mac-hf --seeds 0
```

- Leave the Mac plugged in, and run in `tmux` or `caffeinate -i` so it doesn't sleep.
- Results are saved after every cycle in `results/cac/mac/`, so an interrupted run keeps its data.

### Colab

Open `notebooks/cac_stage1_colab.ipynb` and choose a runtime.

| Runtime | Preset | Model | Expected time |
| --- | --- | --- | --- |
| T4 | `colab-t4` | Qwen3-1.7B, transformers fp16 | slow, pilot only |
| L4 / A100 / H100 | `colab` | Qwen3-4B, vLLM | the **main run**: 3 arms × 3 seeds × 20 cycles, about 10–20 GPU-hours |
| L4 / A100 / H100 | `colab-gemma` | Gemma 4 E4B, vLLM | accept the license on Hugging Face first |

Colab sessions time out, so the notebook saves results to Google Drive after every arm.

### GitHub Actions

`.github/workflows/cac.yml` runs each arm × seed as its own job and builds the comparison in the run summary. Start it from the **Actions** tab ("cac-stage1" → *Run workflow*), or:

```bash
gh workflow run cac.yml -f preset=actions-cpu -f seeds="0" -f runner=ubuntu-latest
```

| Runner | Preset | What it is |
| --- | --- | --- |
| `ubuntu-latest` | `actions-cpu` | GitHub's CPU machines, no GPU. Qwen3-0.6B, 8 cycles; about 1 h per job. Tests the **plumbing only**: 0.6B is below the capability threshold. |
| `self-hosted` | `mac` | Your M2 Max registered as a runner (Settings → Actions → Runners → New self-hosted runner → macOS ARM64). The workflow then drives the MLX run on the Mac. |
| `self-hosted` | `colab` | Any NVIDIA machine registered as a runner, with vLLM. |

Minutes: standard runners are free for public repositories; if the repository is made private, runs spend the plan's monthly allowance (2,000 minutes on GitHub Free). GPU runners on GitHub need a Team or Enterprise plan. Start any new base model with `mode=gate`.

### Compare arms

```bash
python scripts/run/run_cac.py --report results/cac/colab
```

## Safety

- **Execution.** All model-written code runs in a separate process (`python -I`, empty environment, temporary directory, CPU and memory limits, timeout). An allow-list static check forbids imports, file and network access, dunder attributes, `eval`/`exec`, and similar escapes.
- **Sealed evaluation.** The verifier, the hidden tests and the sealed stream are outside the loop's control. The loop never edits them, and helpers cannot read them.
- **Provenance.** Admitted helpers are logged in a ledger with the evidence that admitted them, and can be removed exactly.
- **Out of scope for Stage 1.** No network, no tool classes beyond pure list code, and no writes to Medha's weights. Writing admitted skills into CPS slots is Stage 2.

## Honest scope

A positive result here shows compounding *in one infinite but simple domain* with a perfect verifier. It does not show compounding on unverifiable knowledge, on frontier-level reasoning, or at scale. Those are Stages 2–3 and the open problems in the research report.

## Amendment 1 (2026-11-30, before any informative run)

Added after the *CAC at scale* research. It found that LLM library-learning gains mostly vanished under compute matching (Berlot-Attwell et al. 2024; LEGO-Prover and TroVE rarely reused their libraries), and that self-improvement loops only work above a capability threshold. No informative run existed when this was added, so no result could have shaped it.

- **Capability gate.** Before any experiment, `scripts/run/cac_gate.py` measures pass@64 on the sealed depths with no library.
  - Proceed if it is ≥ 0.20.
  - If it is < 0.10 for a 4B-class model, recalibrate the task suite, not the loop.
  - The default Mac and T4 presets now use Qwen3-4B.
- **H6 (compute-matched control).** The mean sealed solve rate of `cac` exceeds that of `matched`. If it does not, the library adds nothing beyond its compute.
- **H7 (reuse audit).** At least 5% of solved sealed tasks in `cac` call an admitted helper. If fewer do, any gain is not from abstraction.
- **H1 needs H6 and H7.** H1 counts as supported only if H6 and H7 also hold.

## Amendment 2 (2026-11-30, before any informative run)

An audit of the design spec "CAC-SEI v2" against the library-learning literature found a flaw in our own task stream. `TaskGenerator` draws every step independently, so the Stage 1 stream has **no shared subroutines**. It is the null stream, where a library can only memorise and cannot compress. A positive H1 on it would be suspicious, and a null would be uninformative.

1. **Two streams.** `Config.grammar = "latent"` builds tasks from a hidden, Zipf-weighted set of 2–3-step routines, fixed per seed and shared by the train, validation and sealed streams. `"iid"` is kept as the null.
   - Primary hypotheses H1/H6/H7 are tested on `latent`.
   - On `iid`, the prediction is that no arm beats compute-matched sampling (CI includes 0).
2. **Guardrail.** Before mining, `compounding/structure.py` measures held-out compression against a shuffled null. It must say MINE on `latent` and DONT_MINE on `iid` in ≥ 95% of windows, or the guardrail is falsified.
3. **Measured MDL.** `compounding/mdl.py` computes held-out ΔDL under a refit unigram code, with a library-size penalty and a bootstrap lower bound. It is a secondary endpoint: report ΔDL and held-out reuse of every admitted helper (reuse ≥ 2 distinct programs). The spec's uniform log2(|V|+1) penalty is not used. Under a fitted code it is the wrong accounting: the marginal cost of one more symbol is about 1/(|V| ln 2) bits, not the binding constraint.
4. **Aliases.** `Config.alias_check = True` rejects helpers that behave exactly like a primitive or an existing entry on orchestrator-owned probe inputs (`compounding/equivalence.py`).
5. **Model-written tests** may only reject, and only when the reference confirms (`compounding/harness.py`).

## Amendment 3 (2026-12-01, before any informative run)

Secondary arm `cac-r` (`run_cac.py --cac-r`): amplification margin 4, 8 candidates per cycle, hard-won recency mining, and a structure gate with law canonicalisation. It is compared against `cac` and `matched` on the latent stream. It is exploratory: CAC-R's predictions come from a simulator, so this arm tests whether they transfer to an LLM solver. The prediction is that `cac-r` admits more of the newest routines than `cac`, and keeps its sealed solve-rate share in later cycles.

## Deviations log

- **2026-11-30. GitHub Actions CPU pilot** (`actions-cpu`, Qwen3-0.6B, seed 0, 8 cycles; run 46286513659).
  - **Result: uninformative.** The model solved 0 of 48 sealed tasks in every arm, and only 0–3 of 12 depth-1 training tasks per cycle. Every sealed cost was therefore censored at the full budget, and β measures nothing (cac 0.007, exemplars 0.054, everything 0.065). The `cac` arm admitted no helpers, because nothing was solved to mine from.
  - **Changes, for the pilot preset only:** `actions-cpu` now uses sealed depths (1, 2), so a weak pilot model can produce uncensored costs. The main-run presets are unchanged.
  - **Bug fixed:** the `everything` arm re-admitted helpers with duplicate names.
