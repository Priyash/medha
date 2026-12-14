# Running the ladder on Hugging Face Jobs from GitHub Actions

Everything here is computed by `scripts/infra/hf_job.py` from **counted work**, not guessed. Regenerate with
`python scripts/infra/hf_job.py estimate --rung <rung>`; prices are the HF Jobs table read on 2026-12-01
(`hf jobs hardware` / the workflow's `check` action shows live prices).

## How the estimate is made

1. **Count the work** (`hf_job.py profile`, CPU, cached in `infra/hf/workloads.json`). Each bench arm is
   replayed on a 4-layer random stand-in behind the real `PretrainedCortex`; every forward pass
   (batch x padded length, with/without gradients), backward pass and model load is recorded. The teacher's
   reads return the source's answer (a capable base), so triage writes what a real model would write. Each
   bench is replayed at two small sizes and extrapolated affinely (facts always evaluates 10 times; autonomy
   cycles and evolve budgets are stationary). CAC runs are replayed with the scripted backend at 2 and 4
   cycles, recording every generate call (prompt length, samples, token cap) plus host-side time (sandbox,
   search channel), which a GPU Job also pays for.
2. **Price it** (`medha/compute/timing.py`): rooflines with efficiency factors. Eager PyTorch without a KV
   cache is bandwidth- and launch-bound at these batch sizes, so HBM bandwidth (not TFLOPs) decides
   speed. That is why the A100 (2.0 TB/s) beats the L40S (0.86 TB/s) on cost despite the higher hourly price.
   Three scenarios move every factor together: optimistic / expected / pessimistic.
3. **Calibrate** (recommended first spend, under $1): run the `calibrate` rung on the flavor you intend to
   use, then `hf_job.py calibrate --results <its results/scale/qwen3-4b> --flavor <flavor>`; the measured /
   predicted ratio is stored in `infra/hf/calibration.json` and applied to every bench estimate.

**Known bias:** on the stand-in, CPS writes never succeed, so they always run their maximum steps and
certification passes. Real 4B models stop early on most writes, so the `cps` arm (the largest bench cost)
is probably over-counted. Calibration corrects this.

## Estimates on HF Jobs (the expected column is the planning number)

## calibrate: qwen3-4b facts, 10 writes, 1 seed: measures real seconds per write for --calibrate

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `t4-small` | T4 | 0.40 | 0.3 / 0.4 / 0.7 | $0.11 / $0.17 / $0.28 |
| `t4-medium` | T4 | 0.60 | 0.3 / 0.4 / 0.7 | $0.17 / $0.26 / $0.42 |
| `l4x1` | L4 | 0.80 | 0.3 / 0.4 / 0.6 | $0.24 / $0.32 / $0.48 |
| `a10g-small` | A10G | 1.00 | 0.2 / 0.4 / 0.7 | $0.25 / $0.42 / $0.68 |
| `l40sx1` | L40S | 1.80 | 0.2 / 0.3 / 0.5 | $0.39 / $0.54 / $0.84 |
| `a10g-large` | A10G | 1.50 | 0.2 / 0.4 / 0.7 | $0.38 / $0.62 / $1.03 |
| `a100-large` | A100 80GB | 2.50 | 0.2 / 0.3 / 0.4 | $0.50 / $0.71 / $1.12 |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 0.2 / 0.3 / 0.4 | $0.55 / $0.78 / $1.19 |
| `h200` | H200 | 5.00 | 0.2 / 0.3 / 0.4 | $0.92 / $1.33 / $2.08 |


## rung1: 4B class: both bases, all benches, CAC baseline vs all leads

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `l40sx1` | L40S | 1.80 | 39.3 / 65.1 / 107.5 | $71 / $117 / $193 |
| `a100-large` | A100 80GB | 2.50 | 28.5 / 49.5 / 85.1 | $71 / $124 / $213 |
| `l4x1` | L4 | 0.80 | 86.3 / 155.5 / 277.5 | $69 / $124 / $222 |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 27.8 / 46.0 / 75.3 | $77 / $127 / $207 |
| `a10g-small` | A10G | 1.00 | 64.9 / 132.2 / 255.8 | $65 / $132 / $256 |
| `h200` | H200 | 5.00 | 20.8 / 33.8 / 54.7 | $104 / $169 / $273 |
| `a10g-large` | A10G | 1.50 | 64.9 / 132.2 / 255.8 | $97 / $198 / $384 |


## rung1-benches: rung 1 without CAC

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `a10g-small` | A10G | 1.00 | 36.3 / 54.0 / 88.5 | $36 / $54 / $89 |
| `l4x1` | L4 | 0.80 | 55.3 / 71.0 / 96.3 | $44 / $57 / $77 |
| `l40sx1` | L40S | 1.80 | 27.9 / 37.2 / 51.4 | $50 / $67 / $93 |
| `a100-large` | A100 80GB | 2.50 | 19.7 / 28.1 / 42.1 | $49 / $70 / $105 |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 20.2 / 27.9 / 39.6 | $56 / $77 / $109 |
| `a10g-large` | A10G | 1.50 | 36.3 / 54.0 / 88.5 | $54 / $81 / $133 |
| `h200` | H200 | 5.00 | 15.8 / 22.6 / 32.7 | $79 / $113 / $163 |


## rung1-cac: rung 1 CAC only (vLLM)

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 7.8 / 18.2 / 35.9 | $21 / $50 / $99 |
| `l40sx1` | L40S | 1.80 | 11.5 / 28.0 / 56.3 | $21 / $50 / $101 |
| `a100-large` | A100 80GB | 2.50 | 8.9 / 21.6 / 43.3 | $22 / $54 / $108 |
| `h200` | H200 | 5.00 | 5.0 / 11.4 / 22.2 | $25 / $57 / $111 |
| `t4-small` | T4 | 0.40 | 50.3 / 154.4 / 358.8 | $20 / $62 / $144 |
| `l4x1` | L4 | 0.80 | 31.1 / 84.7 / 181.5 | $25 / $68 / $145 |
| `a10g-small` | A10G | 1.00 | 28.8 / 78.3 / 167.5 | $29 / $78 / $168 |
| `t4-medium` | T4 | 0.60 | 50.3 / 154.4 / 358.8 | $30 / $93 / $215 |
| `a10g-large` | A10G | 1.50 | 28.8 / 78.3 / 167.5 | $43 / $118 / $251 |


## rung2: Gemma 4 12B

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `l40sx1` | L40S | 1.80 | 62.1 / 81.2 / 112.6 | $112 / $146 / $203 |
| `a100-large` | A100 80GB | 2.50 | 41.0 / 60.7 / 97.8 | $103 / $152 / $244 |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 41.1 / 56.6 / 82.8 | $113 / $156 / $228 |
| `h200` | H200 | 5.00 | 29.2 / 42.1 / 62.3 | $146 / $210 / $312 |


## rung3: Gemma 4 31B

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 63.4 / 85.7 / 126.7 | $174 / $236 / $349 |
| `a100-large` | A100 80GB | 2.50 | 63.5 / 94.7 / 158.3 | $159 / $237 / $396 |
| `h200` | H200 | 5.00 | 38.2 / 54.8 / 82.8 | $191 / $274 / $414 |

### Where the time goes: rung 1 on `a100-large`

### rung1 on `a100-large` (1x A100 80GB, $2.50/h)

| Step | optimistic | expected | pessimistic |
| --- | --- | --- | --- |
| startup, downloads, model loads | 0.41 h | 0.63 h | 1.06 h |
| qwen3-4b facts (100 writes), 3 seed(s) | 2.33 h | 3.57 h | 5.73 h |
| qwen3-4b evolve (budget 60), 3 seed(s) | 1.99 h | 2.91 h | 4.48 h |
| qwen3-4b autonomy (10 cycles x 20), 3 seed(s) | 3.96 h | 5.70 h | 8.59 h |
| gemma4-e4b facts (100 writes), 3 seed(s) | 3.03 h | 4.33 h | 6.52 h |
| gemma4-e4b evolve (budget 60), 3 seed(s) | 2.68 h | 3.72 h | 5.36 h |
| gemma4-e4b autonomy (10 cycles x 20), 3 seed(s) | 5.40 h | 7.41 h | 10.64 h |
| qwen3-4b CAC gate (pass@64) | 0.01 h | 0.04 h | 0.08 h |
| qwen3-4b CAC latent, 3 seed(s) | 1.98 h | 4.86 h | 9.75 h |
| qwen3-4b CAC latent all-leads, 3 seed(s) | 2.19 h | 5.16 h | 10.15 h |
| qwen3-4b CAC iid, 3 seed(s) | 2.00 h | 4.95 h | 9.99 h |
| qwen3-4b CAC iid all-leads, 3 seed(s) | 2.51 h | 6.23 h | 12.70 h |
| **Total time** | **28.5 h** | **49.5 h** | **85.1 h** |
| **Cost** | **$71** | **$124** | **$213** |

## Batched generation (done)

CAC now sends each phase's prompts to vLLM in one call (`LLMBackend.generate_batch`,
`Solver.attempt_many`): the wake tasks, the sealed tasks, every admission evaluation, and the gate. The
results are byte-identical on the scripted backend (all arms, seeds, with and without all leads, and the
gate), and `tests/test_cac_batching.py` keeps them so. This cut rung 1 CAC on `a100-large` from $108 to
$54 expected. The remaining CAC time is now split between compute-bound batched decoding and the
exemplars arm's wake phase. That phase stays one task at a time because its prompt shows the latest
solutions, so batching it would change the experiment.

## Cheaper than HF Jobs: see docs/WHERE_TO_RUN.md

## Running it

One-time setup: add the repository secret `HF_TOKEN` (write scope) and make sure the HF account has a
positive credit balance (PRO's monthly credits count). Optionally set the repository variable
`HF_RESULTS_REPO`; the default is `<your HF user>/medha-results` (created private).

Actions -> **gpu-hf** -> Run workflow:

| action | cost | what it does |
| --- | --- | --- |
| `estimate` | free | prices the rung on the flavor, writes the table to the run summary |
| `check` | free | token valid, Jobs reachable, live flavor price, every model id of the rung accessible |
| `launch` | GPU time | estimate, then tests, then pre-flight, then starts the Job (detached). Refused if expected > `max_usd`; the Job timeout is capped at `max_usd / price`, so the bill cannot exceed the budget |
| `status` | free | stage and last 60 log lines (`run_name` from the launch summary) |
| `collect` | free | downloads `runs/<run_name>` and commits it to the orphan `gpu-results` branch |
| `cancel` | free | stops the Job |

Inside the Job (`hf_job.py execute`), the exact commit is fetched as a tarball and installed, and the rung's
steps run in order. After every step, `results/` (including per-step logs and `status.json`) is uploaded
to the HF dataset repo, so a timeout or crash keeps every finished step.

Suggested order:
1. `check`
2. `launch calibrate` (about $0.50), then calibrate
3. `launch rung1-benches`, budget from the calibrated estimate
4. `launch rung1-cac` (generation is batched)
5. `rung2` and `rung3`, only if rung 1 holds
