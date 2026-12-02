# Running the ladder on Hugging Face Jobs from GitHub Actions

Everything here is computed by `scripts/hf_job.py` from **counted work**, not guessed. Regenerate with
`python scripts/hf_job.py estimate --rung <rung>`; prices are the HF Jobs table read on 2026-12-01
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

## Estimates (expected column is the planning number)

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
| `a10g-small` | A10G | 1.00 | 81.5 / 160.1 / 293.3 | $82 / $160 / $293 |
| `a100-large` | A100 80GB | 2.50 | 37.7 / 71.1 / 127.2 | $94 / $178 / $318 |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 39.4 / 73.7 / 130.0 | $108 / $203 / $358 |
| `l40sx1` | L40S | 1.80 | 61.0 / 115.3 / 201.6 | $110 / $208 / $363 |
| `l4x1` | L4 | 0.80 | 138.3 / 264.9 / 460.5 | $111 / $212 / $368 |
| `a10g-large` | A10G | 1.50 | 81.5 / 160.1 / 293.3 | $122 / $240 / $440 |
| `h200` | H200 | 5.00 | 27.1 / 49.8 / 88.8 | $135 / $249 / $444 |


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
| `t4-small` | T4 | 0.40 | 78.7 / 183.6 / 345.3 | $31 / $73 / $138 |
| `a10g-small` | A10G | 1.00 | 45.3 / 106.3 / 205.1 | $45 / $106 / $205 |
| `a100-large` | A100 80GB | 2.50 | 18.1 / 43.1 / 85.4 | $45 / $108 / $214 |
| `t4-medium` | T4 | 0.60 | 78.7 / 183.6 / 345.3 | $47 / $110 / $207 |
| `rtx-pro-6000` | RTX PRO 6000 | 2.75 | 19.3 / 45.9 / 90.6 | $53 / $126 / $249 |
| `h200` | H200 | 5.00 | 11.4 / 27.4 / 56.4 | $57 / $137 / $282 |
| `l40sx1` | L40S | 1.80 | 33.3 / 78.3 / 150.4 | $60 / $141 / $271 |
| `l4x1` | L4 | 0.80 | 83.1 / 194.0 / 364.5 | $67 / $155 / $292 |
| `a10g-large` | A10G | 1.50 | 45.3 / 106.3 / 205.1 | $68 / $159 / $308 |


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
| qwen3-4b CAC gate (pass@64) | 0.02 h | 0.06 h | 0.11 h |
| qwen3-4b CAC latent, 3 seed(s) | 5.34 h | 12.91 h | 25.78 h |
| qwen3-4b CAC latent all-leads, 3 seed(s) | 3.46 h | 7.95 h | 15.44 h |
| qwen3-4b CAC iid, 3 seed(s) | 5.46 h | 13.24 h | 26.51 h |
| qwen3-4b CAC iid all-leads, 3 seed(s) | 3.66 h | 8.62 h | 16.97 h |
| **Total time** | **37.7 h** | **71.1 h** | **127.2 h** |
| **Cost** | **$94** | **$178** | **$318** |

## What dominates, and the cheap fix

CAC is about 60% of rung 1, and almost all of it is waiting on single-prompt decoding: `VLLMBackend.generate`
submits one prompt at a time with n=16, so each decode step reads the full weights to advance only 16
sequences. Submitting a cycle's tasks to vLLM as one batch (48 prompts x 16 samples) would make decode
compute-bound and cut CAC GPU time by roughly 10-15x (rung 1 from ~$178 to ~$80 on A100). This change is
not made yet, because it touches the experiment's solver.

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
4. batch CAC, then `launch rung1-cac`
5. `rung2` and `rung3`, only if rung 1 holds
