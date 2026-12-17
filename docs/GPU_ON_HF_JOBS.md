# Paid GPUs on Hugging Face Jobs, from GitHub Actions

For runs that free Kaggle and Colab cannot hold (a 14B training arm, a long discovery search), the `gpu-hf` workflow runs a
rung on an HF Jobs flavor with the cost computed first and the bill capped by `max_usd`. Estimates come from
`scripts/infra/hf_job.py estimate --rung <rung> [--flavor <flavor>]`. They use the formula cost model in
`medha/compute/estimate.py`; prices are from the HF Jobs table read on 2026-12-01, and the workflow's `check` action shows
live prices.

Example, the session-2 discovery arm (Qwen3-8B in 16-bit) on one A100 80GB:

## discovery2-6.2-qwen3-8b-s1: session 2, seed 1: qwen3-8b improves the L-BFGS seed program for 200 minutes, from scratch (pass: < 1.50317 and below the seed-only control)

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `a100-large` | A100 80GB | 2.50 | 3.5 / 3.6 / 3.7 | $8.75 / $8.96 / $9.25 |

### discovery2-6.2-qwen3-8b-s1 on `a100-large` (1x A100 80GB, $2.50/h)

| Step | optimistic | expected | pessimistic |
| --- | --- | --- | --- |
| startup, downloads, model loads | 0.13 h | 0.20 h | 0.33 h |
| qwen3-8b discovery on 6.2 (1000 generations), 1 seed(s) | 3.37 h | 3.37 h | 3.37 h |
| **Total time** | **3.5 h** | **3.6 h** | **3.7 h** |
| **Cost** | **$8.75** | **$8.96** | **$9.25** |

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
