# Paid GPUs on Hugging Face Jobs, from GitHub Actions

For runs that free Kaggle and Colab cannot hold (a 14B training arm, a long discovery search), the `gpu-hf` workflow runs a
rung on an HF Jobs flavor with the cost computed first and the bill capped by `max_usd`. Estimates come from
`scripts/infra/hf_job.py estimate --rung <rung> [--flavor <flavor>]`. They use the formula cost model in
`medha/compute/estimate.py`; prices are from the HF Jobs table read on 2026-12-01, and the workflow's `check` action shows
live prices.

Example, the four-base census on one A100 80GB:

## census: signal census of four bases (4B, 8B, 14B, 14B coder): which base gives the loop learnable tasks

| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |
| --- | --- | --- | --- | --- |
| `a100-large` | A100 80GB | 2.50 | 1.5 / 3.4 / 6.7 | $3.71 / $8.58 / $17 |

### census on `a100-large` (1x A100 80GB, $2.50/h)

| Step | optimistic | expected | pessimistic |
| --- | --- | --- | --- |
| startup, downloads, model loads | 0.21 h | 0.36 h | 0.65 h |
| qwen3-4b signal census (k=16), 1 seed(s) | 0.16 h | 0.38 h | 0.78 h |
| qwen3-8b signal census (k=16), 1 seed(s) | 0.26 h | 0.63 h | 1.25 h |
| qwen3-14b signal census (k=16), 1 seed(s) | 0.42 h | 1.02 h | 1.99 h |
| qwen25-coder-14b signal census (k=16), 1 seed(s) | 0.42 h | 1.02 h | 2.00 h |
| **Total time** | **1.5 h** | **3.4 h** | **6.7 h** |
| **Cost** | **$3.71** | **$8.58** | **$17** |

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
