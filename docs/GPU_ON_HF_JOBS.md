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

## Large open models: what each costs, and which buys the best odds per dollar

`python scripts/infra/hf_job.py large` prints this table (`--reasoning-tokens N` for models that think first,
`--models k1,k2` for a subset). The models are registered in `medha/compute/models.py` (`LARGE`) with their architecture
numbers and licences (all Apache 2.0 or MIT); `medha/compute/memory.py` places them (tensor parallel 1/2/4/8; 16-bit,
FP8, MXFP4 or NF4; a mixture of experts holds all its parameters in memory but computes with the active ones), and
`medha.compute.estimate.arm_rate` prices a discovery arm on one vLLM server.

Arms: **short** = a 6.60-style short-answer arm (~2k-token prompt, ~600-token answer); **edit** = a 6.6-style edit arm
(~4.5k-token prompt with the parent program and inspirations, ~1.5k-token answer). "16 / 64 in flight" is the number of
requests the server batches: 16 is the gateway's default (`Endpoint.concurrency`, and 4 islands x 4 children), 64 needs
more children a generation or more coders. The 3-hour bill adds the job's start-up, the weights' download and vLLM's
start (expected scenario), billed per minute. Flavor: the cheapest HF Jobs flavor that serves the model at its own
precision (16-bit for a bf16 checkpoint, else its FP8 / MXFP4), and the cheapest H200 flavor when that differs.

| Model | Active / total B | Format | Flavor | $/h | TP | Short arm proposals/h (16 / 64 in flight) | Edit arm proposals/h (16 / 64) | Short proposals per $ (16 / 64) | 3-h arm $ | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3-32b-fp8 | 32.8 / 32.8 | fp8 | `l40sx1` | 1.80 | 1 | 654 / 654 | 137 / 137 | 363 / 363 | $5.79 |  |
| qwen3-32b-fp8 | 32.8 / 32.8 | fp8 | `h200` | 5.00 | 1 | 2,966 / 4,393 | 1,095 / 1,526 | 593 / 879 | $16 |  |
| qwen25-coder-32b | 32.5 / 32.5 | 16bit | `a100-large` | 2.50 | 1 | 681 / 681 | 149 / 149 | 273 / 273 | $8.12 |  |
| qwen25-coder-32b | 32.5 / 32.5 | 16bit | `h200` | 5.00 | 1 | 2,283 / 3,972 | 858 / 1,200 | 457 / 794 | $16 |  |
| r1-distill-qwen-32b | 32.8 / 32.8 | 16bit | `a100-large` | 2.50 | 1 | 637 / 637 | 137 / 137 | 255 / 255 | $8.12 |  |
| r1-distill-qwen-32b | 32.8 / 32.8 | 16bit | `h200` | 5.00 | 1 | 2,266 / 3,942 | 852 / 1,187 | 453 / 788 | $16 |  |
| qwen3-30b-a3b | 3.3 / 30.5 | 16bit | `a100-large` | 2.50 | 1 | 2,306 / 2,547 | 689 / 689 | 922 / 1,019 | $8.12 |  |
| qwen3-30b-a3b | 3.3 / 30.5 | 16bit | `h200` | 5.00 | 1 | 5,160 / 11,654 | 1,926 / 4,012 | 1,032 / 2,331 | $16 |  |
| qwen3-30b-a3b-fp8 | 3.3 / 30.5 | fp8 | `l40sx1` | 1.80 | 1 | 1,907 / 2,576 | 621 / 621 | 1,059 / 1,431 | $5.79 |  |
| qwen3-30b-a3b-fp8 | 3.3 / 30.5 | fp8 | `h200` | 5.00 | 1 | 7,824 / 16,326 | 2,823 / 5,323 | 1,565 / 3,265 | $16 |  |
| qwen3-coder-30b-a3b | 3.3 / 30.5 | 16bit | `a100-large` | 2.50 | 1 | 2,306 / 2,547 | 689 / 689 | 922 / 1,019 | $8.12 |  |
| qwen3-coder-30b-a3b | 3.3 / 30.5 | 16bit | `h200` | 5.00 | 1 | 5,160 / 11,654 | 1,926 / 4,012 | 1,032 / 2,331 | $16 |  |
| qwen3-coder-30b-a3b-fp8 | 3.3 / 30.5 | fp8 | `l40sx1` | 1.80 | 1 | 1,907 / 2,576 | 621 / 621 | 1,059 / 1,431 | $5.79 |  |
| qwen3-coder-30b-a3b-fp8 | 3.3 / 30.5 | fp8 | `h200` | 5.00 | 1 | 7,824 / 16,326 | 2,823 / 5,323 | 1,565 / 3,265 | $16 |  |
| gpt-oss-20b | 3.61 / 20.91 | mxfp4 | `l4x1` | 0.80 | 1 | 1,085 / 1,772 | 388 / 390 | 1,357 / 2,215 | $2.56 | MXFP4 kernels on this GPU unverified |
| gpt-oss-20b | 3.61 / 20.91 | mxfp4 | `h200` | 5.00 | 1 | 10,473 / 23,389 | 3,933 / 8,169 | 2,095 / 4,678 | $16 |  |
| gpt-oss-120b | 5.13 / 116.83 | mxfp4 | `a100-large` | 2.50 | 1 | 2,906 / 3,579 | 1,072 / 1,072 | 1,162 / 1,432 | $8.12 | MXFP4 kernels on this GPU unverified |
| gpt-oss-120b | 5.13 / 116.83 | mxfp4 | `h200` | 5.00 | 1 | 6,511 / 11,227 | 2,454 / 4,061 | 1,302 / 2,245 | $16 |  |
| qwen3-235b-a22b-fp8 | 22 / 235 | fp8 | `a100x4` | 10.00 | 4 | 1,843 / 3,393 | 719 / 858 | 184 / 339 | $34 | FP8 through Marlin weight-only kernels |
| qwen3-235b-a22b-fp8 | 22 / 235 | fp8 | `h200x2` | 10.00 | 2 | 2,294 / 3,578 | 890 / 913 | 229 / 358 | $34 |  |
| qwen3-coder-480b-a35b-fp8 | 35 / 480 | fp8 | `a100x8` | 20.00 | 8 | 2,122 / 4,017 | 834 / 1,082 | 106 / 201 | $73 | FP8 through Marlin weight-only kernels; price unverified |
| qwen3-coder-480b-a35b-fp8 | 35 / 480 | fp8 | `h200x4` | 20.00 | 4 | 2,626 / 4,250 | 1,028 / 1,108 | 131 / 212 | $73 | price unverified |
| deepseek-r1 | 37 / 671 | fp8 | `h200x8` | 40.00 | 8 | 4,652 / 8,128 | 1,768 / 2,977 | 116 / 203 | $153 | price unverified |


Models that reason before answering pay for it. gpt-oss always writes a reasoning channel first (reasoning effort low /
medium / high), DeepSeek-R1 and its distill always think, Qwen3 does in thinking mode. With 1,000 reasoning tokens added
to every answer (roughly low effort; measure it on the first run):

| Model | Active / total B | Format | Flavor | $/h | TP | Short arm proposals/h (16 / 64 in flight) | Edit arm proposals/h (16 / 64) | Short proposals per $ (16 / 64) | 3-h arm $ | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b (+1000) | 3.61 / 20.91 | mxfp4 | `h200` | 5.00 | 1 | 4,246 / 10,538 | 2,446 / 5,288 | 849 / 2,108 | $16 |  |
| gpt-oss-120b (+1000) | 5.13 / 116.83 | mxfp4 | `a100-large` | 2.50 | 1 | 1,207 / 1,366 | 650 / 650 | 483 / 546 | $8.12 | MXFP4 kernels on this GPU unverified |
| gpt-oss-120b (+1000) | 5.13 / 116.83 | mxfp4 | `h200` | 5.00 | 1 | 2,613 / 4,747 | 1,519 / 2,567 | 523 / 949 | $16 |  |
| qwen3-30b-a3b-fp8 (+1000, thinking) | 3.3 / 30.5 | fp8 | `h200` | 5.00 | 1 | 3,057 / 6,686 | 1,716 / 3,276 | 611 / 1,337 | $16 |  |
| qwen3-235b-a22b-fp8 (+1000, thinking) | 22 / 235 | fp8 | `h200x2` | 10.00 | 2 | 922 / 1,230 | 533 / 533 | 92 / 123 | $34 |  |
| deepseek-r1 (+1000) | 37 / 671 | fp8 | `h200x8` | 40.00 | 8 | 1,841 / 3,355 | 1,087 / 1,862 | 46 / 84 | $153 | price unverified |

How far to trust these numbers:
- Prices: the verified HF Jobs table (read 2026-12-01) except `h200x4`, `h200x8` and `a100x8`, which this repository has
  not seen listed: their prices are 4x / 8x the h200 price and 2x the a100x4 price, marked "price unverified", and kept
  out of every default listing (`medha.compute.hardware.UNVERIFIED`). `hf_job.py check --flavor h200x8` shows the live
  price.
- Rates: the TimeModel's vLLM roofline (65% of HBM bandwidth, 30% of peak bf16 FLOPs, 3 ms a decode step, 20% lost to
  tensor parallel), with MoE reads: a decode step reads the shared weights and the experts its batch routes to (8 of 128
  experts at one sequence, ~98% at 64). Not calibrated on these models yet; it errs slow. It counts no FP8 tensor-core
  speed-up. One server per model, so a flavor's GPUs beyond the model's split sit idle.
- Not counted: the CPU evaluation of each program. The 6.6 edit arm evaluates every child on the job's cores and can be
  bound by them before the GPU.
- Architecture numbers are from model cards and configs as remembered offline; the uncertain ones are marked UNVERIFIED in
  `medha/compute/models.py` (Qwen3-Coder-480B's hidden size; MXFP4 kernels off Hopper). `hf_job.py check` fetches each
  repo before a paid launch.

### Test-time RL (LoRA training between generations) on big models

`medha.compute.estimate.ttrl_fit`, by the rule `start_ttrl` runs: the trainer on ONE GPU, the LoRA rollout server beside
it (the second GPU, or 40% of the only one). FP8 builds train on their 16-bit checkpoint (an adapter trained on other
weights than the served ones would be judged on weights it never saw), so `plan()` refuses FP8 / MXFP4 weights.

| Model | Fits | Does not fit |
| --- | --- | --- |
| Qwen3-32B, Qwen2.5-Coder-32B, R1-Distill-32B | QLoRA (NF4) on one A100 80GB or one H200; 16-bit LoRA on `h200x2` | one 48 GB GPU |
| Qwen3-30B-A3B, Qwen3-Coder-30B-A3B (MoE) | QLoRA (NF4) on one A100 80GB or one H200; 16-bit LoRA on `h200x2` | bitsandbytes on MoE experts is unverified: check on a smoke run first |
| gpt-oss-20b | 16-bit LoRA on one H200 (bf16 weights: the checkpoint is MXFP4 only, so its LoRA path dequantises) | |
| gpt-oss-120b | QLoRA on `h200x2` (dequantised, then NF4; unverified) | one H200: no room for the rollout server |
| Qwen3-235B-A22B | nothing in the current path: QLoRA training needs ~138 GB, two GPUs, and start_ttrl trains on one | a split trainer plus a tensor-parallel server on one 8-GPU node would fit (not built) |
| Qwen3-Coder-480B, DeepSeek-R1 | nothing on one node in 16-bit (1.1 TB, 1.5 TB of training memory) | multi-node |

### A mixed pool

A registry can serve a fast small model, a code model and a heavy large model at once (`medha/gateway/registry.py`,
tiers `fast`, `coder`, `heavy`). `RulesPolicy` sends the strategist's, researcher's and analyst's calls to the heavy tier
and the coders' and debugger's proposals to the coder tier when one is served (else the fast one), with every 4th
proposal from the heavy tier; a dead alias fails over coder -> fast -> heavy. `run_discovery.py --model A --model B@heavy`
on a machine with more GPUs than models gives the spare GPUs to the models in order, as tensor-parallel splits (fast model
on GPU 0, heavy model on GPUs 1-2). The pool recommended below, on `h200x2`:

    python scripts/run/run_discovery.py --problem <p> --router rules \
        --model Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8@coder --model openai/gpt-oss-120b@heavy ...

### Recommendation: which large model for a $20-50 attempt at AlphaEvolve-level results

Objective: expected proposal quality x proposals per dollar. Quality we have not measured on our problems, so the
comparison below uses public reports only as a prior: gpt-oss-120b and Qwen3-235B-A22B are in the same frontier class of
open reasoning models on competition math and code (DeepSeek-R1 too); Qwen3-Coder-30B-A3B, gpt-oss-20b and Qwen3-30B-A3B
a class below; Qwen2.5-Coder-32B and R1-Distill-Qwen-32B are older and dominated by the Qwen3 models at the same cost.

1. **gpt-oss-120b on one H200 (`h200`, $5.00/h verified, MXFP4 native on Hopper).** ~6,500 short proposals an hour at 16
   in flight (~11,000 at 64), ~2,600 with 1,000 reasoning tokens; a 3-hour arm costs ~$16, so $20-50 buys one arm plus
   its control, or two seeds. 1,300 short proposals per dollar against 229 for Qwen3-235B-A22B on `h200x2`
   ($34 an arm): Qwen3-235B would have to succeed more than 5.7x as often per proposal to pay, which nothing in their
   published results suggests. Run it with reasoning effort low for the coders and higher for the strategist, and
   with more requests in flight (64) when the loop can supply them.
2. **The same budget as a mixed pool: `h200x2` ($10.00/h, ~$33 for 3 hours).** gpt-oss-120b on GPU 0 as the heavy tier
   (strategist, researcher, every 4th proposal), Qwen3-Coder-30B-A3B-FP8 on GPU 1 as the coder tier (~7,800 short
   proposals an hour at 16 in flight, non-thinking, so no reasoning overhead). This is AlphaEvolve's Flash + Pro
   mix: volume from the fast model, the hard steps from the strong one.
3. Cheaper, unverified: gpt-oss-120b on one A100 80GB (`a100-large`, $2.50/h, ~$8 an arm) has nearly the same
   proposals per dollar (1,160) if vLLM's MXFP4 path on Ampere holds its speed; try it on a smoke run first.

Out of a $20-50 budget: Qwen3-Coder-480B (`h200x4`, ~$73 an arm) and DeepSeek-R1 (`h200x8`, ~$153), both at unverified
prices, and with 9-11x fewer proposals per dollar than gpt-oss-120b.
