# Where to run the ladder: cheapest options, with and without a guaranteed GPU

Produced by `python scripts/infra/hf_job.py compare --rung <rung>`. The work is counted the same way as on HF
Jobs (docs/GPU_ON_HF_JOBS.md) and priced on each provider's GPU. "Guaranteed" means two things: you get
the GPU you asked for, and it is not taken away mid-run. Prices were read on 2026-12-03 and marketplace
prices move daily. Only HF Jobs has a launcher in this repo so far.

## rung1: where to run it

| Where | GPU | $/h | Guaranteed | Hours (exp) | Cost (opt / exp / pess) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Thunder Compute `thunder-a6000` | RTX A6000 | 0.35 | yes | 82 | $16 / $29 / $50 | never preempted, per-minute; GPU attached over the network (adds latency per CUDA call) |
| Colab (compute units) `colab-a100` | A100 40GB | 0.54 | no | 54 | $17 / $29 / $50 | 5.4 units/h; not reserved, often unavailable; needs 3 sessions of <= 24 h |
| Vast.ai `vast-a6000` | RTX A6000 | 0.45 | yes | 82 | $21 / $37 / $65 | on-demand rental, marketplace host; pick a verified datacenter host |
| RunPod `runpod-a40` | A40 | 0.59 | yes | 86 | $29 / $51 / $89 | Secure Cloud, per-second |
| Thunder Compute `thunder-a100` | A100 80GB | 1.09 | yes | 50 | $31 / $54 / $93 | never preempted, per-minute; GPU attached over the network |
| RunPod `runpod-a6000` | RTX A6000 | 0.69 | yes | 82 | $32 / $56 / $99 | Secure Cloud, per-second |
| RunPod `runpod-l40s` | L40S | 1.09 | yes | 65 | $43 / $71 / $117 | Secure Cloud, per-second |
| RunPod `runpod-a100` | A100 80GB | 2.09 | yes | 50 | $60 / $104 / $179 | Secure Cloud, per-second |
| hf-jobs `l40sx1` | L40S | 1.80 | yes | 65 | $71 / $117 / $193 |  |
| hf-jobs `a100-large` | A100 80GB | 2.50 | yes | 50 | $71 / $124 / $213 |  |
| hf-jobs `l4x1` | L4 | 0.80 | yes | 156 | $69 / $124 / $222 | gemma4-e4b is tight: ~21 of 24 GB |
| hf-jobs `rtx-pro-6000` | RTX PRO 6000 | 2.75 | yes | 46 | $77 / $127 / $207 |  |
| hf-jobs `a10g-small` | A10G | 1.00 | yes | 132 | $65 / $132 / $256 | gemma4-e4b is tight: ~21 of 24 GB |
| hf-jobs `h200` | H200 | 5.00 | yes | 34 | $104 / $169 / $273 |  |
| hf-jobs `a10g-large` | A10G | 1.50 | yes | 132 | $97 / $198 / $384 | gemma4-e4b is tight: ~21 of 24 GB |

## rung1-benches: where to run it

| Where | GPU | $/h | Guaranteed | Hours (exp) | Cost (opt / exp / pess) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| your MacBook `mac-m2max` | M2 Max | 0.00 | yes | 100 | $0.00 / $0.00 / $0.00 | unified memory; MPS bf16 for benches, MLX for CAC (no vLLM) |
| Thunder Compute `thunder-a6000` | RTX A6000 | 0.35 | yes | 41 | $10 / $14 / $21 | never preempted, per-minute; GPU attached over the network (adds latency per CUDA call) |
| Colab (compute units) `colab-a100` | A100 40GB | 0.54 | no | 30 | $12 / $16 / $24 | 5.4 units/h; not reserved, often unavailable; needs 2 sessions of <= 24 h |
| Vast.ai `vast-a6000` | RTX A6000 | 0.45 | yes | 41 | $13 / $18 / $27 | on-demand rental, marketplace host; pick a verified datacenter host |
| RunPod `runpod-a40` | A40 | 0.59 | yes | 43 | $19 / $25 / $37 | Secure Cloud, per-second |
| RunPod `runpod-a6000` | RTX A6000 | 0.69 | yes | 41 | $21 / $28 / $41 | Secure Cloud, per-second |
| Thunder Compute `thunder-a100` | A100 80GB | 1.09 | yes | 28 | $22 / $31 / $46 | never preempted, per-minute; GPU attached over the network |
| RunPod `runpod-l40s` | L40S | 1.09 | yes | 37 | $30 / $41 / $56 | Secure Cloud, per-second |
| hf-jobs `a10g-small` | A10G | 1.00 | yes | 54 | $36 / $54 / $89 | gemma4-e4b is tight: ~21 of 24 GB |
| hf-jobs `l4x1` | L4 | 0.80 | yes | 71 | $44 / $57 / $77 | gemma4-e4b is tight: ~21 of 24 GB |
| RunPod `runpod-a100` | A100 80GB | 2.09 | yes | 28 | $42 / $59 / $88 | Secure Cloud, per-second |
| hf-jobs `l40sx1` | L40S | 1.80 | yes | 37 | $50 / $67 / $93 |  |
| hf-jobs `a100-large` | A100 80GB | 2.50 | yes | 28 | $49 / $70 / $105 |  |
| hf-jobs `rtx-pro-6000` | RTX PRO 6000 | 2.75 | yes | 28 | $56 / $77 / $109 |  |
| hf-jobs `a10g-large` | A10G | 1.50 | yes | 54 | $54 / $81 / $133 | gemma4-e4b is tight: ~21 of 24 GB |
| hf-jobs `h200` | H200 | 5.00 | yes | 23 | $79 / $113 / $163 |  |

## rung1-cac: where to run it

| Where | GPU | $/h | Guaranteed | Hours (exp) | Cost (opt / exp / pess) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Kaggle (free) `kaggle-t4` | T4 | 0.00 | no | 154 | $0.00 / $0.00 / $0.00 | 2x T4 per session (code uses one), ~30 GPU-h/week quota, 12 h sessions; ~5.1 weeks of quota; needs 13 sessions of <= 12 h; qwen3-4b is tight: ~14 of 16 GB; T4 has no bf16: runs fall back to fp16 |
| Colab (compute units) `colab-a100` | A100 40GB | 0.54 | no | 24 | $5.23 / $13 / $27 | 5.4 units/h; not reserved, often unavailable; needs 1 sessions of <= 24 h |
| Thunder Compute `thunder-a6000` | RTX A6000 | 0.35 | yes | 41 | $5.73 / $14 / $30 | never preempted, per-minute; GPU attached over the network (adds latency per CUDA call) |
| Colab (compute units) `colab-l4` | L4 | 0.17 | no | 88 | $5.44 / $15 / $32 | 1.71 units/h; not reserved; needs 4 sessions of <= 24 h |
| Vast.ai `vast-a6000` | RTX A6000 | 0.45 | yes | 41 | $7.37 / $19 / $38 | on-demand rental, marketplace host; pick a verified datacenter host |
| Colab (compute units) `colab-t4` | T4 | 0.12 | no | 180 | $6.89 / $22 / $51 | 1.19 units/h at $0.10/unit; GPU type not reserved; background runs up to 24 h on Pro+; needs 8 sessions of <= 24 h; qwen3-4b is tight: ~14 of 15 GB; T4 has no bf16: runs fall back to fp16 |
| Thunder Compute `thunder-a100` | A100 80GB | 1.09 | yes | 22 | $9.77 / $24 / $48 | never preempted, per-minute; GPU attached over the network |
| RunPod `runpod-a40` | A40 | 0.59 | yes | 44 | $10 / $26 / $52 | Secure Cloud, per-second |
| RunPod `runpod-a6000` | RTX A6000 | 0.69 | yes | 41 | $11 / $29 / $58 | Secure Cloud, per-second |
| RunPod `runpod-l40s` | L40S | 1.09 | yes | 28 | $13 / $31 / $61 | Secure Cloud, per-second |
| RunPod `runpod-a100` | A100 80GB | 2.09 | yes | 22 | $19 / $45 / $91 | Secure Cloud, per-second |
| hf-jobs `rtx-pro-6000` | RTX PRO 6000 | 2.75 | yes | 18 | $21 / $50 / $99 |  |
| hf-jobs `l40sx1` | L40S | 1.80 | yes | 28 | $21 / $50 / $101 |  |
| hf-jobs `a100-large` | A100 80GB | 2.50 | yes | 22 | $22 / $54 / $108 |  |
| hf-jobs `h200` | H200 | 5.00 | yes | 11 | $25 / $57 / $111 |  |
| hf-jobs `t4-small` | T4 | 0.40 | yes | 154 | $20 / $62 / $144 | qwen3-4b is tight: ~14 of 16 GB; T4 has no bf16: runs fall back to fp16 |
| hf-jobs `l4x1` | L4 | 0.80 | yes | 85 | $25 / $68 / $145 |  |
| hf-jobs `a10g-small` | A10G | 1.00 | yes | 78 | $29 / $78 / $168 |  |
| hf-jobs `t4-medium` | T4 | 0.60 | yes | 154 | $30 / $93 / $215 | qwen3-4b is tight: ~14 of 16 GB; T4 has no bf16: runs fall back to fp16 |
| hf-jobs `a10g-large` | A10G | 1.50 | yes | 78 | $43 / $118 / $251 |  |

## Reading the tables

- **Cheapest guaranteed: Thunder Compute RTX A6000 ($0.35/h)**, never preempted, billed per minute.
  Rung 1 is about $29 expected. The caveat: its GPUs are attached over the network, and each CUDA call
  crosses it. Medha's benches make many small eager-PyTorch calls, so they are the worst case for that
  design. vLLM's batched decoding (CUDA graphs) is the best case. Run `calibrate` there first; a few cents
  shows whether the benches slow down.
- **Next: Vast.ai on-demand A6000 (~$0.45/h)**, with a physical GPU. On-demand rentals are not interrupted,
  but hosts vary in quality, so filter for verified datacenter hosts. Rung 1 is about $37.
- **RunPod A40 ($0.59/h, Secure Cloud)**: the most predictable of the cheap options. Rung 1 is about $51.
- **HF Jobs**: about 2-4x the price of the above, but it is the only one wired up today. It also has the
  safest budget cap (the Job timeout).
- **Colab** (compute units, $0.10 each): the A100 40 GB at about $0.54/h is the cheapest A100-class
  hour, but the GPU type is not reserved and runs end at 24 h (Pro+ background execution). Use it for CAC
  steps that fit in one session, not as the plan.
- **Kaggle** (free): 2x T4, about 30 GPU-hours a week, 12 h sessions. T4s have no bf16 and only 16 GB,
  so Gemma E4B does not fit on the one GPU the code uses. Rung 1 CAC would take about 5 weeks of free
  quota. It is good for the gate and for smoke runs, not for a rung.
- **Your MacBook** (free): rung 1 benches take about 100 h of wall time (MPS). CAC on a Mac runs through
  MLX one sample at a time, which this model does not price.

The cheapest complete Rung 1: benches on the Mac ($0, about 4 days) plus CAC on Thunder A6000 (about
$14) or Vast A6000 (about $19).
