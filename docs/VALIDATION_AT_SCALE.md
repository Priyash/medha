# Validating Medha at scale: what to run, what counts as proof, and where to run it

Every lead in this repo is tested on tiny models in CI. That proves the machinery works (certificates hold exactly, rollback is exact, gates reject what they should). It does **not** prove that the leads make a real model more capable. This document is the protocol for that second claim. It is a ladder of model sizes with pass criteria fixed in advance, so a result cannot be reinterpreted after the fact.

## The claims under test

| # | Lead | Claim on a real pretrained model | Bench |
|---|---|---|---|
| C1 | CPS | New facts are learned (plasticity ≥ 0.9) and kept (retention ≥ 0.9 after 100+ writes). What the base already knew is unchanged (`known_bank` drop ≤ 0.01 *and* bit-identical logits on the bank). Held-out text loss drift ≤ 0.02 nats. It must beat LoRA + replay on retention at equal writes. | `--bench facts` |
| C2 | CSE | Self-evolution from raw episodes, no labels: true facts learned ≥ 0.6, rumours adopted ≤ 0.02. Consolidate-everything (`stream` arm) adopts more rumours. | `--bench evolve` |
| C3 | WACS | Unattended cycles. Copy-farm rumours adopted ≤ 0.01 by `wacs`, and > 0.5 by `doc-vote` and `cse`. Write precision ≥ 0.95. Zero halts on clean data. Every rollback exact. Ledger verifies. | `--bench autonomy` |
| C4 | CAC | On the **latent** (structured) stream, the library arm beats compute-matched sampling (H1 + H6 + H7 in `docs/experiments/CAC_STAGE1.md`) with β < 0. On the **iid** (null) stream, the guardrail refuses to mine and no arm differs. | `scripts/run/run_cac.py` |
| C5 | CEI-LCG | Compiling the library into weights (restart from base) transfers: η̂₁ lower CI > 0, with η measured, not assumed. Stop rules from `compounding/compile_metrics.py`. | *compile step, Phase 2* |

C1–C4 can run today. The C5 compile step (`compounding/compile.py`) is implemented and tested on tiny models. Its first real run is Rung 1: Qwen3-4B, LoRA-sized batches, with the `--cac-r` loop supplying traces.

## The ladder

Climb only when the rung below passes. Run 3 seeds per rung. Report every run, including failures, in `docs/experiments/` with the commit hash.

| Rung | Base(s) | Hardware | Benches | What a pass means |
|---|---|---|---|---|
| 0 | `tiny-random` | any CPU (CI) | all | Plumbing only. Already green in CI. |
| 1 | Qwen3-4B, Gemma 4 E4B | 1× 24–48 GB GPU (L4, A10G, L40S, A100), or the M2 Max via MLX for CAC | C1, C2, C3, C4 | The leads work on a model that clears the CAC capability gate (pass@64 ≥ 0.20). The 0.6B pilot did not clear it. |
| 2 | Gemma 4 12B | 1× H100 80 GB (bf16 weights about 27 GB) | C1 at 300 writes, C2, C3 at 30 cycles | The effects hold, or grow, with scale. CPS slots per fact and bank size are reported, because these are the scaling risks noted in LEADS P2. |
| 3 | Gemma 4 31B dense | 2× H100 80 GB (bf16 about 70 GB) | C1, C3 at 30 cycles, then C5 | Same pass criteria at frontier-open scale. This is the result to publish. |

A rung **fails** when any criterion in the claims table misses on the mean of 3 seeds, or when any single seed breaks an exactness property: bit-identical bank logits, exact rollback, or a ledger that verifies. Exactness failures are bugs and block the ladder. Effect-size misses are findings and get written up as such.

## Commands

```bash
# one bench, one model, three seeds (any machine with the GPU)
python scripts/run/validate_at_scale.py --model qwen3-4b   --bench facts    --writes 100 --seeds 0 1 2
python scripts/run/validate_at_scale.py --model qwen3-4b   --bench evolve   --budget 60  --seeds 0 1 2
python scripts/run/validate_at_scale.py --model qwen3-4b   --bench autonomy --cycles 10 --budget 20 --seeds 0 1 2
python scripts/run/validate_at_scale.py --model gemma4-12b --bench facts    --writes 300 --seeds 0 1 2

# CAC, structured vs null stream (set grammar in the preset or Config: "latent" / "iid")
python scripts/run/cac_gate.py --preset colab
python scripts/run/run_cac.py  --preset colab --seeds 0 1 2
```

Results land in `results/scale/<model>/` as one JSON per (bench, arm, seed), plus `summary.md`. Autonomy runs also write a hash-chained `*.ledger.jsonl`.

## Where to run it

GPU prices as of 30 Nov 2026. Prices move weekly, so check before booking.

| Option | Good for | Approximate cost | Notes |
|---|---|---|---|
| **Your M2 Max (MLX)** | Rung 1 CAC (Qwen3-4B 4-bit), and short autonomy runs | free | `presets.py: mac`. Not for 12B+ training, and no CUDA. |
| **Google Colab** (L4/A100) | Rung 1 | free tier, or about ₹1,000/month for Pro | Sessions time out: launch through the `gpu-run` workflow, which syncs results as it goes and stops before the deadline. It cannot hold a 30-cycle unattended run. |
| **IndiaAI Compute Portal** | Rungs 2–3, subsidised | about ₹65–92 per GPU-hour (H100 class), after the subsidy of up to 40% | For Indian researchers and startups. Apply with this protocol as the work plan. Best value for Rung 3. |
| **RunPod** | Rungs 1–3 | H100 about $2.69/hr (community), $3.99/hr (secure) | Use secure cloud for long autonomy runs. |
| **Vast.ai** | Rungs 1–2 | H100 about $2–3/hr | Cheapest. Hosts vary, so pin the image (`infra/Dockerfile`). |
| **Lambda** | Rungs 2–3 | H100 about $3.79–4.29/hr | Reliable on-demand. |
| **Modal / Thunder Compute** | Rung 1–2 bursts | about $3.20–3.95/hr H100 | Per-second billing, good for the gate checks. |
| **SkyPilot** (any of the above) | All rungs | picks the cheapest | `sky launch -c medha-r1 infra/skypilot/rung1.yaml --env HF_TOKEN` (also `rung2.yaml`, `rung3.yaml`). Spot instances for Rungs 1–2, on-demand for Rung 3 autonomy. |
| **GitHub Actions** | CI, plumbing, CAC CPU pilots | free (public repo) | No GPU. For a GPU, register your own machine as a self-hosted runner with the label `gpu`, then dispatch `.github/workflows/scale.yml`. It is owner-only, manual-dispatch, and never runs on PRs. |

**Rough budget for the whole ladder:**

| Rung | GPU-hours | Cost at about $3/hr |
|---|---|---|
| 1 | about 15 | about $45 |
| 2 | about 40 | about $120 |
| 3 | about 120 | about $360 |

Total: about 175 GPU-hours, or about $525. On the IndiaAI portal the same is about ₹13–16k. The CEI-LCG compile at Rung 3 (C5) adds about 1–3 H100-days per generation.

## Reproducibility rules

- Pin the commit and the image digest (`docker build -f infra/Dockerfile`; the image runs the CPU tests at build time).
- Record the HF model revision (`PretrainedCortex.from_pretrained` logs it).
- Hash the sealed evaluators into the ledger before the first cycle. The sentinel refuses to continue if they change.
- Never tune thresholds on the sealed split. Any change to a criterion above is an amendment, dated, made before the run it affects.
