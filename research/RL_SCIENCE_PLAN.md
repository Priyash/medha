# RL science: does GRPO teach new skills, or only sharpen? (pre-registration draft, 18 Dec 2026)

Status: DRAFT, written before any run of this study. Nothing below has been measured. Amendments go at the end, dated,
before the data they could affect.

## Question

Yue et al. 2025 ("Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?",
research/paper/) compare base and RLVR-trained models by pass@k for k = 1..256 and find RL ahead at small k and behind at
large k: RL raises the probability of answers the base already samples (sharpening) and narrows coverage. Yuan et al. 2025
("From f(x) and g(x) to f(g(x))", research/paper/) find that RL on compositions does teach compositional skills that
generalise to deeper, unseen compositions, and argue that aggregate pass@k over mixed difficulty hides this. Both are
claims about where the trained model's pass@k sits relative to the base's at LARGE k, on tasks with exact verifiers.

We ask it on our own task world, where every answer is checked by running it and the compositional structure of every
task is known: **after GRPO on depth-1..3 list programs, does the trained model solve, at k = n, held-out compositions that
the base never solves in n samples?**

## Tasks (medha/rlscience/tasksets.py, `build_split(seed)`)

List programs of the medha.tasks DSL (12 primitives, 23 parameterised steps), shown by 4 input/output examples, checked on
those and 8 hidden tests. Every task is irreducible up to 3 steps (no shorter DSL program computes the same function).
16 ordered operator pairs (a then b) are held out, drawn with the split seed from the pairs whose composition is usually
irreducible.

| split | depths | composition | role |
|---|---|---|---|
| train | 1, 2, 3 | no held-out pair | GRPO training (256 tasks; one-step functions may repeat with new examples) |
| id | 2, 3 | no held-out pair | unseen functions of the training distribution (secondary) |
| ood-pair | 2, 3 | at least one held-out pair | **primary**: compositions never trained on |
| ood-depth | 4, 5 | no held-out pair | **primary**: deeper than any training task |

No evaluation task computes the same function (on the 30 probe inputs) as a training task or another evaluation task.
Split seed 0 for every run; the exact tasks are saved with each run (split.json) and named by fingerprint.

Prompt: medha.tasks.solver's (no library, no primitives listed: the model writes plain Python). Chat template applied
client side with thinking off (the same function for MLX, HF, vLLM and server backends).

## Models

| tier | models | role |
|---|---|---|
| Mac (M-series, 16 GB) | Qwen3-1.7B 4-bit (mlx-community/Qwen3-1.7B-4bit); Qwen3-4B 4-bit if memory allows | pilot: pipeline, rates, timing; not confirmatory |
| cloud (one H100/A100 80 GB) | Qwen3-8B (16-bit); Qwen3-14B (NF4) if the 8B results are informative | confirmatory |

All Apache 2.0 (medha/core/licenses.py). Base = the instruct checkpoint with thinking off.

## Arms (medha/rlscience/rung.py ARMS)

| arm | learner | advantage |
|---|---|---|
| base | none | - |
| grpo | GRPO, LoRA r = 16 (alpha 32) on q/k/v/o, KL 0.001 (k3, to the adapter-off base) | group-normalised (rl.group_advantages) |
| entropic | same | TTT-Discover's entropic leave-one-out (rl.entropic_advantages) |

Shared settings: 200 updates; 8 tasks an update; group 8; reward **binary** (1 = passes every example and hidden test);
rollout temperature 1.0, top-p 1.0; lr 2e-5 (AdamW, clip 1.0); max 384 new tokens; one on-policy step per batch; a group
with no reward spread is skipped. Mac pilot: the same, except 60 updates, 4 tasks an update, lr 5e-5, max 256 tokens.

Trainer: cloud = core.rl.GRPOTrainer with a vLLM rollout server that loads each new adapter; Mac = core.mlx_backend
MLXGRPOTrainer sampling from the same quantized model object it trains (on-policy by construction).

Seeds: 3 (training seeds 1, 2, 3; same split seed 0). The base is measured once per model (it has no training seed).

## Measurement (medha/rlscience/passk.py)

n = 256 samples a task (cloud), 64 (Mac); temperature 0.6, top-p 0.95 (Yue et al.); 384 new tokens. 128 tasks in each
evaluation split (cloud), 32 (Mac). pass@k by the unbiased estimator 1 - C(n-c, k)/C(n, k) for k = 1, 2, 4, ..., n, per
split and per depth, plus every k = 1..n for the crossover. Samples and verdicts are cached on disk (resumable).

Per split, trained minus base:

- delta(k): mean over tasks of the per-task pass@k difference, with a paired percentile bootstrap 95% interval over tasks
  (2,000 resamples, seed 0);
- crossover k: the smallest k at which the base's mean pass@k reaches the trained model's, when the trained model leads at
  k = 1 (none otherwise);
- solved at k = n (at least one of n samples correct): only trained, only base, both, neither; exact two-sided sign test
  on the discordant tasks.

## Criteria (fixed now; implemented in passk.verdict)

For one split and one training seed:

1. **new skill**: tasks solved only by the trained model outnumber tasks solved only by the base, sign test p < 0.05, AND
   delta(n) > 0 with the 95% interval above 0. ("with sharpening" if delta(1) is also above 0.) A task counts as beyond the
   base when the base has 0 correct of n samples: with n = 256 the base's per-sample success on it is below 1.2% (95%,
   rule of three), i.e. not merely rare in a small sample.
2. **sharpening**: delta(1) > 0 (interval above 0) and not new skill.
3. **narrowing**: sharpening, and delta(n) < 0 (interval below 0): the trained model covers less (Yue et al.'s pattern).
4. **regression**: delta(1) < 0 (interval below 0) and not new skill.
5. **no effect**: none of the above.

Study-level claims (cloud, per model and arm):

- "GRPO teaches new skills on held-out compositions" requires criterion 1 on ood-pair or ood-depth in at least 2 of 3
  seeds, with Holm's adjustment over the two primary splits (core.stats.holm) applied to each seed's sign-test p-values.
- "GRPO only sharpens" requires criterion 2 or 3 on both primary splits in at least 2 of 3 seeds and criterion 1 in none.
- Anything else is reported as mixed, with the per-seed table.
- The id split is reported, never used for the claim.
- grpo vs entropic: the same reading per arm; no direct test between arms is pre-registered (descriptive).

Power (core.stats.sign_test_power, two-sided 0.05): with 128 tasks a split, 10% discordant tasks and 90% of them won by
the trained model, power is 0.81; at 64 tasks it is 0.36. The Mac pilot (32 tasks a split) cannot confirm anything.

## Guards and what is recorded

- Entropy and KL every update (steps.jsonl); a run stops after 5 consecutive non-finite updates (the update is skipped and
  the adapter kept). A run whose train pass rate is 0 for all 200 updates is reported as "no learning signal", not as a
  result about RL.
- Reward hacking: the reward is the exact pass (hidden tests included), so hard-coding the examples earns 0.
- Every run writes report.json (all settings, split spec and fingerprints, held-out pairs, versions, wall-clock, MLX peak
  memory), the adapter, every pass@k sample with its verdict, compare.json / compare.md with the verdict.
- No result is dropped: every seed and arm started is reported, including crashed or stopped runs.

## Commands

Mac pilot (one arm, ~30 min; after the timed pilot frees memory):

    python scripts/run/run_rlscience.py train --backend mlx --model mlx-community/Qwen3-1.7B-4bit --advantage grpo \
        --steps 60 --minutes 18 --batch-tasks 4 --group-size 8 --lr 5e-5 --kl 0.001 --lora-rank 16 --max-tokens 256 \
        --micro 2 --mlx-memory-gb 8 --seed 1 --out results/rlscience/mac-qwen3-1.7b-grpo-s1/train
    python scripts/run/run_rlscience.py passk --backend mlx --model mlx-community/Qwen3-1.7B-4bit --both \
        --adapter results/rlscience/mac-qwen3-1.7b-grpo-s1/train/adapter --n 16 --limit 4 --max-tokens 256 \
        --mlx-memory-gb 8 --out results/rlscience/mac-qwen3-1.7b-grpo-s1/passk

Cloud (one rung = one arm and seed; `medha.rlscience.rung.rung_argv("Qwen/Qwen3-8B", "grpo", 1)`):

    python scripts/run/run_rlscience.py pipeline --model Qwen/Qwen3-8B --arm grpo --seed 1 --backend torch \
        --rollouts vllm --passk-backend vllm --steps 200 --group-size 8 --batch-tasks 8 --lr 2e-05 --kl 0.001 \
        --lora-rank 16 --max-tokens 384 --n 256 --split-seed 0 --n-eval 128 --out results/rlscience/qwen3-8b-grpo-s1

## Amendments

(none yet)
