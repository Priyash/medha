# Absolute Zero (AZR) digest
L123 = absolute_zero_ML.txt:123. Skipped: 1292-1740 refs; 2100-2735, 2786-2940 example transcripts; 2975-3315 plot dumps; 3326-4270 Llama transcript, prompts, vibe checks.

## 1. What was done
- One LLM is proposer and solver; a Python executor validates tasks and verifies answers (L154, L211-218).
- Tasks are (program, input, output) triplets: deduction, abduction, induction (induction: write p from half the I/O pairs plus a message) (L376-594).
- Proposer reward = 1 - mean solve rate over G=8 rollouts, 0 if rate is 0 (L274-285). Solver reward binary (L293). Format penalty -0.5/-1 (L300-303).
- Task-Relative REINFORCE++: one baseline per task x role (6), no KL (L856-866, L1824-1825).
- Seed: one identity function (L648-651). Qwen2.5 3B/7B/14B, Llama3.1-8B (L874-877).

## 2. Numbers that matter
- Batch 64x6/step; lr 1e-6; AdamW; grad clip 1.0; entropy 0.001; PPO epochs 1; rollouts 1; temp 1.0; K=6 references; max programs 16384 (L1812-1831).
- Seed buffer = 4 x batch (L788). Determinism check j=2 runs (L841).
- Table 3 says 500 steps (L1821); curves end near 280 (L1995), 400 for 14B (L3301). A800s, 3-5 days per run, GPU count not given (L1804).
- Qwen2.5-7B greedy AVG: Coder 50.4 (+10.2), Base 46.8 (+7.0), best zero baseline ORZ 48.6 (L906-909); margin 1.8 (L939).
- Math transfer +10.9/+15.2 vs +0.65 for code-RLVR (L944-945).
- Scale 3B/7B/14B: +5.7/+10.2/+13.2 (L1000). Llama +3.2 vs SimpleRL +4.5 (L962-963).
- Ablation overall avg: deduction only 43.3; no induction 43.8; no references 43.8; solver-only 45.4; full 46.8 (L1093-1097). No references cost 5 math points (L1131).

## 3. What failed or was abandoned
- Error-prediction task: no change (L4288).
- Composite-function curriculum: no gain; model learned f(g(x))=g(x) (L4310-4312).
- LeetCode seed: faster start, same coding plateau, lower math (L4319-4322).
- Recency sampling of references: possible collapse (L4325).
- Complexity and diversity rewards: no significant effect (L4346); only additive aggregation was stable (L4377).
- Stripping comments/docstrings or globals hurt (L4389, L4398): hints let the solver escape unsolvable tasks (L4390-4392).
- Seen: proposer inflates complexity (L2777); mildly adversarial rewards (L2756); Llama "uh-oh" chain of thought at step 132 (L3324).

## 4. What they do that we do not
- Proposer trained on learnability; worth only +1.4 (L1135).
- Proposer sees K=6 uniformly sampled past tasks; short batches are refilled from the buffer (L796-802).
- Gold answers come from running the proposer's program (no hidden tests); determinism and forbidden-module filters (L825-841, L1857-1860).
- Per-task-type, per-role baselines.
- One rollout per prompt, 384 prompts/step, full fine-tune (we use 8x8 answers, LoRA, lr 1e-5).

## 5. Stated limits and weak support
- Stated: deterministic programs only (L837); safety unaddressed (L1273-1276); proposer under-optimised (L1136); recommend E2B sandbox (L1803).
- Weak: ablations are single 7B-base runs 1-3 points apart, no seeds or intervals found (L1093-1097).
- AIME scores move in 3.3-point steps (L908).
- Reported checkpoint unstated.
- Zero data ignores the coder prior, which mattered (L990).
- "Implicitly optimises complexity" is correlational (L2768).
- Inference (mine): with G=8, reward 1-k/8 peaks at k=1, favouring near-unsolvable tasks.

## 6. Testable implications
1. **Dead groups.** AZR zeroes all-fail and all-pass tasks. Check: from existing logs, count 8-answer groups with zero reward variance; if above about 40%, add a pass-rate filter.
2. **References beat proposer training** (-5 math points vs +1.4; L1131, L1135). Check: from logs, compute unique-task rate; if tasks repeat, show K=6 past accepted tasks in the proposer prompt, and run a 50-update A/B.
3. **Trivial tasks and hints.** Identity shortcuts appeared (L4311) and removing hints hurt (L4389). Check: scan proposed tasks for output==input or constant output, and for missing descriptions.
