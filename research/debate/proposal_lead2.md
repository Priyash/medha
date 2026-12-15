# Lead 2 proposal (policy learning under scarce signal): divergence-masked pair credit
Proposer tool: /tmp/lead2/sim.py (simulator, rule comparison), /tmp/lead2/chk.py (100-seed check, doomed-suffix measurement).

**Bottleneck.** About 1.5 of 5 groups carry spread; 3-4 are flat. Flat-group answers are near-identical (entropy 0.05-0.10 nats), so
negative-only gradients vanish (softmax gradient scales with 1 - pi, about 0.01 at pi ~ 0.99). Inside an informative group, GRPO also pushes
down every token of a failed answer, although after the first error the reward is already fixed at 0: in the simulator 45% of failed-token
weight sits after the first error, and 54% of those tokens are correct.

**Abstraction: divergence-masked pair credit.** For each failed answer find its nearest passing sibling by token Hamming distance. Keep the
failed answer's negative weight up to and including the first divergent token, zero it afterwards. Successes get the usual advantage. The
reward is unchanged (so it differs from archive 12: token-level credit, not a new reward; and from archive 8: plain sequence-level GRPO).

**Evidence (toy: 3-position softmax policy over 24 tokens, learnable decoder + bigram, Adam; 1.6 informative groups per 5, n=8; budget 60
informative groups; every rule's lr tuned on 8 separate seeds, table on 30 seeds, 95% CI):**
| rule | gain in held-out pass prob | vs tuned GRPO (paired) |
|---|---|---|
| GRPO (tuned) | +0.099 | |
| pair mask | +0.120 | +0.021 +- 0.011 |
| reuse x4 with importance ratios | +0.098 | -0.001 +- 0.009 |
| reuse x8 | | -0.026 +- 0.010 |
| step size from advantage mass | | +0.006 +- 0.010 |
| negative push on all-fail groups | | -0.009 +- 0.010 |
| successes only | | +0.006 +- 0.014 |
Gain per informative group: GRPO 1.65e-3, pair mask 2.0e-3; seed SD 0.03. 100 fresh seeds: pair mask beats GRPO by +0.020 +- 0.006 at lr 0.3
(wins 76% of seeds) and +0.008 +- 0.002 at lr 0.1 (80%). +0.019 on a harder mix (1.0 informative group per update) and at n=4.
Pair-plus-reuse4: +0.031 at lr 0.1 but -0.058 vs GRPO at lr 0.3 (wins 4% of seeds): reuse is lr-confounded.
**Caveats from the proposer:** the edge is built into the setup (correctness assumed independent of the prefix, per-token accuracy ~50%); a
real LLM's tail after an error is coupled to the prefix; not tested.

**Falsification.** (1) L=1 single-token programs: pair mask must equal GRPO exactly (measured identical, +0.318 both; a control). (2) If under
30% of failed-token weight lies after the divergence in real rollouts, the idea is dead. (3) Reuse claims must survive a per-rule lr sweep.

**GPU test (~2.5 T4 h, offline).** Sample 8 answers for each of 5 tasks per update on the frozen base (KL after 3 updates is 2e-5, so frozen
rollouts are ~on-policy); keep the first 60 informative groups per seed, 3 seeds. Train LoRA twice from the SAME groups: GRPO vs pair mask
(same lr; align tokens with difflib). Measure pass@8 on 600 held-out DSL world tasks and the 250 list_functions. Adopt if the paired
difference >= +1.5 points with CI excluding 0 AND >= 30% of failed-answer tokens lie after the divergence; list_functions is reported, not decisive.
