# Plan (improver, 15 Dec 2026)

## 1. Zero-GPU analyses (one script, per arm and seed)
Group = a rollouts.jsonl row; flat iff max(rewards)-min < 1e-9; A = r - mean(r).
- **A1 flat share.** F(round, kind) = flat/groups, split all-zero, all-one, partial; "identical" = flat with equal answers. Theil-Sen slope over rounds, bootstrap over u. F >= 0.70 in rounds 6-10: starved, H2/H4 nulls uninformative. Informative groups per update, anchored/world < 1.25: H2 null expected by mechanism. Identical >= 0.5 of all-one flats: collapse. Also entropy (first 5 vs last 5 step rows), nonfinite, skipped.
- **A2 failed-token tail.** Per non-flat group, best = argmax r; for answers with r_i < best: d_i = first differing whitespace token vs best (difflib), w_i = |A_i|, L_i = length. Tail = sum w_i(L_i-d_i) / sum w_i L_i. N = sum_{A<0}|A|L / sum|A|L. Control: d_i ~ U(0, L_i). Run E3 only if tail >= 0.40, N >= 0.55, tail beats control by >= 0.05.
- **A3 proposals.** Per round: valid share; dup = valid and not new; learnable-new count; cumulative distinct fp. Supply bounded: dup >= 0.6, or learnable-new < 3 in >= 5 of 10 rounds, or fp increments in rounds 6-10 < half of 1-5. Valid < 0.3: proposer is the bottleneck.
- **A4 reward vs held-out.** First-visit mean world reward by round (first appearance of `task`). "Recall": first-visit slope <= 0 while revisit reward rises. "No transfer": reward up, per-sample list_functions CI contains 0 (half-way adapters). Report realised discordance and win share against design 0.10 / 0.70.

## 2. GPU experiments
Kaggle's 18 h holds two 8.4 h rungs: E1 first; E3 on Colab or after seed 1.
- **E1 repair vs resample, equal calls (1 h, base).** 350 tasks (250 list_functions + 100 world), 4 replicates. REPAIR: 4 drafts + 1 repair each from the failing shown-pair trace. RESAMPLE: 8 drafts. Answer = first shown-pair fit, scored on hidden tests. Paired permutation on per-task means. A sign test is weak (discordance .08, win .65: power 0.28; needs 1,150 tasks); assuming paired SD 0.16 (re-estimate), MDE +2.4 points at power 0.8. Gain >= +2.5, p < .05: build repair into the proposer or test stage. Gain < +1: drop it. Between: stop.
- **E1b shown-pair precision (E1's resample arm, no extra GPU).** W = share of shown-fit samples failing hidden tests, cluster bootstrap over tasks (~500 fits, CI about 0.07). W <= 0.15: shown pairs may reward unlabeled tasks. 0.15-0.30: shortest fit only. > 0.30: kill.
- **E3 negative-weight replay (<= 1 h).** Replay logged groups from updates 1-60 of seed 1's world arm, no generation. Weight on A<0 tokens = 1, 0.5, 0. Read (i) mean token logprob of successful answers on updates 61-80, (ii) per-sample list_functions k = 16 (power 0.61 at +1; MDE ~1.5). Reduced weight wins (ii) by >= 1.5, p < .05, or (i) by >= 0.02 nats with (ii) not negative: future arms down-weight negatives. All within 1: drop. Weight 0 >= 0.5: RAFT suffices.

## 3. Kill list
- Pair-credit mask (L2): oracle mask; random cut matches (+.019 vs +.023).
- Flip ledger + DPO (L3): 1.4x is the injected ke; tree .501 < pass@8 .539.
- Coverage proposer, BT rating (L4): +0.009 at 10x task space; power .15-.35.
- Invariant-mask memory (L1): drops 13.3% of execute-all hits; 42% wrong fits.
- Thinking (27x cost), memory slots (paraphrase 0.000), TTT (withdrawn).
- Parked on A1: sequential sampling, output-distance credit.

## 4. New idea
None emerged. Each combination reduces to an archive entry: shown-fit-gated positive-only training is expert iteration (6, 9); repaired-edit negatives are 13 plus an oracle mask; a flatness-rewarded proposer is 8's band. The real cross-review insight (failed mass after divergence; 97% per-token accuracy favours dropped negatives) is a measurement (A2, E3), not a method.

## 5. Why the programme fails (order)
1. Signal starvation: 60-80% flat groups, KL 2e-5; true gain near zero, invisible to pass@4 (power 0.08 at +1).
2. Supply: anchored proposals mostly duplicates (canary 10 of 24 new, 1 learnable), so anchored ~ world; only 16% of list_functions is DSL-reachable.
3. Budget: six rungs x 8.4 h ~ 50 h against 18 Kaggle hours; a missing arm fails its hypothesis.
