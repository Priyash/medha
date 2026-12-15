# Reviews (critic = attack, verifier = independent reproduction), 15 Dec 2026

## Lead 2: divergence-masked pair credit
**Critic (novelty 2, evidence 2, testability 3, validity-risk 4; REVISE).** The edge is a "drop negatives" effect. In a copy of the simulator with a
coupling parameter and configurable per-token accuracy, same lr-tuned 30-seed protocol: L=3, ~50% accuracy: pair +0.021, raft (successes only) +0.006.
L=12, ~97% per-token accuracy (failures are a few wrong tokens in an otherwise right program, like a real LLM): GRPO +0.068, pair +0.123 (+0.054 +- 0.004
vs GRPO), raft +0.166 (+0.097 +- 0.006). L=24: pair +0.095, raft +0.149. So pair mask is a weaker plain rejection-sampling fine-tune (archive 6), overlap
60-65%. Coupling does not threaten it only because the mask never touches post-error tokens; the toy cannot show pair mask losing. Real validity: KL 2e-5
after 3 updates means 60 informative groups at LoRA lr give a real GRPO gain near zero; difflib alignment of real 90-token answers; style-only divergences.
Survives: the measurement "share of failed-token weight after the divergence" (CPU, on rollout logs) and the reframing "limit negative weight".
**Verifier (PARTIAL).** Every number reproduces (GRPO +0.0989, pair +0.1203, paired +0.0214 +- 0.0109, raft +0.006, 45.4% of failed-token weight after the
first error, 54.2% of those tokens correct; fresh seeds +0.0233 +- 0.0078), except "1.6 informative groups per 5" which measures 1.18. Tuning and
evaluation seeds are disjoint, equal lr grid. BUT sim.py:80-86: the "nearest passing sibling" is always the target (exact-match reward), so the mask is an
ORACLE first-error mask. A control "randcut" (cut at a random position, ignoring sibling and target) gets +0.019 +- 0.009, matching pair's +0.023; "neghalf"
(failed-answer weights x0.5) +0.008. Robustness: L=5 pair +0.0067 (randcut +0.0065); easier +0.029 (randcut +0.029); n=16 +0.023; harder +0.010 n.s.
**Net:** the toy does not support credit assignment; it supports "less negative mass helps", the more so the higher the per-token accuracy.

## Lead 3: flip-ledger + edit-contrast distillation
**Critic (novelty 1, evidence 1, testability 2, validity-risk 4; REVISE).** The 1.4x is a parameter, not a result: "mix" differs from SFT-all only by the
constant ke on flips; at ke/ks = 1 mix IS SFT-all (rounds-to-match, 16 seeds: SFT-all 30.5, ke .4 -> 26 (1.17x), ke .7 -> 21.5). No DPO term, token
structure or edit locality exists in the sim. The amplifier fails the proposer's own falsification test 3: tree success 0.501 vs plain resample pass@8 0.539;
mean p2 0.112 < mean p1 0.128; with p2 = p1 tree 0.557 vs pass@8 0.612; the tree wins only if p2 is independent of p1 (tree 0.474 vs 0.395): flips are largely the
pass@8 set. Rewrite-vs-edit is the ke=.25 row: locality fails and it collapses to archive 6 (overlap ~80%, not 60%). The sim cannot express likelihood
displacement (DPO on near-identical pairs lowers both answers): with a displacement term d = 0.5 at ke .7, median 46.5 rounds with 4 of 16 seeds never matching; at
d = 1 all 16 miss; break-even d ~ 0.3. The GPU test measures the wrong quantity (flip-only SFT never matches: p1 0.21; eval of 300 tasks at p1 ~ 0.1 detects only
+4-6 points). Cost is feasible: ~130 flips per 600 tasks in the sim.
Survives: the flip rate as a convergence monitor; a ~0.5 h harvest that measures the REAL flip count, the median normalised edit distance of (draft, repair)
and repair-fit vs resample pass@8 at equal calls. Drop the DPO arm. If a contrast term is ever wanted: SFT + a small margin on edit tokens vs SFT-all on ALL shown-fit answers.
**Verifier (PARTIAL).** Every claim reproduces on proposer seeds and fresh seeds (tree 0.501 / 0.492; flips 21.7 / 22.1 points; hopeless 32% of tasks eating 52% of
calls; GRPO p1 0.331, 0/20 match; SFT-all matches at 30 (28 fresh); flip-only p1 0.205; mix 30/26/23/21/19.5 by ke; repair-gate 19/20/22/23.5), EXCEPT label
precision: 0.741 first-fit vs 0.744 consensus, not 0.904 (sim.py:3 sets FW=0.04, whose comment says ~0.9; 0.904 only appears at FW ~ 0.01; "consensus adds nothing"
still holds). Bugs: sim.py:81-82, ke is INJECTED: held-out p1 depends only on the shared skill s, per-task a never reaches held-out tasks, so raising ke moves
gradient from a useless channel into the useful one; at ke = .25 mix = SFT-all exactly, so the whole 1.4x is the assumed ke. Step sizes (eta_s .03, eta_a .5) are not
norm-conserving and GRPO uses the same untuned step sizes as SFT: "GRPO never matches" is an artifact (x5 step sizes: SFT-all 8 rounds, mix 5, GRPO 24; x20: 3, 2, 7).
Robustness (seeds 200-219, SFT-all vs mix ke .7): heavy-tailed difficulty 30.5 vs 21; p2 independent of p1 29 vs 21; the gap stays ~1.5-1.6x under rescaled step sizes.
**Net:** the simulator supports only "mix beats SFT-all iff ke exceeds ks".

## Lead 4: coverage-accounted proposer + chain-linked rating
**Critic (novelty 1, evidence 2, testability 3, validity-risk 4; REVISE).** The log-count penalty is a count-based exploration bonus and STP already
re-weights for diversity (stp digest); the "ledger over cells" is archive 8's band + a counter; the Bradley-Terry rating reduces to a McNemar / paired sign test
(the proposer says so) and the triad z never fires (P 0.000 / 0.003). 12 seeds in a modified toy: coverage beat base in 12/12 in every variant (default +0.108 on
base .236; 400 instances per cell or no memorisation +0.086 on base .70; proposer 30% uniform +0.057; all combined +0.021 on base .957 = a ceiling effect).
Ablation: penalty alone .320, retiring alone .247, base .233: the log-count penalty is the lever. The toy proposer is a greedy reinforcer that collapses onto cells
by construction. Power 0.15-0.35 at realistic discordance 0.04-0.08, so the "20 discordant pairs" rule most likely returns "undetermined". Cell keys in an open task
space need behaviour signatures that do not exist yet.
Survives: the calibrated per-link sign test with an explicit "undetermined" rule; the offline duplicate-share and band-share diagnostic on existing logs.
**Verifier (PARTIAL).** All numbers reproduce on proposer seeds, and on fresh seeds within noise (coverage-base +0.096 [.083,.109], 16/16). Bugs: sim.py:71
fisher_decel tests the WRONG TAIL (P(wins1 <= w2) instead of P(X1 >= w1)); fixed, the false-deceleration rate on accelerating arms is 0.07 / 0.05 (was 0.04 / 0.01) and
power when frozen is 0.71 (was 0.80). "Retire only" gains just +0.015 [.004,.026]: almost all of the effect is the revisit penalty interacting with the toy's built-in
revisit memorisation (sim.py:50, m = vis/(vis+6)); with memorisation off the effect survives (+0.088; retire-only +0.063). With a 10x larger task space the gain
nearly vanishes (+0.009 [.007,.010], 8/8; retire-only +0.001). "Does NOT remove the ceiling" is unsupported (at T=1500 base .654, coverage .837, both still gaining .146 per 300 steps).

## Lead 1: invariant-mask behaviour memory
**Critic (novelty 2, evidence 2, testability 4, validity-risk 4; REVISE, otherwise DROP).** (1) The memory adds nothing over plain search and is less valid: behaviour-deduped
enumeration over the same 23 steps, shortest fit, takes 5 s to depth 3 and 44 s to depth 4; on list_functions: depth 3 = 29 right / 7 wrong, depth 4 = 39 right (the
archive's 39) / 11 wrong; the mask memory = 26 right / 19 wrong. Wrong-fit share 42% (memory) vs 22% (enumeration). (2) The .92 comes from a tiny search space, not from
latent-grammar structure or the ground-truth upper bound: memory of 10,000 entries .92 same grammar / .86 other grammar / iid depth 2-3 .91 / list_functions 26;
depth <= 3 (2,215 entries) .92 / .83 / .94 / 29; depth <= 2 (323 entries) .82 / .76 / .96 / 30 (but 8.5k execs/task: edits and compositions do the work); a random
15% of ground truth (4,476 entries) .92 / .76 / .89 / 29. The method is depth-limited enumeration. (3) VALIDITY: shown-pair fits are wrong 42% (memory) and 22%
(enumeration) of the time on list_functions, 7-10% of tasks even in span, 9% on iid depth 2-3: archive 13's "near-verifier" claim holds only for in-DSL tasks; a
pre-solver that skips generation on any fit returns a wrong answer on 42% of its hits. (4) Novelty ~60% overlap (archive 1, 2: verified library + exact execution); only
the invariant-mask key is new, and at N=3000 it ties execute-all (.90 vs .90), saving 2.3x compute. (5) This is CPU search, not learning: any union gain is "system,
not model".
Survives: the key prunes soundly (false prune 1 in 100); the 2.3x saving; text retrieval degrading with memory size.
**Verifier (PARTIAL).** The table reproduces exactly on the proposer's seeds and holds on fresh seeds (mask .92 at N=9989, sig .62-.68, text .59-.61; list_functions mask 26 (17+9) and 32
(22+10) fresh; fits that fail hidden tests 19 of 45 and 14 of 46; true program wrongly pruned 1/100 and 0/100). BUT the proposer's OWN falsification tests fail: (test 1) on
list_functions at N=9989 execute-all gets 30 hits and the mask 26: it drops 4 of 30 = 13.3% (threshold 2%) and finds 0 hits execute-all misses (62k execs/task vs 234k);
(test 2) with 600 probes (lengths 0-12, values -5..30) 8,576 of 80,008 merged-away programs (10.7%) are actually distinct (threshold 1%): the 60-probe hash (bmem.py:34, lengths 5-8,
values 0-9) silently discards functions, so "nothing is forgotten" is false. Unfair baselines (bmem.py:112,116): the mask gets a 1000-append stage and composition, execute-all gets
none; text and sig get 50-entry shortlists; the mask runs ~2x the executions of sig (1487 vs 749 at N=9989). The "~1.5k execs/task on list_functions" is never printed by the script:
measured 62,302. No leakage found.
