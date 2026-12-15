# Lead 4 proposal (recency / unboundedness): a coverage-accounted proposer, measured by a chain-linked rating
Proposer tools: /tmp/lead4/sim.py, extra.py (CPU, imports medha.stats). Toy numbers are [measured, toy].

**Bottleneck.** Improvement stalls when the LEARNABLE MASS runs out (the share of proposals with reward spread, plus the share that are new), not
because of KL. The 3-point curve (base / half-way / final) cannot say which stall it is: at ~250 effective probes it lacks the power to separate
"still improving" from "flat".

**Abstraction.** State = (solver ability per skill, per-cell visit counts, proposer weights). Rating: Bradley-Terry over checkpoints x a FIXED
probe set is, conditional on discordant pairs, delta = log(wins/losses) (the McNemar form). Three checkpoints give three links and one free
additivity check z = (d_BM + d_MF - d_BF)/se. "Still improving" = sign test of F vs M (medha.stats.sign_test); "decelerating" = one-sided Fisher
exact test of (w1,l1) vs (w2,l2). Mechanism = a visit-count penalty on proposal logits, -1.5 log(1 + n_cell), plus retiring mastered cells.
Closest archive entries 11 and 8 (~40% overlap): a ledger over the proposer's task space, not a sampling allocation and not a refit window (4).

**Evidence (toy co-evolving proposer/solver over a finite task space; probe pass at base / half / final; 600 steps, 16 seeds, equal compute, lr 0.04):**
| arm | base | half | final |
|---|---|---|---|
| base | .054 | .135 | .236 |
| coverage | .054 | .182 | .346 |
| archive replay | | | .239 (no effect: the toy's interference is mild, so it cannot judge replay) |
| anchor | | | .077 (saturates at step 92) |
| refresh | | | .103 |
Coverage minus base at final: +0.110, CI [0.090, 0.128], ahead in 16/16 seeds. Horizon 1500: base gains .095/.137/.143/.146 per 300 steps; coverage
.164/.180/.165/.146: coverage reaches 0.35 ~1.4x sooner, does NOT remove the ceiling. Anchor/refresh only matter if the trust region binds; measured KL 2e-5
says it does not, so reference refresh is not the lever here [inference]. Statistic at n=250 probes: frozen-after-M false "improving" rate 0.01
(calibrated); power 0.94 at discordance 0.177 and win share 0.78; deceleration flagged 0.80 when learning is frozen after M, 0.04 when it
accelerates. Analytic power at discordance 0.04-0.08, win share 0.7 is only 0.15-0.35; 80% power needs ~863 probes. Triad z: P(|z|>1.96) = 0.000
(base), 0.003 (coverage): conservative, untested for power (the toy has no real forgetting).

**Falsification.** (1) <= 20 discordant pairs between M and F: verdict must be "undetermined", not "flat". (2) A solver that gains on skill A and loses on B
between M and F: the triad z must fire; if it stays < 1.96 with >= 40 discordant pairs per link, drop the additivity claim. (3) All proposals in the
10-60% band but each cell a near-duplicate of one behaviour: a ledger keyed on (skill, level) shows nothing, falsifying a ledger keyed on cells without
behaviour signatures.

**GPU test (~1 T4 h, no training).** Evaluate the existing base, half-way and final checkpoints of each arm on >= 600 fixed probes (250 list_functions + a
frozen world set) at pass@4. Offline on the proposal logs: share of final-third proposals whose behaviour signature was already seen, and the band
share. Rule: F>M sign test p<0.05 and win share >= 0.7 = "still improving"; Fisher deceleration p<0.05 = "saturating"; < 20 discordant pairs =
"undetermined". If the duplicate share at final is >= 2x that at half and the band share fell, build the coverage arm.
