# Independent strategic review: are we going in the right direction? (15 Dec 2026; a fresh agent, stronger model, own view formed first)

**Verdict: partly drifted, and at the wrong scale.** The live study is generic small-scale RLVR. It cannot finish its own replication rule in the budget and no longer measures
what CAC, CPS and CSE are about (does the next task get cheaper; does old knowledge stay intact; does the system decide what to write).

Facts that decide it: (1) 6 rungs x 8.5 h = 51 GPU-h against 18 Kaggle hours and an A100 refused 6 of 6: only seed 1 can run, the headline needs the arm ahead in 2 of 3 seeds, so it is
unreachable in this window by design. (2) Little signal: 3-4 of 5 groups flat, KL 2e-5, ~90-token answers, 1 of 24 proposals learnable. (3) Scale: 16k rollouts an arm is 1/12 of Absolute Zero,
1/333 of R1-Zero, ~1.4M generated tokens against STP's 51B; AZR at 3B gained +5.7 then plateaued; R1's 7B and 16B bases showed no gain; distillation beat RL at 32B (72.6 vs 47.0).
CORRECTION: "small models solved 0" in the AlphaProof follow-up concerns Gemini Flash at inference on Erdos problems, not a 4B model on list_functions; that paper has no 4B evidence either way.
(4) Yardstick: the DSL reaches 39 of 250; the same 250 functions repeat across seeds, so the effective n is 250, not the 750 behind section 21's power table: recomputed with medha.stats, the
pass@4 sign test at discordance 0.10, win share 0.70, Holm over 2 has power 0.34 (section 21 said 0.82). The per-sample re-judge is more sensitive (0.61 at +1 point), which is exactly where
gains from format or sharpening show up. (5) What has been SHOWN is narrow: confirm4 lives in a hand-built single-chain world (4 chains: inconclusive); templates were inert; expert iteration was
recall (1-2 of 30); the one model-level generalisation lead (compile pilot, 11 of 36 uncovered tasks) was registered as selfteach5 and NEVER RUN; CPS at 4B generalised to new phrasings 0.000; CSE
exists only on a synthetic stream.

Alternatives (information per GPU-h / goal fit, 0-5): A stay the course 1/2; B a stronger base on paid A100 2/2; C distil from an open 32B coder with the verifier as filter 4/2 (a positive control: it
measures the teacher, not self-evolution); D the symbolic world, transfer across lineages, CPU 2/3; E inference-level CAC (a memory of verified programs plus repair over a stream of DEV tasks, measure
samples-to-solve against no-memory and shuffled-memory controls) 4/4; F hybrid E then C with a keep/undo gate per write (CSE) 4/5 but too much to build in 2 weeks; G fix CPS on new phrasings 3/4.
Recommendation: week 1 (~18 h): run A1-A4 on a seed-1 world arm's logs; launch the anchored arm only if the flat share < 0.70 and >= 3 learnable new tasks per round; otherwise ~3 h on E and ~4 h on C
(one teacher-distilled LoRA and one on the 4B's own verified samples at equal budget), both re-judged per sample on TEST. Week 2: ~3 h on selfteach5-s1, then F. Gate on day 5: if C does not beat the
base by >= 2 points per sample on TEST (p < 0.05), stop all 4B RL on list_functions and make E's cost-to-solve the yardstick.
Would change its mind: seed 1's flat share below 0.5 by rounds 6-10 with >= +3 points on TEST, parse rate unchanged, world arm lower; or C failing to move list_functions at all.
Probabilities (its own): current direction, a credible replicated positive within 2 weeks 3%; recommended path 25% (a weaker claim: a distillation positive measures the teacher).
