# Lead 3 proposal (amplification then distillation): flip-ledger + edit-contrast distillation
Proposer tools: /tmp/lead3/sim.py, exp.py, exp2.py, exp3.py. Amplifier = the executor-grounded repair tree (archive 13).

**Bottleneck.** Distilling the repair tree is limited by the number and transferability of positives, not by waste on easy tasks. Calibrated to
base p1 ~ 0.13: the simulated tree solves 50% of fresh tasks, of which 22 points are FLIPS (every draft fails, a repair fits). 32% of tasks are
hopeless (no fit after 8 calls) and eat 52% of amplifier calls; tasks with p1 > 0.5 are 2% of tasks and 1% of calls, so early exit already makes
"wasted amplification on easy tasks" a non-problem. SFT on one-shot verified answers (archive 6) trains a task-to-answer jump with little
cross-task transfer [inference]. Closest archive entries 6 and 5; proposer's overlap estimate ~60%.

**Abstraction: flip-ledger + edit-contrast distillation.** Per task keep counts (drafts failed, repair fit). Training pair = (failed draft, its
minimal repair) with a DPO-style contrast on the same task: shared prefix/suffix cancel, so the gradient lands on the decisive edit tokens,
which are the shared error type (transferable) rather than the task-specific answer [inference]. Operator "mix" = SFT on all shown-fit answers
+ edit-contrast on flips. The flip rate per cluster is the convergence monitor (0 = distillation complete).

**Evidence (simulator, 20 seeds, 1,200 calls per round, target = initial tree success 0.509; "match" = held-out one-shot p1 >= target):**
GRPO: p1 0.33 at round 60, never matches (0/20). SFT-all (answer only): matches at round 30 (33.7k calls), p1 0.66 at round 60. Flip-only SFT:
p1 0.21, never matches (gating to flips discards ~78% of the signal: harmful). Mix, rounds to match by ke (edit-pair share of gradient going to
shared skill; SFT assumed 0.25): ke 0.25 -> 30 (= SFT-all); 0.40 -> 26; 0.55 -> 23; 0.70 -> 21 (23.6k calls); 0.85 -> 19.5. Break-even at
inference: 5.0 calls per amplified task; the 1-call student pays back after ~6.0k queries (mix) vs ~8.5k (SFT-all). Repair-gate (skip repairs
on predicted-hopeless tasks): oracle 19 rounds, AUC 0.84 -> 20, AUC 0.65 -> 22, random 23.5: a minor lever (<= 10%). Consensus labels on fresh
inputs add nothing (label precision 0.904 first-fit vs 0.911 consensus; flips have a single fit).
**Proposer's net claim:** at most ~1.4x fewer rounds than SFT-all, and only if ke/ks >= 1.6; flip-gating and consensus labels are dead; a LEVEL
claim, not compounding. ke = 0.7 and the p2 law are ASSUMPTIONS, not data.

**Falsification.** (1) Median normalised token edit distance of (draft, repair) pairs > 0.5 (repair rewrites the program): locality fails, mix =
SFT-all. (2) Among flips, > 25% fit the shown pairs but fail hidden tests (simulator assumed 10%): distilling them poisons the policy. (3) Repair-fit
rate on failed drafts at equal calls <= resample pass@8: flips = the pass@8 set, and the proposal reduces to archive 6.

**GPU test (~2.5 T4 h).** Harvest (~1 h): run the tree on ~600 DSL-world tasks; if < 40 flips, stop. Train (~0.8 h): two LoRAs on the same flip set,
equal steps: A = SFT on the repaired answer; B = DPO on (failed draft, repair) pairs + the same SFT term. Evaluate (~0.7 h): ~300 fresh held-out
world tasks at k=4; list_functions pass@4 secondary. B confirmed if the paired-bootstrap lower bound on (B gain / A gain) > 1.0 and the point
estimate >= 1.6, with no regression > 2 points on untouched tasks.
