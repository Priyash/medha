# Self-evolving intelligence (Layer 3): where Medha stands (1 December 2026)

## What self-evolution means in Medha now

Medha decides what to practise, checks what it learns against the outside world, and keeps or undoes each change on its own.

| Piece | Status |
|---|---|
| Learn only what the world can verify: execution (A), time-resolved events (B), independent source clusters (C) | tested |
| Learning-progress curriculum over cells; domain gate requiring an externally certified verifier | tested |
| Verifier ensemble, Learn-then-Test thresholds, generation–verification gap check | tested |
| Unattended loop: sealed audit, exact rollback, quarantine, halt, hash-chained ledger, external-audit revocation | tested |
| Bounded self-tuning of its own heuristics (sealed A/B, Holm) | tested |
| Reach: amplification margin + self-distilled search policy | **survived** (the only L3/L4 mechanisms with an effect) |
| **Challenger**: proposing its own tasks (curiosity) | **falsified**, see below |

## The challenger experiment

The challenger proposes its own tasks: regret-curated edits over the current vocabulary, with a novelty gate and ANNECS tracking.

**Setup:** `research/challenger_experiment.py` (`medha/curriculum/challenger.py`).
- The growing hierarchical world.
- Wake search is the surviving policy channel.
- Every arm gets the same task count and the same search budget.
- 10 seeds × 12 generations.

| Regime | World-only / replay | Challenger | Random edits | Frozen encoding |
|---|---|---|---|---|
| World supplies 30 tasks; 10 replaced by self-proposals | **0.827** | 0.746 | 0.768 | 0.738 |
| World supplies 10 tasks; 20 slots filled by self-proposals or by replaying unsolved world tasks (exploratory) | **0.589** | 0.383 | 0.43 | 0.368 |

**Paired differences (95% CI):**
- **Challenger minus world tasks:** [-0.081, -0.207, 0.031] (the CI includes 0, but the effect is negative and nowhere near a gain).
- **Challenger minus replaying unsolved world tasks:** [-0.206, -0.347, -0.093].
- **Challenger minus random edits:** [-0.022, -0.083, 0.035] (normal regime) and [-0.047, -0.101, -0.001] (scarce regime).

**ANNECS** (novel self-made tasks created and later solved) grows steadily, faster for random edits than for regret-curated ones. So the open-endedness signal does exist, but the novelty Medha creates for itself does not help it learn the world. Even when external tasks are scarce, re-attacking the world's own unsolved tasks is far better.

**Verdict: falsified.** It is consistent with the literature: without new information, self-improvement saturates (Song et al.). Medha's own tasks carry no information about the world's structure. The challenger stays in the code as a tested utility. It is not wired into the loop.

## What this says about self-evolving intelligence

1. **It is fed by the world, not by itself.** In every test, what moved Medha forward was (a) verified external input, and (b) reach: deeper, cheaper search, distilled from its own verified solutions.
2. **Where self-proposed tasks could still matter:** domains where the task *is* the goal and an exact evaluator exists. Examples are inventing faster algorithms, new proofs, or better kernels (AlphaEvolve, FunSearch). There, novelty is the product rather than a proxy for learning the world.
   - **Next test:** a challenger whose objective is improvement against an evaluator (for example, the shortest program for a given behaviour), with an evaluator-guided search as the control.
3. **Replay of unsolved external tasks is a strong, cheap curriculum.**
   - *Candidate improvement:* a replay queue of unsolved world tasks in the CAC loop, prioritised by staleness. It needs its own compute-matched test against fresh tasks.

## Scorecard

10 mechanisms tested against compute-matched controls; 2 survive (reach and the self-distilled search policy).
