# Unbounded self-evolving intelligence: what Medha can claim, and how it is measured (1 December 2026)

## The verdict, from sweep 4 and Medha's own record

**Closed-loop unbounded self-improvement is ruled out.** Four things rule it out:
- **Information theory:** a closed loop cannot gain information about the world.
- **Löb and Rice:** a system cannot certify its own verifier.
- **Medha's challenger:** self-made novelty rose while world information stayed at zero.
- **The literature:** no published loop sustains progress except against an exact external evaluator.

**What is achievable is verifier-bounded open-endedness:** capability with no fixed ceiling, sustained as long as all four of these hold.

| Condition | Formal statement | How Medha measures it (`autonomy/meter.py`) |
|---|---|---|
| C1 Information | New verified information per cycle, V_t, is not summable (V_t ~ t^a with a > −1) | the exponent's CI from ledgered verified bits |
| C2 Reach | Reach cost stays sub-exponential in depth as the library grows | trend of the depth-cost slope over cycles |
| C3 Capacity | No accumulated interference; the sealed frontier never drops | count of frontier drops (exact rollback should keep it at 0) |
| C4 Returns | r > 0 with C1 means unbounded (no ceiling); r ≥ 1 means compounding | elasticity of sealed capability with respect to cumulative verified input, with CI |

**The strongest honest claim to aim for:** "Across G generations, the sealed frontier rose monotonically with exact rollback; the depth-cost slope improved by X; verified information per unit compute did not decay; measured r = [CI]."

No self-improvement loop has published a compute-matched r. Medha's would be the first.

## What was tested this round (pre-registered, compute-matched)

| Lead | Result | Verdict |
|---|---|---|
| Lead 4: value head over the counted bigram (expert-iteration refits), 30 seeds | share +[0.016, -0.007, 0.041] at budget 150 and +[0.007, -0.016, 0.032] at 600; depth slope −6% to −11%; evals −5% to −12% | **falsified** on share (a small efficiency gain only). Counted statistics are near the ceiling in this world; more reach must come from library depth. |
| Lead 1: target-anchored variants (self-proposal tethered to a target), 20 seeds | share solved: replay 0.538, random variants 0.243, TAV 0.222; TAV − replay [-0.316, -0.445, -0.186] | **falsified**. With the policy refit between rounds, re-attacking the real target beats any self-made stepping stone. |

**What this means for self-proposal:** it is dead in Medha for learning the world, both untethered (the challenger) and tethered to a target (TAV). It survives only where the artifact is the goal and the evaluator is exact (Lead 2 below).

## Discovery mode (Lead 2): built and tested

**Setup:** `compounding/discovery_portfolio.py`, `research/discovery_experiment.py`.
- **Problems:** superoptimisation. Find a strictly shorter program equivalent on a sealed test set (the exact evaluator).
- **Search:** evolutionary window replacement.
- **Learning:** rewrite rules are kept only if they hold as general equivalences on fresh inputs.
- **Compute:** equal evaluator calls per problem across arms. Rule verification is charged as an evaluation.

**1. Fixed portfolio** (30 problems, 20 rounds, 10 seeds; pre-registered endpoint: reduction per 1,000 evaluations after 20 rounds).

| Comparison | Result (95% CI) |
|---|---|
| shared − local | [-0.04, -0.26, 0.18] |
| shared − independent | [-0.36, -0.58, -0.13] |

**Falsified.** The curves explain it:
- At round 1, shared rules lead (72.4 vs 64.9 records); they are still ahead at round 3 (95.3 vs 87.7).
- By round 20 every arm reaches the same ceiling (about 117).

A fixed portfolio has finite redundancy, so sharing only speeds the approach to the ceiling. This is the same stall the AlphaEvolve ω note reports.

**2. Problem stream** (pre-registered before running). 5 new problems arrive per round for 20 rounds; endpoint: records per 1,000 evaluations on arrivals in rounds 11–20; 20 seeds.

| Arm | Late records per 1,000 evaluations |
|---|---|
| independent | 133.3 |
| local rules | 123.31 |
| **shared rules** | **138.53** |
| shared-random (size-matched unverified list) | 144.45 |

| Comparison | Result (95% CI) | Reading |
|---|---|---|
| shared − local | **[15.22, 11.72, 19.52]** | the pre-registered criterion is met: **not falsified** |
| shared − independent | [5.23, 1.36, 9.58] | |
| shared − shared-random | [-5.92, -13.96, 2.41] | **not beaten**: a list of structured shorter rewrites, even unverified, does as well |

**Verdict: partially supported.**
- When new problems keep arriving (C1 satisfied by the stream), knowledge shared across problems beats knowledge kept per problem.
- But the advantage over no learning cannot yet be separated from "try short structured rewrites first".
- In this world only about 7 general laws exist, and random proposals rediscover them cheaply.

**The fair next test** needs a domain whose shareable knowledge is richer than a handful of algebraic laws: multi-step idioms, or problems generated from shared hidden structure. That is the growing-concept world, used as a discovery portfolio.

## Queued (need a new portfolio or a GPU)

- **Lead 2, discovery-portfolio mode.** Exact-evaluator construction problems where the task is the goal. Does a shared certified library raise records per log-compute against independent per-problem runs, and against a shuffled-library control?
  - **Next CPU step:** build the portfolio (shortest-program and extremal-construction problems).
- **Lead 3, verifier-frontier expansion,** measured as verified bits per unit compute.
  - Auto-built tier-A verifiers, admitted only against ground truth fixed beforehand.
  - Plus a tier-B stream from Indian public time series: data.gov.in, IMD, RBI DBIE, NSE/BSE, ECI and CPCB. Licensing and revision policies must be checked first.
- **Lead 5, sparse memory-slot growth with slot turnover** over 20 generations on Qwen3-4B. Measure forgetting and the new-item learning rate at generation 20 against generation 1. Rung 1–2 (GPU).

## Scorecard

12 mechanisms tested against compute-matched controls. **2 survive, both about reach:** the amplification margin and the self-distilled search policy. Both run in the CAC loop as the search channel.

Every mechanism that tried to make Medha generate its own progress lost to grounded external input or to plain search. That is the information limit, measured.
