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


## The control every compounding claim needed (pre-registered, 20 seeds)

**Question:** does verified, mined knowledge beat a size-matched library of random macros at equal search budget? (`research/knowledge_control_experiment.py`)

| Library | Late share of the oracle |
|---|---|
| none | 0.398 |
| random macros (same count and lengths as mined) | 0.425 |
| **mined + verified (CAC)** | **0.858** |
| the world's true concepts (upper bound) | 1.0 |

| Comparison | 95% CI |
|---|---|
| mined − random | **[0.432, 0.35, 0.525]** |
| random − none | [0.028, 0.012, 0.046] |

**Survives.** In a world with real shared structure, verified knowledge does almost all the work, and structure alone adds almost nothing. That is the separation the discovery stream could not show: its world had only about 7 algebraic laws.

## Medha's horizon, measured with the UnboundednessMeter (30 generations, 20 seeds)

**Setup:** `research/unboundedness_run.py`, running the surviving configuration (mined verified library + self-distilled policy + amplification margin).

Cells are the sealed share of the oracle; the last three columns are the meter's C1, C2 and C4.

| Reach budget per generation | g0–9 | g10–19 | g20–24 | g25–29 | C1 exponent of V_t | C2 slope trend | C4 r |
|---|---|---|---|---|---|---|---|
| fixed | 0.844 | 0.856 | 0.797 | 0.714 | -0.554 | 0.022 | -0.029 |
| x1.05 | 0.847 | 0.875 | 0.862 | 0.796 | -0.302 | 0.021 | 0.02 |
| x1.10 | 0.841 | 0.898 | 0.900 | 0.875 | -0.206 | 0.03 | 0.052 |
| x1.15 | 0.851 | 0.908 | 0.916 | 0.914 | -0.119 | 0.034 | 0.062 |
| fixed, 2x absorption | 0.862 | 0.854 | 0.797 | 0.708 | -0.545 | 0.019 | -0.066 |
| fixed, turnover | 0.844 | 0.843 | 0.772 | 0.689 | -0.516 | 0.011 | -0.051 |
| fixed, 2x budget | 0.860 | 0.883 | 0.851 | 0.775 | -0.394 | 0.016 | -0.003 |

**Findings.**
1. **At fixed compute the horizon is about 18 generations.**
   - The frontier holds at 0.84–0.88 until generation 18, then decays to about 0.71.
   - That is far beyond the 1–3 rounds of published loops, but it is not unbounded.
   - Verified information dries up (V_t ~ t^−0.55), and r ≈ 0.
2. **Absorption capacity and library turnover do not move it.** Only reach does (exploratory).
3. **Growing reach compute holds the frontier.** With the search budget ×1.15 per generation, the frontier stays at 0.91 through generation 29, V_t decays far more slowly (t^−0.12), and r turns positive (+0.06).
   - **So in this world Medha is unbounded only at exponentially growing compute.** This is the Bloom et al. pattern ("ideas are getting harder to find") measured inside Medha.
4. **The binding constraint is C2.** Reach cost grows with the depth of the world's structure. The depth-cost slope does not improve over generations (trend +0.02 to +0.03).
   - The mechanism that would make Medha unbounded at *bounded* growth in compute is one that makes reach cheaper as depth grows.
   - Candidates: deeper, hierarchical libraries, so the depth in symbols stays constant while the depth in primitives grows; and learned decomposition.
   - **The research target is now a single number:** the compute growth factor per generation needed to keep the frontier flat. It is about 1.10–1.15 today; the goal is 1.0.

## Attacking the growth factor (step 1, 20 seeds, paired against the fixed-compute baseline)

**Pre-registered criterion:** late share (generations 25–29) beats the baseline's 0.714 with a paired 95% CI above 0.

| Lever | Late share | Δ (95% CI) | Verdict |
|---|---|---|---|
| narrow the vocabulary to the top 8 / top 16 library symbols (DeepCoder-style) | 0.665 / 0.704 | −0.048 [−0.095, −0.010] / −0.010 [−0.029, +0.001] | **falsified** |
| adaptive compute pool (one cheap pass, then the rest on unsolved tasks) | 0.695 | −0.019 [−0.059, +0.017] | **falsified** |
| **recency-windowed policy:** refit on the last N certified programs | 300: 0.737 · 150: 0.754 · 60: 0.813 · **30: 0.848** · 15: 0.811 | 30: **+0.134 [+0.062, +0.215]** | **survives** |

**Frontier by five-generation block:**

| Configuration | Blocks (g0–4 … g25–29) |
|---|---|
| baseline (window 600) | [0.835, 0.854, 0.853, 0.859, 0.797, 0.714] |
| **window 30, fixed compute** | **[0.835, 0.874, 0.889, 0.894, 0.875, 0.848]** |
| window 30, ×1.03 per generation | [0.838, 0.874, 0.894, 0.906, 0.903, 0.864] |

**Findings.**
- **This is CAC-R's tracking condition (C3), appearing as a reach effect.** The world keeps moving to its newest structure, so a policy fitted on stale programs spends budget on old idioms.
- A window of 30 at **fixed** compute matches what the old policy needed **×1.10 compute per generation** to reach.
- The frontier now holds until about generation 25 instead of 18, and r turns positive (+0.04) with no added compute.
- **The required compute growth factor falls from about 1.10–1.15 to about 1.03–1.05.** It is not yet 1.0: the frontier still sags in the last block.

**Integrated into the real loop:** `SearchChannel(window=30)`, set by `Config.search_window`, so `--all-leads` uses it.

**Follow-up round** (20 seeds; paired against the window-30 policy, which is now the bar):

| Variant | Δ vs window 30 (95% CI) | Verdict |
|---|---|---|
| mining over the last 3 generations (not only the current one) | −0.019 [−0.043, +0.004] | falsified |
| mining over the last 6 generations | −0.147 [−0.208, −0.094] | falsified: stale solutions drown new concepts (as in CAC-R's simulator) |
| smooth per-program recency decay 0.97 / 0.95 / 0.90 (instead of a hard window) | −0.047 / −0.055 / −0.099 | falsified |

**Tracking wants both:** a short, hard policy window, and mining from the current generation only.

**Next:** the remaining sag. Untested candidates:
- **A policy conditioned on the task's examples**, not only on the previous symbol.

## Queued (need a new portfolio or a GPU)

- **Lead 2, discovery-portfolio mode.** Exact-evaluator construction problems where the task is the goal. Does a shared certified library raise records per log-compute against independent per-problem runs, and against a shuffled-library control?
  - **Next CPU step:** build the portfolio (shortest-program and extremal-construction problems).
- **Lead 3, verifier-frontier expansion,** measured as verified bits per unit compute.
  - Auto-built tier-A verifiers, admitted only against ground truth fixed beforehand.
  - Plus a tier-B stream from Indian public time series: data.gov.in, IMD, RBI DBIE, NSE/BSE, ECI and CPCB. Licensing and revision policies must be checked first.
- **Lead 5, sparse memory-slot growth with slot turnover** over 20 generations on Qwen3-4B. Measure forgetting and the new-item learning rate at generation 20 against generation 1. Rung 1–2 (GPU).

## Scorecard

23 mechanisms tested against compute-matched controls. **4 survive:** a recency-windowed policy (tracking), verified mined knowledge (+0.43 over random macros), and two about reach: the amplification margin and the self-distilled search policy. Both run in the CAC loop as the search channel.

Every mechanism that tried to make Medha generate its own progress lost to grounded external input or to plain search. That is the information limit, measured.
