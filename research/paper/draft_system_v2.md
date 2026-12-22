# Who Gets the Credit? Matched No-Model Controls for LLM-Guided Mathematical Search

<!-- Author notes, provenance and source inconsistencies: research/paper/draft_system_v2_notes.md (not for submission). -->

*[AUTHOR] (name, affiliation, contact). Draft v2.1, 22 Dec 2026. Target: TMLR.*

*Markers: **[PENDING: ...]** marks an experiment that has not run; its result will replace the marker. **[CHECK: ...]**
marks a fact or reference still to be verified. **[FINAL VALUE: ...]** marks a number that is still moving.
**[COMMIT: ...]** marks a commit hash to be added. Appendix A lists every marker and ends with a changelog.*

---

## Abstract

Two versions are written. The pre-registered test of H1 (Section 6.3) decides which one is used. The other is deleted
before submission.

### Abstract, version A (use if the LLM arm passes H1) [PENDING: 6.4bp L arm, Qwen3-32B-AWQ on Kaggle, seeds 21-23; matched-program comparison vs S/M/R]

LLM-guided program search has produced new mathematical constructions. Published ablations remove parts of these
systems but keep the language model, so it is rarely known how much of a gain comes from the model rather than from the
scaffold and its numerical optimiser. We measure this with open models (Qwen3 8B, 14B and 32B), exact rational
certificates, and no-model controls (seed-only, parametric-mutation, random-structure and random-strategy) that get the
same optimiser budget, counted in evaluations. We study three settings, which differ in problem, model, optimiser and
protocol, so we describe each on its own.

1. **Improving a strong local-search heuristic.** The benchmark could not detect a model contribution. A headroom
   analysis shows that no program, hand-written or random, gains more than about one noise floor, and a single grading
   cannot detect that.
2. **Writing structure for a fixed optimiser.** The model's structures beat random ones before refinement: 6 of 6 LLM
   runs produced seed-beating structures, against 0 of 2 random-structure runs. After strong in-loop refinement, with
   optimiser compute matched by number of refinements, the LLM's best value stays ahead of a random-structure control in
   3 of 3 seed pairs, and still after a common high-resolution push. The margins rest on one control seed and on a
   single control draw. At equal wall-clock the advantage is not detectable.
3. **Writing search strategies for a fixed, evaluation-budgeted optimiser.** An open 32B model's strategies beat matched
   seed-only, mutation and random-strategy controls in [PENDING: k] of 3 seeds at an equal number of graded programs
   [PENDING: effect sizes].

We give a protocol for attribution that others can adopt.

### Abstract, version B (use if the LLM arm fails H1) [PENDING: 6.4bp L arm, Qwen3-32B-AWQ on Kaggle, seeds 21-23; matched-program comparison vs S/M/R]

LLM-guided program search has produced new mathematical constructions. Published ablations remove parts of these
systems but keep the language model, so it is rarely known how much of a gain comes from the model rather than from the
scaffold and its numerical optimiser. We measure this with open models (Qwen3 8B, 14B and 32B), exact rational
certificates, and no-model controls (seed-only, parametric-mutation, random-structure and random-strategy) that get the
same optimiser budget, counted in evaluations. We study three settings, which differ in problem, model, optimiser and
protocol, so we describe each on its own.

1. **Improving a strong local-search heuristic.** The benchmark could not detect a model contribution. A headroom
   analysis shows that no program gains more than about one noise floor.
2. **Writing structure for a fixed optimiser.** The model's structures beat random ones before refinement: 6 of 6 LLM
   runs produced seed-beating structures, against 0 of 2 random-structure runs. After strong in-loop refinement the
   advantage is not detectable at equal wall-clock. At matched refinement it is small and rests on one control seed.
3. **Writing search strategies.** The model's strategies did not beat matched seed-only, mutation and random-strategy
   controls ([PENDING: result] in 3 seeds at an equal number of graded programs). With three seeds and a best-of-run
   rule, this failure is inconclusive, not evidence of no effect.

The measured model contributions were therefore small, or did not survive a strong optimiser together with matched
controls. We argue that attribution should accompany every LLM-discovery claim, and give a protocol for it.

---

## 1. Introduction

Program-search systems pair a language model with an evaluator. The model proposes programs that construct or search
for mathematical objects, the evaluator scores them, and an evolutionary archive keeps the best ones. FunSearch [1],
AlphaEvolve [2, 3] and their successors [4-7] report new constructions this way. These systems combine several sources
of gain:
- a seed program;
- a numerical optimiser, often a strong one, such as L-BFGS, Adam with linear programming, or SLSQP with simulated
  annealing [4, 5];
- a selection scheme;
- the compute budget;
- the model.

The ablations we found remove one component at a time **but keep the model** (Section 8). So a reader cannot tell what
the same scaffold, with the same optimiser and budget but no model, would have found. We call this the *attribution
gap*.

We measure attribution directly. For every LLM arm we run one or more **no-model controls**. A control uses the same
loop, seed, optimiser and optimiser budget, but replaces the model's proposals with one of:
- (a) the seed itself;
- (b) random perturbations of the seed's constants;
- (c) random structures from a fixed grammar;
- (d) random search strategies from a fixed grammar.

**Three settings, described separately.** The settings below came one after another, each designed after the previous
one's result. They differ in problem (6.60 against 6.4(b)), model (8B/14B against 14B/32B), optimiser (an exact tabu
engine, a family fitter, a free-height refiner, a units-budgeted L-BFGS engine), headroom, and protocol. So they are
**not** a controlled comparison of "where in the pipeline the model acts", and we draw no cross-setting causal
conclusion.

1. **Improving a strong local-search heuristic (Section 4).** The benchmark could not detect a contribution from the
   models (Qwen3 8B and 14B). The registered comparison had one run per arm, and its pass rule was for an LLM-credited
   record. A headroom analysis shows that the most any program gains is about one noise floor, which one grading cannot
   detect. A failure decomposition shows the model rarely proposed the one fix that mattered. It also exposed two
   defects in our own system.
2. **Structure, then refinement (Section 5).** The model writes a short parametrised family and a fixed optimiser fits
   it. Before refinement the model's families are better than random ones: 6 of 6 LLM runs (14B and 32B) against 0 of 2
   random-family runs. With a strong in-loop refiner, the comparison at matched optimiser compute (equal numbers of
   refinements) still favours the LLM, in 3 of 3 seed pairs. The margins rest on one control seed and on one control
   draw. At equal wall-clock the advantage is not detectable.
3. **Search strategy (Section 6).** The model writes the strategy that drives a fixed optimiser between basins, under a
   budget counted in optimiser evaluations. The pre-registered comparison with three no-model controls is
   **[PENDING: 6.4bp L arm, Qwen3-32B-AWQ on Kaggle, seeds 21-23; matched-program comparison vs S/M/R]**. Separately, a
   strategy drawn by the random-strategy control was developed by classical basin hunting into a certified value below
   the live Einstein Arena leaderboard (Box 1, Section 6.5). Closed coding agents designed and ran that hunt. No credit
   goes to the open models under study.

**Contributions.**

- **C1. A matched-control protocol for construction search** (Sections 3 and 7). No-model controls get the same
  optimiser compute, counted in evaluations rather than seconds. Pass rules are written before the run. Compute is
  reported both in optimiser units and in LLM tokens and GPU time. We are not aware of a construction-search study that
  matches no-model controls in optimiser compute. This statement is provisional until the original FunSearch and ELM
  papers have been checked (Section 8).
- **C2. A before/after-refinement measurement** (Section 5): structure quality before refinement, the per-refinement
  distribution, and the best value of a run at matched refinements and at equal wall-clock, each against a
  random-structure control. Prior work concedes the qualitative point that optimisers carry late gains [3, 5].
- **C3. A search-program mode with an evaluation-counted budget and a random-strategy control** (Section 6), following
  AlphaEvolve's search mode [3, §1.3], which is credited here.
- **C4. Measured diagnoses of a negative result** (Section 4): saturation in noise-floor units, and an
  ideation / implementation / selection decomposition.

**What we do not claim.**
- We do not claim that small models cannot help in general.
- We claim no credit for any certified value to the open models under study.
- The record path used a closed frontier model (Claude, via Claude Code) as a coding agent. That is a different claim
  from the open-model claim, and we keep the two apart throughout.

**Evidence labels.** Every result carries one of three labels.
- **[P] pre-registered:** the arms, budgets, metric and pass rule were written down before the run
  (`research/DISCOVERY_PLAN.md`, `research/PREREG_64bp.md`), and the result is reported under that rule.
- **[C] confirmatory:** a repeat of an effect seen in an earlier run, under an unchanged protocol, with the comparison
  fixed before the repeat. There was no written pass rule.
- **[E] exploratory:** designed, chosen or analysed after seeing data. This includes every analysis first computed for
  this draft.

**Statistics conventions.**
- The unit of replication is the **run** (one seed of one arm).
- Children, and refinements, within a run share lineages. Child-level Fisher exact p-values, and any pooled
  child-level or refinement-level statistic, are therefore **descriptive** and ignore that clustering.
- Next to each such statistic we give run-level counts and per-seed values.
- Shares have 95% Clopper-Pearson intervals. Mean differences have percentile bootstrap intervals (10,000 resamples
  unless stated).
- We give no bootstrap interval for a best-of-run value, because the maximum of a resample cannot exceed the observed
  maximum.

## 2. Problems, certification and budgets

### 2.1 Problems

We use problems from the catalogue of Georgiev, Gómez-Serrano, Tao and Wagner [3], numbered as there.

- **Problem 6.60:** the largest subset of the 12×12×12 grid with no five points on a common sphere or plane. The value
  is an integer, and the record is 33 [3]. Used in Section 4 (the policy track). The model writes a short tabu-search
  policy. A fixed exact engine, identical in every arm, runs it. A policy that tampers with the engine is rejected
  before evaluation.
- **Problem 6.4(b):** the signed autocorrelation constant, upper bound. For a step function f on (−1/4, 1/4) with n
  equal steps of heights a (any sign), R_b(a) = 2n · max_k (a∗a)_k / (Σ a)², and C′₆.₄ ≤ R_b(a) for every a with
  Σ a ≠ 0. Used in Sections 5 and 6. We chose it because it is the one problem in [B] where our classical optimiser lost
  to the best published value we knew of then (1.459868 from scratch, against AlphaEvolve's 1.4557). Classical
  optimisation of autocorrelation constants has a long history [13, 14].
- Problems 6.2, 6.3 and 6.6 appear only in calibration (Section 4.1) and in an exploratory transfer check
  (Section 6.5).

### 2.2 Certification

Every value we call *certified* is an exact rational upper bound. It is computed from the stored heights in integer
arithmetic and rounded in the safe direction (`scripts/eval/verify_6_4.py`, big-integer Kronecker substitution).

For the values in Section 6.5 we used three exact checkers and one floating-point check:
- `verify_6_4.py`, as above;
- `certify_64b_fast.py`, an NTT over several primes with a CRT bound, cross-checked against big integers;
- a third verifier, `research/verification/p64b_independent.py`, written from the problem definition only and sharing no
  code with the others. It confirms all 33 record files [CHECK: commit its run log];
- a floating-point recomputation with plain numpy and with the leaderboard's own formula,
  |max(convolve(f, f)·dx)| / (Σ f·dx)² with dx = 0.5/n.

All checkers were written by AI coding agents (Section 11). They are independent in method and code, not in authorship.
Each certificate depends only on the stored heights (`data/constructions/6.4b_medha_*.json`).

### 2.3 Standing against the literature, with dates

The standing of 6.4(b) changed **three times** during this work. Each change came from literature we had not yet read.

| date (2026) | best value known to us | source | what changed |
|---|---|---|---|
| to 19 Dec | 1.4557 | AlphaEvolve [2, 3] | starting reference |
| 20 Dec | 1.4523 | Einstein Arena paper [8], table as of May 2026 | first literature check |
| 21 Dec | 1.451299567136525 | best variant-(a) certificate, Tao's optimization-constants repository `constants/1d.md` [11] (snapshot 19 Dec; entry dated 17 Dec 2026, unrefereed) | max f∗f ≤ max \|f∗f\|, so every (a) certificate also bounds (b); pre-registration amendment 1 |
| 21 Dec, late; re-checked 22 Dec 01:02 | 1.44881 (then 1.44885, 1.44911, 1.44912, 1.45081; five decimals shown) | live Einstein Arena leaderboard [8], "Third Autocorrelation Inequality (Upper Bound)", read from screenshots | pre-registration amendment 2 |

The Arena paper's Appendix A.5 confirms that its problem is our variant (b) with our score. We did not read or use any
leaderboard construction, nor the constructions of the (a) certificates. We read only their values, cell counts and
titles. One leaderboard file was downloaded and never opened; Box 1 gives its timeline. [CHECK: screenshot of the live
leaderboard at submission time, with date.]

### 2.4 Budgets and noise floors

- **Graded fitness.** A program is scored as a search method. It runs on a fixed benchmark of cases with fixed seeds,
  and its grade is the sum or mean of its case scores.
  - 6.60: n = 10, 11, 12 × 3 seeds, 800 deterministic policy steps per case.
  - Structured 6.4(b): three fixed seeds at the target resolution, with a fitter budget counted in family calls.
  - 6.4(b) search mode: three converged optima at n = 600 with 120,000 engine units each (Section 6.1).
- **Engine units (search mode).** One objective-and-gradient evaluation of m heights costs m/600 units, and a score or
  autoconvolution costs 0.05·m/600 (`medha/discovery/seeds/signed_search_engine.py`). Equal units means equal optimiser
  compute on any machine. The wall-clock limit (120 s per case, of which 90% is usable) is only a safety cap. A case that
  hits it is flagged.
- **Noise floors.**
  - 1.2 for the deterministic 6.60 benchmark (seed grade sd 1.16 over five calibration seed sets).
  - 0.004 for structured 6.4(b).
  - 2 × 10⁻⁶ for the 6.4(b) search mode. This is about 5 sd of the seed strategy's grade over seed bases, but the sd was
    measured on an earlier case set (Section 6.1).

## 3. The system and the control family

### 3.1 Loop

**Selection and proposals.**
- Parents are selected by PUCT over an archive with islands.
- Prompts carry the parent, its feedback, inspirations and run notes.
- Children are full rewrites or SEARCH/REPLACE edits.

**Evaluation.**
- Static checks run before evaluation.
- Evaluation is sandboxed and time- or step-budgeted, with exact scorers.
- A promotion stage reruns the top child of each generation with a longer budget.

**Models.** They run locally (MLX, 4-bit, on a 16 GB laptop) or on free Kaggle GPUs (vLLM, 2×T4, tensor-parallel 2).

**Small-model mode** (`--small-model`). The prompt carries idea summaries instead of copyable example code. Each child
gets a different search direction and an instruction to rewrite one named function. The prompt also offers safe engine
helpers and prose guidance.

**Proposal-quality options** (`--proposal-quality`). This flag turns on:
- feedback;
- tolerant diff matching;
- lineage notes every 2 generations;
- a 3,800-token prompt budget;
- a "make one substantive change" instruction;
- a text near-duplicate filter at similarity 0.995.

The loop disables that text filter under graded fitness (`medha/discovery/loop.py`, line 317). So in every graded run
in this paper only exact repeats are refused, and other children are graded and compared by behaviour.

**Drivers.** `--driver graph` (the default) and `--driver plain` run the same propose-check-evaluate-select steps,
orchestrated differently. The LLM arms in Sections 5.3 and 6 used `graph`; their controls used `plain` (Section 3.5).

### 3.2 Structured-family mode (Section 5)

**The editable block** is a family: `family(params, n) → heights`, `init_params(rng)`, and an optional `describe()`.

**The fixed part** is everything else:
- the objective and a projection;
- an engine of helpers: grids, piecewise-linear profiles, cosine and sine series, bumps, edge terms, sigmoids;
- a deterministic fitter. It runs multi-start L-BFGS on a log-sum-exp smoothing with continuation, using an analytic
  gradient in the heights times a forward-difference Jacobian of the family. It then runs Nelder-Mead on the exact
  score for at most 12 parameters. The budget is counted in family calls.

Every evaluation fits the family from `init_params`, so a grade belongs to the family, not to an archived construction
polished again.

**Static checks** refuse:
- a changed fixed part;
- blocks over a length limit (which prevents hard-coded constructions);
- calls to the scorer or the optimiser;
- imports other than numpy and math;
- reflection.

The mode is implemented in `medha/discovery/structured.py`.

**In-loop refinement** (`--refine-k 1`, used in Section 5.3). In each generation that produced a valid child, the best
child's fitted construction is refined by a free-height optimiser at n = 1200, and the refined exact value drives
selection. The refinement is deterministic and budgeted in iterations: 400 L-BFGS steps per sharpness stage and 60
kick-and-rerun cycles (`medha/discovery/loop.py`). So **every refinement costs the same optimiser compute in every
arm**, whatever the machine. A generation with no valid child has no refinement. So the number of refinements, not the
number of generations, is the matched compute.

### 3.3 Search-program mode, 6.4bp (Section 6)

**What the model writes.** Only `strategy(eng, rng)`, at most 90 lines and 6,000 characters
(`medha/discovery/problems/signed_search.py`).

**What the fixed engine owns** (`medha/discovery/seeds/signed_search_engine.py`):
- the objective R_b;
- the optimiser: L-BFGS with Armijo backtracking on a log-sum-exp soft maximum, whose sharpness rises geometrically
  from β_min to β_max;
- the units budget.

It exposes `polish`, `score`, `autoconv`, `resample`, `best` and `units_left`. When the units run out, the engine stops
the current call and returns the best heights any call has met.

**Static checks** refuse:
- a changed fixed part;
- use of engine internals;
- reflection;
- imports other than numpy and math;
- undefined calls;
- any handler that could catch the budget stop.

**Credit to prior work.** This is AlphaEvolve's *search mode* as described by Georgiev et al. [3, §1.3]. In their words:
"Instead of evolving programs that directly generate a construction, AlphaEvolve evolves programs that search for a
construction". In their version each heuristic gets "a fixed time budget (say, 100 seconds)". We change two things: our
budget is counted in optimiser evaluations, and we add a random-strategy control.

### 3.4 The control family

| control | flag | what each child is | informative when |
|---|---|---|---|
| **seed-only (S)** | `--control` | the seed program rerun; no model call | grading is stochastic. Under deterministic grading with fixed case seeds an S child's grade equals the seed's **by construction**, so S is then a determinism check (Sections 5 and 6) |
| **mutation (M)** | `--mutation-control` | the seed with its block constants perturbed (log-normal jitter; in 6.4bp: KICK, CBETA, STAGES, ITERS) | always; it tests "is it just tuning?" Run in Section 6 only (no M control in Section 5) |
| **random structure** | `--family-control random` (6.4bs) | a family drawn from a fixed grammar: piecewise-linear knots, Gaussian and rectangular bumps, exponential and power-law ends, products with the parent's family, symmetric variants | the model writes structure |
| **random strategy (R)** | `--family-control random` (6.4bp; `problems/signed_search_control.py`) | a strategy assembled from a fixed grammar (details below) | the model writes strategy |

The R grammar draws:
- 1-2 moves: an isotropic, interval, smooth or multiplicative kick; an interval reset or reverse; or a splice of two
  population members;
- polish settings: β_min ∈ {30, 300, 3×10³, 3×10⁴}, 3-16 stages, 50-400 iterations;
- greedy, threshold or Metropolis acceptance;
- a population of 1, 2 or 4, and a periodic full polish;
- with probability 0.2, exploration at n/2.

No control ever sees the LLM prompt.

**The grammars encode designer priors.** The author wrote the random-structure and random-strategy grammars with AI
coding agents. They contain the same move vocabulary that the LLM prompt suggests. The 6.4bp prompt's
`SEARCH_DIRECTIONS` name interval moves, reflecting a segment, Metropolis acceptance, splicing and coarse-to-fine
schedules. The prompt was frozen at pre-registration (commit `1cf06a1`); since then only its one-line statement of the
best known value has changed. So R is a strong control. It tests whether the model's choices within a shared vocabulary
beat random choices within it. It does not test where the vocabulary came from.

### 3.5 Differences between LLM arms and their controls

The arms of one comparison are matched in seed, optimiser, budget per program and grading. They also differ in ways
other than the proposer:

| comparison | difference | direction of possible bias |
|---|---|---|
| 6.4bp (Section 6): L vs S/M/R | L uses `--driver graph` (default) and `--small-model --proposal-quality`; S/M/R use `--driver plain` | driver differences should not change grades (same steps, same fixed case seeds), but this is unverified. [PENDING: driver-equivalence check, same S seed under both drivers] |
| 6.4bp | L runs on Kaggle, S/M/R on the Mac | optimiser compute is equal in units; uncharged strategy work runs under the same wall-clock cap on slower CPUs (Section 9); against L, if anything |
| 32B structured (Section 5.3): LLM vs random families | LLM: `--seed-program problem:rich_ideas`, whose prompt notes summarise structures that worked for the **14B runs** of Section 5.2; the control cannot use prompt notes | the 32B runs are **not an independent replication** of Section 5.2; the notes favour the LLM |
| 32B structured | LLM `--driver graph` on Kaggle; control `--driver plain` on the Mac | per-refinement compute is equal; wall-clock gives the control about twice the refinements (Section 5.4) |
| 32B structured | no mutation control was run | "is it just tuning?" is untested in this setting |
| 14B structured (Section 5.2) | both arms `--driver plain` on the Mac; one random-family run against three LLM runs | — |

### 3.6 Registration

Before each registered session we wrote down the arms, budgets, seeds and pass rule. Every amendment was recorded, with
its date and reason, before the runs it affected:
- the 6.60 session-4 registration and its amendments 2-3: `research/DISCOVERY_PLAN.md`;
- the 6.4bp registration: `research/PREREG_64bp.md`, commit `1cf06a1`, amended in commits `67c3aac` and `79fe0c8`
  [COMMIT: confirm these hashes, and add the hash of the final version before the first L run].

Git hashes are not an external timestamp. Before the L arm runs we will deposit the final pre-registration with an
external timestamp service such as OSF [PENDING: OSF registration]. The structured 6.4(b) runs (Section 5) were **not**
registered with a written pass rule, so Section 5 labels them [E] and [C].

### 3.7 Compute in two metrics

We report compute for each comparison in both **optimiser units**, which the controls get too, and **LLM inference**,
which the controls do not need. Equal wall-clock gives the no-model arms **more** optimiser compute, because they pay no
generation latency.

**Table 1. Compute per run.** "Programs" means graded children. Token counts are prompt plus completion
(`ledger.tokens` in each `report.json`). "Generation s" is the wall-clock time spent waiting for the model. On Kaggle
the model runs on two T4s with tensor parallelism, so active GPU-seconds are about 2 × generation s.

| comparison | arm | wall-clock | programs | optimiser compute | LLM tokens | generation s (hardware) |
|---|---|---|---|---|---|---|
| 6.60 registered pair (Section 4.5) | Qwen3-14B 4-bit | 2 h | 72 | 72 × 9 cases × 800 steps = 518,400 policy steps | 338,992 | 5,255 (Mac, MLX) |
| | seed-only | 2 h | 152 | 1,094,400 policy steps | 0 | 0 |
| 6.4(b) structured, 14B, seeds 1/2/3 (Section 5.2) | Qwen3-14B 4-bit | 90 min each | 96 / 92 / 108 | equal fitter budget per program | 299,243 / 286,234 / 330,055 | 3,691 / 3,490 / 3,965 (Mac) |
| | random families | 90 min | 260 | 2.4-2.8 × the LLM arm's | 0 | 0 |
| | seed-only, seeds 1/2 | 90 min each | 512 / 508 | 5.3-5.5 × the LLM arm's | 0 | 0 |
| 6.4(b) structured + refinement, 32B, seeds 11/12/13 (Section 5.3) | Qwen3-32B-AWQ | 90 min each | 64 / 72 / 60; **16 / 15 / 15 refinements** (18 generations for seed 12) | identical per refinement (iteration-budgeted) | 225,665 / 250,748 / 214,902 | 887 / 967 / 934 (2×T4) |
| | random families, seed 11 | 90 min | 136; **34 refinements** | 2.1-2.3 × the LLM arms' refinements | 0 | 0 |
| 6.4bp, seed 21 (Section 6.4) | S / M / R | 90 min each | 147 evaluated each (2 island seeds + 145 children) | 147 × 3 × 120,000 = 52.9 M units each | 0 | 0 |
| | L (Qwen3-32B-AWQ) | 90 min | [PENDING: programs] | [PENDING: units] | [PENDING: tokens] | [PENDING: generation s] |
| record path (Box 1, exploratory) | coding-agent basin hunts | hunt 1: 2.4 h (5 workers); hunt 2: about 3 h; pushes: 0.5-1.5 h per level [CHECK: totals] | 103 + 19 + 24 hunt runs | ≈ 169 M + 95 M + 96 M ≈ 360 M units, plus wall-clock-budgeted resolution pushes | Claude Code tokens not recorded [CHECK] | — |

## 4. Setting 1: improving a strong local-search heuristic

### 4.1 Why controls first [E]

**6.2, value mode.** A first session (Qwen3-4B, two T4 GPUs, 54 generations, 11.5 GPU-hours) reached 1.56361 from
scratch. The seed-only control alone (8 CPU workers, 200 minutes, 1,672 programs) certified 1.5147583526, and it was flat
after about 20 generations. 95% of its children tied their start exactly, and PUCT expanded the newest generation 98.7%
of the time.

**6.6.** The seed-only control, warm-started from a strong construction, certified 0.4103039113 in seven generations.
That was above the published value at the time [B]. With a model in the loop, the gain would have been credited to the
model.

### 4.2 The 8B pilot on 6.60 [E]

**Setup.** A strong tabu seed reaches 32 at n = 12 from scratch in about 40 s. Qwen3-8B wrote policies for one hour.

**Result.** The model reached 32 at n = 12. The seed-only control reached 33, which equals the record. No child beat
the seed's grade. Only 29% of the model's programs were valid:
- 21 of 48 repeated an earlier program;
- 5 had no program;
- 1 used an engine attribute that does not exist.

### 4.3 A five-arm proposal ablation (Qwen3-8B) [E]

We held the parent (the seed policy) and the prompt context fixed and changed one factor per arm. Valid candidates were
run at n = 12 from scratch for 30 s on fixed seeds, where the seed policy averages 31.5.

**Table 2. Proposal ablation, Qwen3-8B 4-bit, 56 samples.**

| arm | samples | valid | near-duplicates | mean size of valid (seed 31.5) |
|---|---|---|---|---|
| A full rewrite, T = 0.7 | 12 | 58% | 33% | 31.57 |
| B SEARCH/REPLACE edits | 12 | 50% | 42% | 31.5 |
| C temperature 1.0 | 12 | 58% | 25% | 31.79 |
| D thinking on (4,096 tokens) | 8 | 38% | 38% | 31.33 (2 truncated) |
| E minimal prompt, no examples | 12 | 92% | 0% | 23.5 |

- Every near-duplicate was an exact copy of an example program, with one constant nudged.
- Thinking mode cost 140-220 s per answer and added nothing of substance.
- Without examples (arm E), the model stopped copying but wrote much worse code.
- No proposal beat the seed.

[CHECK: an earlier snapshot of about 50 samples differs slightly; use the final summary and release the samples file.]

### 4.4 Qwen3-14B with small-model fixes [E]

A 25-minute pilot with `--small-model` made 16 proposals. 11 were valid (69%), and none of the 13 with code was a
near-duplicate.

One child graded +1.95 above the seed in the run, against the timed benchmark's noise floor of 1.0. **Fresh-seed
regrading removed it**: +0.04 on the official seeds, and +0.03 and +1.04 on two fresh seed sets, a mean of +0.37. The
in-run margin came from cases timed in seconds on a busy machine. We switched to deterministic step budgets before the
registered run.

### 4.5 The registered 14B comparison [P]

**Setup.** Both arms ran for 2 hours, with deterministic 800-step cases (noise floor 1.2), one run per arm. The pass
rule was for an **LLM-credited record**, and all three parts had to hold:
- the LLM arm certifies a set larger than the record;
- no control run reaches that size;
- the winning policy, rerun 10 times for 8 minutes, reaches the record size at least 3 times, against at most 0 for the
  seed.

**LLM arm.** 18 generations and 72 children, of which 27 (37.5%) were valid. Its best grade was +0.05 above the seed
(260.746 against 260.697). No child beat the seed by more than the floor (`results/pair14/L14/report.json`).

**Control.** The seed-only control ran 38 generations and, through promotion, again reached 33 at n = 12.

**The pass rule was not met.** With one run per arm, a record-based rule, and the headroom in Section 4.6, this result
means **the benchmark could not detect a contribution**. It does not show that the model contributes nothing. The
comparison was at equal wall-clock, which gave the control 2.1 × the policy steps (Table 1).

### 4.6 Why the benchmark could not detect a contribution: saturation [E]

Before blaming the model, we asked whether any program can beat the seed on this benchmark. All comparisons below are
paired against the seed on fresh seed sets.

**Table 3. Headroom above the seed policy (deterministic grading, noise floor 1.2).**

| test | result |
|---|---|
| 120 log-normal retunings of the seed's constants plus an 18-point grid (138 programs) | top 5 re-graded on fresh seeds: mean +0.98 (bootstrap 95% CI +0.38 to +1.60), i.e. **0.8 noise floors**; best single program +1.69, **1.4 noise floors** |
| six structurally different methods (steepest tabu, penalty tabu, ruin-and-recreate, multistart, simulated annealing, iterated local search) | none beats the seed (−0.02 to −48) |
| 4 × the step budget | no method's advantage appears only with more search |
| seven hand-written improvement ideas | none beats the seed beyond the noise floor on two seed sets |

On the official seed set, which was also the selection set, the retunings spread up to +4.0. Fresh seeds remove most of
that spread (`research/paper/figures/fig4_headroom_660.png`).

The most any program achieves is about one noise floor. A single grading of nine cases cannot detect a gain that size
reliably. This is a property of the benchmark, not a claim about models on local search in general.

### 4.7 Ideation, implementation, selection [E]

We split the pipeline into three stages and tested each in isolation with the 14B model and the loop's own prompts.

**Table 4. Failure decomposition (Qwen3-14B, 6.60).**

| stage | test | result |
|---|---|---|
| ideation | asked 10 times for 5 concrete ideas, with the loop's context | 0/10 spotted the seed's one real flaw (a rebuild rule that never fires within 800 steps); 2/10 proposed a related destroy-and-repair idea |
| implementation | given the one-line fix as the child's direction, 5 attempts | 5/5 correct, but **all five were discarded by the text near-duplicate filter** (similarity 0.998) before grading |
| selection | a known-better program inserted into the real archive; PUCT simulated over generations | picked first in 20/20 simulated generations |

The decomposition found two defects in our own system:
- dead code in the seed (`STUCK = 800` under 800-step cases);
- a text filter that was right for full rewrites and wrong for one-line edits.

Both were fixed before any further run. The seed now uses `STUCK = 120`, chosen in a paired check of six values. It is
no better on average (−0.20 ± 1.16 over five calibration seed sets). The text filter is now disabled under graded
fitness (Section 3.1).

## 5. Setting 2: structure, then refinement

### 5.1 Design

The model writes only the structure, and a fixed optimiser tunes it (Section 3.2). Because the fitter is identical in
every arm and fits every family from scratch, a grade difference belongs to the family. We then ask whether the
advantage survives when a strong refiner re-optimises every free height.

### 5.2 Before refinement, 14B (three seeds) [E for seed 1, C for seeds 2-3]

**Table 5. Structured mode on 6.4(b), Qwen3-14B 4-bit (Mac), 90 minutes per run, from a 64-knot seed family (grade
1.4992), graded on 3 fixed seeds, noise floor 0.004.** "Beat the seed" means a grade more than 0.004 above the seed
family's. Denominators are all children, with valid children in brackets.

| run | children beating the seed family | share (95% CI) | best family value | hybrid (classical polish of the arm's best, n = 1200), certified |
|---|---|---|---|---|
| LLM seed 1 | 19 / 96 (75 valid) | 19.8% (12.4-29.2%) | 1.481875 | **1.4579982523** |
| LLM seed 2 | 9 / 92 (59 valid) | 9.8% (4.6-17.8%) | 1.479373 | **1.4569358258** |
| LLM seed 3 | 17 / 108 (72 valid) | 15.7% (9.4-24.0%) | 1.482536 | **1.4576436844** |
| random families (no LLM), one run | 0 / 260 (260 valid) | 0% (0-1.4%) | 1.4957 | not run |
| seed-only, seeds 1-2 (structural: grade = seed's) | 0 / 1,020 (0 / 1,280 with seed 3) | — | 1.495733 | **seed-only hybrid**: 1.460327 (float), both seeds |
| classical optimiser from scratch (n = 800) | — | — | — | 1.459868 (float) |

**Run level (the unit of replication).** 3/3 LLM runs against 0/1 random-family run had any seed-beating child
(one-sided Fisher p = 0.25). Seed-only runs cannot produce a seed-beating child by construction, so they are not
counted.

**Child level (descriptive).** For LLM seeds 1+2 pooled, 28/188 against 0/260 random gives p = 7.9 × 10⁻¹². The
seed-beating children come from 4 of 4 (seed 1) and 3 of 8 (seed 2) first-generation lineages.

**Effect size on all children.** Mean grade change over the parent among valid children:
- LLM: −0.0446 (95% CI −0.0659 to −0.0270);
- random: −0.0856 (−0.1056 to −0.0665);
- difference: +0.013 to +0.068.

Random families beat their own parent more often (21% against 14%), but only from weak random parents. None reaches the
seed's grade (`research/paper/figures/stats.json`, commit 78b0171).

**Hybrids.** A fixed classical polish (`lbfgs_6_4.py`, identical settings and seed) was applied to each arm's best.
- From the LLM structures it ends 0.0023-0.0034 below the **seed-only** hybrid and 0.0019-0.0029 below the scratch
  result.
- No random-family hybrid was run, so the hybrids compare the LLM's structure with the seed's, not with random
  structure.
- One polish seed was run per construction.

[PENDING (optional): random-family hybrid, and the polish spread over several optimiser seeds per arm.]

### 5.3 Before refinement, 32B with in-loop refinement [E]

**Setup.** Kaggle run `struct-6.4bs-next-qwen3-32b-awq-20261220-134339`:
- Qwen3-32B-AWQ on 2×T4, 4.7 h for three seeds; seeds 11-13, 90 minutes each;
- `--seed-program problem:rich_ideas`, `--refine-k 1` (Section 3.2), graded fitness, PUCT, `--driver graph`.

The control is `--family-control random` on the Mac with the same seed program, refinement, grading and 90 minutes,
using `--driver plain` (`results/push64b-32b/`). The prompt notes in `rich_ideas` come from the 14B runs, so this is
**not an independent replication** of Section 5.2. There is no mutation control (Section 3.5).

**Table 6. Family quality before refinement (32B).**

| arm | generations / refinements | families beating the seed by > 0.004 (all children / valid) | median family grade | best family gain over seed |
|---|---|---|---|---|
| Qwen3-32B, seed 11 | 16 / 16 | 18 / 64 (18 / 36 valid) | 1.4955 | +0.0128 |
| Qwen3-32B, seed 12 | 18 / 15 | 19 / 72 (19 / 42 valid) | 1.4963 | +0.0174 |
| Qwen3-32B, seed 13 | 15 / 15 | 1 / 60 (1 / 42 valid) | 1.5533 | +0.0149 |
| random families, seed 11 | 34 / 34 | 0 / 136 (136 valid) | 1.5563 | −0.0255 |

**Replication.** Seeds 11 and 12 show the 14B effect again; seed 13 is weak (1 child).

**Run level [E].** Across both model sizes, 6 of 6 LLM runs produced a seed-beating family, against 0 of 2 random-family
runs (one-sided Fisher p = 0.036). This pools two protocols (14B without refinement or notes, and 32B with both). If
seed 13 is counted as a failure, the count is 5/6 against 0/2 (p = 0.11).

**Child level (descriptive).** For 32B pooled, 38/196 against 0/136 gives p ≈ 4 × 10⁻¹⁰. Over valid children only
(38/120) it is p ≈ 8 × 10⁻¹⁵.

### 5.4 After refinement [E]

**Table 7. After in-loop refinement and after the same high-resolution push.** All values are certified exactly
(`verify_6_4.py`). Files: `data/constructions/6.4b_medha_llm32b_s{11,12,13}_n2400.json`, `…_s11_n1200.json` and
`results/push64b-32b/control/s11_n2400.json`. The push is `lbfgs_6_4.py --mult 2 --cycles 1000 --bmin 300`, about
37 minutes on the Mac.

| arm | refinements k | LLM best (n = 1200) | control best after k refinements | margin (control − LLM) | P(LLM refinement < control refinement) | pushed to n = 2400 (control: 1.4544561086) |
|---|---|---|---|---|---|---|
| Qwen3-32B, seed 11 | 16 | 1.4544814498 | 1.4548561150 | 3.7 × 10⁻⁴ | 0.84 | **1.4539483452** (control − LLM 5.1 × 10⁻⁴) |
| Qwen3-32B, seed 12 | 15 | 1.4548339595 | 1.4572266300 | 2.39 × 10⁻³ | 0.74 | 1.4543688295 (0.9 × 10⁻⁴) |
| Qwen3-32B, seed 13 | 15 | 1.4547688294 | 1.4572266300 | 2.46 × 10⁻³ | 0.59 | 1.4542614559 (1.9 × 10⁻⁴) |
| random families, seed 11 | 34 | — | 1.4548561150 (at k = 16 and after) | — | — | 1.4544561086 |

**Primary reading: matched optimiser compute.** Each refinement costs the same, so equal refinement counts give equal
optimiser compute.

1. **Best value at equal refinements.** The LLM is ahead in 3 of 3 seed pairs. **All three margins hinge on one control
   draw, its 16th refinement**, which took the control from 1.4572266 to 1.4548561:
   - if that draw had come one refinement earlier, the margins would be 3.7 × 10⁻⁴, 2.2 × 10⁻⁵ and 8.7 × 10⁻⁵;
   - if it had come later, they would all be about 2.4-2.7 × 10⁻³.
2. **Per-refinement distribution.** Each refinement is a comparable draw.
   - Medians: LLM 1.45761, 1.45855 and 1.46497 per seed (1.45829 pooled over 46); control 1.46344 (34).
   - The probability that an LLM refinement beats a control refinement is 0.84, 0.74 and 0.59 per seed. Pooled it is
     0.72, with a 95% interval of 0.61-0.83 from resampling refinements. That interval ignores clustering within runs and
     treats one control run as a sample, so it is too narrow.
   - Refinements below 1.458: 20/46 for the LLM against 4/34 for the control.
   - In the tail that sets the reported value, below 1.455: 5/46 against 1/34 (descriptive one-sided Fisher p = 0.19).
3. **After the same n = 2400 push.** All three LLM seeds end below the control, by 0.9 × 10⁻⁴ to 5.1 × 10⁻⁴.

**Secondary reading: equal wall-clock.** The control's best, 1.4548561, lies inside the LLM seeds' range (1.45448 to
1.45483). At equal wall-clock the advantage is not detectable. The control got 34 refinements against the LLM's 15-16,
for two reasons:
- it has no model latency;
- the Mac's CPU is about 2.6-2.9 × faster than Kaggle's on the same refinement (73 s against 192-211 s).

**Reading.** With matched optimiser compute, the LLM's structural advantage is still visible after refinement in every
measure we have:
- the best value at equal refinements;
- the per-refinement distribution;
- the pushed value.

It is small, and it rests on **one control seed** and, for the best value, on one control draw. Refinement compresses
the advantage: it is large before refinement (Table 6), and after refinement it sits mostly in the bulk of the
distribution, while the reported value depends on tail draws. Under equal wall-clock, the matching many papers use, the
advantage cannot be seen in the reported value.

**More control seeds are needed:** [PENDING: 2 more random-family control seeds for Regime 2b] (Mac, about 3 h each, same
protocol). The decision rule is written here, before those runs:
- (i) Equal refinements: report the control-minus-LLM margin in the best value for each of the 3 × 3 seed pairs. The
  primary measure is the share of pairs where the LLM is ahead.
- (ii) The same at equal wall-clock.
- (iii) The same for the n = 2400 pushed values.

If the LLM is ahead in at least 7 of 9 pairs under (i) and (iii), we will state that the structural advantage survives
refinement at matched compute. Otherwise we will state that it does not survive at the level of reported values.
[PENDING: per-refinement matched curves figure.]

**Why random structures reach nearby basins.** Each converged construction is a local optimum: about 48% of the lags t
lie within 10⁻⁵ of max f∗f. The 48-block coarse profiles of the 32B constructions, the 14B hybrids and the scratch
result have pairwise correlations from about 0.3 to 0.96. Yet all reach 1.4545-1.458 at n = 1200. There are many basins
of about the same depth.

**A second problem (exploratory, partial).** On Korenblum's constant (68a, upper bound) we ran one seed each, 90 minutes.
- A 14B sketch-and-fit run's best family reached 0.678324, against 0.679236 for a random-family control.
- Its classical hybrid certifies κ < 0.6778996618.
- That is 1.7 × 10⁻⁷ above our classical best (0.6778994879), which comes from a 10-fold polynomial family.
- No random-family hybrid was run.

[PENDING (optional): C2 on 6.5 structured mode or 6.2s/6.3s with a random-family control.]

## 6. Setting 3: search strategy (6.4bp)

### 6.1 Design and calibration

**Cases** (`data/benchmarks/6.4bp_cases.json`, made by `scripts/eval/make_cases_64bp.py`) are converged local optima of
R_b at n = 600, all of different shapes (48-block profile correlation 0.02-0.47).
- Graded: hyb14b_s1 (1.4581320), llm32b_s12 (1.4554198), ctrl_s11 (1.4552197).
- Held out, never shown to a run: scratch800 (1.4630365), llm32b_s11 (1.4548070).
- Each case gets 120,000 units, with fixed case seeds 6400-6402.

**Grade** = minus the mean final R_b over the three graded cases.

**The seed strategy** is the incumbent kick-and-repolish of `lbfgs_6_4.py`. It adds a Gaussian kick of 1% of the RMS
height, re-polishes from sharpness CBETA = 3,000 over 9 stages of 400 iterations, and keeps only improvements. On the
frozen cases its grade is −1.4562390, with per-case gains of 3.6 × 10⁻⁵, 6.1 × 10⁻⁶ and 1.2 × 10⁻⁵
(`results/search64bp/S-s21/state.json`).

**Noise floor: a disclosed defect.** The pre-registered floor, 2 × 10⁻⁶, is 5 × an sd of 4.3 × 10⁻⁷. That sd was
measured in calibration on an **earlier case set**: the calibration seed grade is −1.4588470 at 150,000 units, while the
frozen cases' mean start is 1.4562572. So the floor has not been measured on the frozen cases. [PENDING: frozen-set noise
floor, being measured.] If it differs materially, we will report H1 under both floors and say which one was registered.

**Calibration probes and headroom.** Two calibration probes were written by the coding agent; neither takes part in any
arm.
- Naive interval hopping never had a kick accepted.
- Restarts from random 64-knot profiles gained only on the weak scratch800 optimum, which is why that case is held out.

A better basin at n = 600 is known (the held-out 1.4548070), so there is headroom.

### 6.2 Pre-registered questions and rules [P]

From `research/PREREG_64bp.md` (written 21 Dec 2026 before any LLM run of 6.4bp; commits in Section 3.6):

**H1 (credit).** Under a fixed, deterministic compute budget, do strategies evolved by an open LLM escape converged
optima better than (a) the seed strategy (S), (b) the seed with perturbed constants (M), and (c) random strategies (R)?
- **Primary metric:** the best grade within the number of programs the L run of the same seed graded in its 90 minutes.
  Equal programs means equal optimiser compute.
- **Pass:** L's best grade beats each of S, M and R by more than 2 × 10⁻⁶ in all 3 seed pairs (seeds 21, 22, 23).
- **Secondary:** the share of children beating their parent (L against R; child-level Fisher, descriptive); the same at
  equal wall-clock; the time-capped shares.
- **Transfer:** each arm's best strategy on the two held-out cases. L "transfers" only if it also beats S, M and R there
  in 3 of 3 seeds.

**H2 (record).** Each arm's best strategy per seed is pushed from the n = 2400 base `6.4b_medha_llm32b_s11_n2400.json`
(1.4539483452) for 12,000,000 units and certified.
- **Pass:** any certified value below 1.44881, clearing it by more than its display rounding (5 × 10⁻⁶).
- The threshold was amended twice on 21 Dec, before any L run (Section 2.3).
- A record found by a no-model arm is reported as such, with no credit to the model.

**Arms.**
- L: Kaggle 2×T4, Qwen3-32B-AWQ (vLLM), `--small-model --proposal-quality --max-tokens 2000`, default
  `--driver graph`.
- S, M and R: the Mac, `--driver plain --workers 2`.
- All arms: `--fitness graded --selection puct --islands 2 --children 2 --budget-s 120 --minutes 90`.

**Power and interpretation (added in this draft, not part of the registration).**
- The primary rule compares best-of-run values on 3 seeds and requires a pass in all 3.
- Suppose L and R were exchangeable, so that each seed is a coin flip between them. Then a 3/3 pass has probability 1/8
  even with no effect. So **a pass is modest evidence, and a fail is inconclusive**: it cannot distinguish "no effect"
  from "an effect smaller than seed-to-seed variation of a best-of-run statistic".
- Seed 21 also sets a high bar. R's best gain is 665 noise floors and came from one draw (Section 6.4).

[PENDING: pre-declared secondary metric (per-program escape share) and possibly more seeds, to be registered before L
runs]. Here the per-program escape share means the share of programs whose grade beats the seed by more than the floor,
compared at matched programs as a run-level proportion. This metric uses every program, not only the best, so it has
more power.

### 6.3 Result of H1 [P] — [PENDING: 6.4bp L arm, Qwen3-32B-AWQ on Kaggle, seeds 21-23; matched-program comparison vs S/M/R]

**Table 8 (to be filled). H1 at matched programs.** Grades are shown as mean final R_b (lower is better). The seed's is
1.4562390.

| seed | L programs graded | L best | S best (truncated) | M best (truncated) | R best (truncated) | L − min(S, M, R) | pass (> floor below each) |
|---|---|---|---|---|---|---|---|
| 21 | [PENDING] | [PENDING] | 1.4562390 | [PENDING: truncated at L's count] | [PENDING: truncated at L's count] | [PENDING] | [PENDING] |
| 22 | [PENDING] | [PENDING] | [PENDING: S/M/R seeds 22-23] | [PENDING: S/M/R seeds 22-23] | [PENDING: S/M/R seeds 22-23] | [PENDING] | [PENDING] |
| 23 | [PENDING] | [PENDING] | [PENDING: S/M/R seeds 22-23] | [PENDING: S/M/R seeds 22-23] | [PENDING: S/M/R seeds 22-23] | [PENDING] | [PENDING] |

Secondary metrics, transfer and the H2 pushes are pending on the same two runs: [PENDING: 6.4bp L arm, Qwen3-32B-AWQ on
Kaggle, seeds 21-23; matched-program comparison vs S/M/R] and [PENDING: S/M/R seeds 22-23]. We will also report:
- the L arm's valid share;
- the share of time-capped cases on Kaggle and on the Mac;
- L's tokens and GPU time (Table 1);
- the driver-equivalence check (Section 3.5).

### 6.4 The no-model arms, seed 21 [P arms as registered; the reading is E]

**Table 9. 6.4bp controls, seed 21.**
- Each arm ran on the Mac for 90 minutes: 36 generations, 147 programs evaluated (2 island seeds and 145 children; 441
  cases).
- No case hit the time cap (0 of 441).
- Mean time per case was 25.3 / 25.3 / 24.7 s for S / M / R, of which 23.3 / 23.3 / 22.7 s was inside the engine.

Values are mean final R_b over the three graded cases. Source: `results/search64bp/{S,M,R}-s21/state.json`.
`report.json`'s summary counts 144 children; generation 20 has 5 children, not 4, and the count below uses all 145
[CHECK: the report's off-by-one].

| arm | best after 8 / 16 / 24 / 48 / 145 children | best gain over the seed | children beating the seed (95% CI) |
|---|---|---|---|
| S (seed rerun) | 1.4562390 at every count | 0 | 0 / 145 (0-2.5%); every child identical to the seed |
| M (constants perturbed) | 1.4562288 / 1.4562288 / 1.4562288 / 1.4561896 / 1.4561896 | 4.9 × 10⁻⁵ | 18 / 145 (7.5-18.9%), from 6 first-generation lineages |
| R (random strategy) | 1.4562378 / 1.4562037 / **1.4549094** / 1.4549094 / 1.4549094 | **1.33 × 10⁻³** | 15 / 145 (5.9-16.5%), from 3 first-generation lineages |

- S is degenerate under deterministic grading (Section 3.4): beating S means beating the seed by more than the floor.
- R's best program (program 25, generation 5) was drawn within the first 24 children. Unless L grades fewer than about
  24 programs, the bar L must clear on seed 21 is 1.4549094 minus the floor.
- R's best gain is 27 times M's. The two arms beat the seed about equally often (15 against 18 of 145; one-sided Fisher
  p = 0.77, descriptive). R's gains are rare and large; M's are frequent and small.
- On single cases, the best constructions are 1.45521 (S), 1.45507 (M) and **1.45296** (R, case llm32b_s12).

### 6.5 Box 1: a certified value below the live leaderboard, and its credit chain [E, outside the protocol]

> **Box 1.** At the time of writing, the best certified value in the repository is **C′₆.₄(b) ≤ [FINAL VALUE:
> 1.4483414347]** (basin deep600_1000005 at n = 4800; `data/constructions/6.4b_medha_basin_deep600_1000005_n4800.json`;
> confirmed by all three exact checkers, Section 2.2). That is **4.7 × 10⁻⁴ below the live Einstein Arena leaderboard's
> best** (1.44881, read 22 Dec 2026), or at least 4.6 × 10⁻⁴ allowing for display rounding.
> - It is classical search, designed and run by Claude Code agents (a closed frontier model) under the author's
>   instructions. The agents' hunts and pushes used at least 87% of the path's optimiser compute.
> - It started from a strategy drawn by the no-model random-strategy control.
> - **No credit goes to the open models under study.** It is not the pre-registered H2, and it bears on H1 only as the
>   seed-21 bar of Section 6.4.
> - We report it as evidence that the system and protocol work at the research frontier, not as a contribution.

**Table 10. The credit chain, step by step.** "Agent" means a Claude Code sub-agent working under the author's
instructions.

| step | who or what acted | what happened | value (certified unless stated) | optimiser compute |
|---|---|---|---|---|
| 0. design | author with coding agents | the 6.4bp engine, units budget, cases, and the R grammar (Section 3.4; a designer prior) | — | — |
| 1. random draw [P arm] | R control, seed 21, no model | program 25 drew: splice with a population member, then reverse a random 21% interval; explore at n/2 until 27.4% of the units are left; re-polish from β_min = 30 over 4 stages × 400 iterations; Metropolis at T = 9.28 × 10⁻⁵; population 2; full polish every 5 rounds | case llm32b_s12 (a 32B-derived optimum): 1.4554198 → **1.4529597** at n = 600 | 120,000 units for this case; 360,000 for the program; 52.9 M for the R run |
| 1b. push | `lbfgs_6_4.py`, 1,000 restart cycles per doubling | resolution doubling | 1.4521900 (n = 1200), 1.4518720 (n = 2400) | wall-clock budgeted |
| 2. first hunt | agent: `scripts/eval/basin_hunt_64b.py` | generalised the R-s21 strategy into a parameter space (DIV, FRAC and its jitter, ITERS, TEMP, population, 1-3 M units, added moves including a mirror move) and ran it adaptively from converged and random 48-knot starts; 103 runs | best r0071 **1.4509104** at n = 600, from a **random** start | 169 M units, 11.6 CPU-h |
| 3. push | `lbfgs_6_4.py` / `hires_64b.py` | r0071 to n = 2400 | 1.4501433047 (1.3 × 10⁻³ above 1.44881) | wall-clock budgeted |
| 4. second hunt | agent: `scripts/eval/basin_hunt2_64b.py` | r0071's configuration from 24 fresh random starts at 4 M units (b2_900004: 1.4495641); then iterated deepening, re-hunting from inside the best basin at n = 600 (deep600_1000005: 1.4492713) and at n = 1200 (1.4487374; 1.4486794) | below 1.44881 from here on | ≈ 96 M + 95 M units |
| 5. push | `hires_64b.py --mult 2 --cycles 1000 --bmin 300` | resolution doubling | 1.4487828639 (n = 1200), 1.4484046488 (n = 2400), **1.4483414347** (n = 4800) | wall-clock budgeted, 0.5-1.5 h per level |
| 6. certification | three exact checkers + float recomputation | Section 2.2 | identical bounds | — |

**Compute shares.** The escaping program used 360,000 units, and the whole R run 52.9 M. The hunts used about 360 M
units, plus the pushes. So at least 87% of the path's optimiser compute came after the draw, and more than 99% if only
the escaping program is counted.

**What the R draw did and did not show.** The hunt's own ablation suggests the drawn strategy family matters. Among 89
fresh first-hunt runs, the share ending below 1.452 was:
- 0.31 for β_min = 30, against 0.00 for 10, 100 and 300;
- 0.32 for 800 iterations a stage, against 0.00 for 200;
- 0.33-0.39 for segment shares of 0.3-0.4, against 0.12 or less for 0.21 or less;
- 0.62 at 3 M units, against 0.12 at 1 M.

But these are comparisons inside the hunted family, not counterfactuals. In particular, the seed strategy differs from
the R draw mainly in re-polish sharpness (CBETA = 3,000 against β_min = 30), and nobody has swept that one constant. So
we do **not** claim that a no-model control "produced the key strategic idea". The claim is narrower: a no-model control
produced the starting point that the agents then developed. [PENDING: counterfactual: the seed strategy with its
re-polish sharpness swept (CBETA 30/300/3000), and hunts from S/M strategies at matched compute.]

**Replay.** Rerun with its case seed, the R-s21 escape replays **bit for bit**: case llm32b_s12 is case index 1, seed
6401. It replays in-process, in the sandbox, and from the run state's program 25
(`scripts/eval/replay_64b.py`; `results/repro64b/replay_seed6401*.json`, `replay_state_p25.json`). An earlier replay
reached the same basin but a different value (1.4524971 against 1.4529597). It had used the run seed, 21, instead of the
case seed (`replay_seed21.json`). The recorded construction is not fully converged: a full polish takes it to
1.4527311.

**Independence from the leaderboard.** We did not read or use any leaderboard construction.
- A file containing the leader's construction appeared in the author's Downloads folder at about 23:51 local time on
  21 Dec 2026 (file modification time) [CHECK: time zone and access time]. It was never opened.
- The lineage that later went below 1.44881 starts with run b2_900004. That run began at about 23:33 from a random
  48-knot start (seed 900004). Its record was written at 23:52:09 after 1,160.9 s
  (`results/basins64b/runs/b2_900004.json`).
- Every later step descends from b2_900004 by the hunts and pushes in Table 10. The first certificate below 1.44881 came
  at 00:28 on 22 Dec.
- Every intermediate construction and run record is in the repository.

**Transfer to other problems (exploratory, negative).** Agents ran the same strategy family on 6.2 and 6.3
(`results/hunt62/NOTES.md`, `results/hunt63/NOTES.md`).
- On 6.2, two deepening runs from our record basin ended worse than they started (1.5039959 → 1.5041385 at n = 600;
  1.5032259 → 1.5034623 at n = 1200).
- On 6.3, hopping raised Q at the hunted resolution but lost refinement headroom. Nothing built from coarse starts came
  near our record basin resampled to the same n (−6.1 × 10⁻³ at n = 19,200).

The strategy that worked on 6.4(b) is problem-specific.

## 7. A protocol for attribution

1. **Run matched no-model controls at matched optimiser compute.** Count optimiser evaluations, or refinements, not
   seconds. Include a random-structure or random-strategy control drawn from a grammar with the same vocabulary as the
   prompt. (Section 4.1: a seed-only control certified a new bound on 6.6 and equalled the record on 6.60.
   Section 6.4: a random strategy found the escape.)
2. **Match everything except the proposer**, or list what differs: driver, machine, prompt notes, filters (Section 3.5).
3. **Check that each control can produce a gain.** Under deterministic grading a seed-only child equals its seed
   (Sections 3.4 and 5.2).
4. **Report before and after refinement, as distributions, and lead with matched compute** (Section 5.4: equal
   wall-clock and equal refinements give different readings).
5. **Report compute in both metrics**: optimiser units for every arm, and LLM tokens and GPU time for the model arm
   (Table 1).
6. **Pre-register with an external timestamp**: arms, budgets, primary metric, pass rule, noise floor measured on the
   frozen benchmark, and a power statement. Date every amendment. Label results as pre-registered, confirmatory or
   exploratory.
7. **Treat the run as the unit**, and give per-seed values next to any pooled statistic (Sections 5.3-5.4).
8. **Measure headroom before interpreting a null** (Section 4.6).
9. **Check the live leaderboard and every variant that bounds your quantity, with dates** (Section 2.3).
10. **Certify exactly**, with independent checkers, rounding in the safe direction (Section 2.2).
11. **State the credit chain for every headline value**, with compute per step, and run the counterfactual that the
    credit claim needs (Box 1). Keep coding agents, which are tools, apart from the models under study.
12. **Engineering hygiene** (Appendix B).

## 8. Related work

**Baselines in LLM-guided search (checked 22 Dec 2026).** Zhang et al. [2024] showed that LLM-based evolutionary program
search had been compared mainly against random sampling or hand-designed heuristics; on four heuristic-design tasks at
10,000 evaluations they found a greedy (1+1)-EPS baseline competitive with FunSearch, EoH and ReEvo, and that sampling
an LLM without search is insufficient. Their controls remove the search but keep the LLM; ours keep the search and the
optimiser and remove the LLM, so the two studies ask complementary questions. FunSearch frames the LLM as a GP mutation
operator that avoids hand-designed primitives [1]; its Supplementary Information Appendix A, which the main text cites for this point, contains no
genetic-programming or other no-LLM search baseline: its ablations (A.1: without skeleton, without evolution, less
diversity, without merging; A.2: choice of LLM) all keep the LLM, and its only non-LLM comparison is the CP-SAT solver
on admissible sets (A.4), not matched in compute (210 instances for at least 50 h each). ELM shows a diff model repairing multi-bug programs where tree-GP node mutation fails in
100,000 trials [Lehman et al.]; both compare per mutation step, not search outcomes at matched compute. Classical
optimisers alone have beaten LLM-search constructions: Boyer and Li [2025] used simulated annealing and gradient ascent
to improve AlphaEvolve's 0.8962 to 0.901564 on the second autocorrelation inequality. Zhang et al. also note that
functional duplicate detection is unsolved, which bears on our novelty-filter finding (Section 4).

**LLM-guided program search.**
- FunSearch [1] evolved short programs with an LLM over millions of samples.
- AlphaEvolve [2] evolves whole programs with frontier models. Its mathematical follow-up [3] covers 67 problems and
  introduces the search mode we follow.
- ShinkaEvolve [4] focuses on sample efficiency.
- TTT-Discover [5] trains the model at test time.
- ThetaEvolve [6] reaches new bounds with an open 8B model.
- Ellenberg et al. [7] re-implement FunSearch with cheap API models.
- The Einstein Arena [8] collects agent results on these problems.
- PatternBoost [9] alternates local search and a transformer.

**Ablations that keep the model.**
- AlphaEvolve's "No evolution" ablation [2, §4] "repeatedly feeds the same initial program to the language model".
- ShinkaEvolve's Best-of-N baseline [4, §5] "ignores the evolutionary history, always using the initial program as
  parent", and still samples from the LLM.
- TTT-Discover [5, §4] matches Best-of-N baselines in LLM samples.

**No-LLM baselines we found.**
- Ellenberg et al. [7] plot a "random priority" line as "a proxy for how well the greedy algorithm does without any
  training at all".
- Georgiev et al. [3, §44.1] contain a no-LLM comparison point inside an oracle puzzle [CHECK: what exactly that
  baseline is].

**Work still to be checked.** In automated heuristic design, Zhang et al. [15] benchmark LLM-based evolutionary program
search, including EoH and FunSearch, against non-LLM baselines [CHECK: read; which baselines, and whether compute is
matched]. Comparisons of genetic programming with LLM-driven code evolution [16] [CHECK: references] are close prior art
to our random grammars. [CHECK: original FunSearch (Nature 2024) and ELM (Lehman et al.) not yet checked for no-LLM
baselines.] (The local FunSearch PDF is Ellenberg et al.'s reimplementation.) Until these are read, C1 says only that we
are not aware of a construction-search study with matched no-model controls.

**Prior signals that optimisers carry late gains (C2).**
- Georgiev et al. concede that "some of the individual improvements it was able to achieve could likely also have been
  matched by more traditional computational or theoretical methods performed by human experts" [3, abstract]. They also
  write: "for problems where the scoring function is cheap to compute, the sheer brute-force advantage of traditional
  methods can be hard to overcome" [3, §1.3].
- In TTT-Discover's Erdős-minimum-overlap result, the discovered algorithm uses "FFT-accelerated gradient descent
  combined with random hill climbing and simulated annealing". They also note: "Surprisingly, the Best-of-25600 baseline
  also improved upon the AlphaEvolve construction" [5, p. 8].
- ShinkaEvolve's best circle-packing program integrates "SLSQP gradient-based refinement with simulated annealing" [4].
- Classical optimisation of autocorrelation constants long predates LLM search: Matolcsi and Vinuesa [13] for the
  supremum of autoconvolutions, and gradient methods by Boyer and Li [14] [CHECK: references], discussed in [3].

We found no measurement of structure quality before against after refinement, compared with random structures.

**Saturation and failure analysis (C4).** Saturation is noted qualitatively in [3], [6] and [7]. ShinkaEvolve reports
that embedding-based novelty rejection with an LLM judge helps [4]. Our text-similarity filter hurt, because it discarded
correct one-line edits (Section 4.7). The two results are consistent if novelty is judged by meaning or by behaviour.

**Small models, cheap hardware.** This is established: ThetaEvolve runs an 8B model "on 4 A6000" [6], and Ellenberg et
al. report inexpensive runs [7] [CHECK: cost figure]. Our laptop and free-Kaggle setting is engineering, not a scientific
claim.

## 9. Threats to validity

**Compute matching and arm differences.**
- **Cross-machine compute matching.** In 6.4bp, units make the optimiser compute per program identical. Wall-clock is
  only a cap (108 s usable per case). On the Mac the controls used about 25 s per case and never hit the cap. Kaggle's
  CPU is about 2.6-2.9 × slower on the same iteration-budgeted refinement (Section 5.4). So an L strategy that does
  heavy uncharged work could hit the cap on Kaggle, which handicaps L, if anything. We will report the time-capped
  shares. In Section 5, the wall-clock reading gave the control about twice the refinements. The matched reading is
  primary.
- **Uncharged work inside strategies.** A strategy's own numpy work outside engine calls is not charged in units. It is
  bounded only by the wall-clock cap. The static checks forbid engine internals, but they cannot forbid a hand-written
  optimiser. [CHECK: audit the L arm's best strategies for uncharged optimisation; report seconds per case alongside
  units.]
- **Arm differences** (Section 3.5).
  - Driver (graph against plain) in 6.4bp and in the 32B comparison. [PENDING: driver-equivalence check, same S seed
    under both drivers]
  - `--small-model --proposal-quality` prompts in L only. The text filter is off under graded fitness, so these options
    change only the LLM's prompt and parsing.
  - The 32B `rich_ideas` notes, which derive from the 14B runs.
  - No mutation control in Section 5.
  - Different machines.
  - Seed grades differ slightly across machines in the 32B comparison (−1.4992231 on Kaggle, −1.4991748 on the Mac), far
    below the 0.004 floor.

**Credit and independence.**
- **The record path used a closed frontier model.** Claude Code sub-agents designed and ran the hunts, the deepening and
  the pushes. This is not the open-model claim.
- **Designer priors in the controls.** The R grammar and the L prompt share a vocabulary written by the author with
  coding agents. "Random" is random within a designed space.
- **Independence from the leaderboard.** The timeline is in Box 1. We cannot prove a negative, but the lineage that went
  below 1.44881 started before the file appeared, from a random start.

**Pre-registration.**
- **Noise floor.** The pre-registered 6.4bp floor came from an sd measured on an earlier case set (Section 6.1).
  [PENDING: frozen-set noise floor, being measured.]
- **Power.** H1 has 3 seeds and a best-of-run, all-3-seeds rule. A fail is inconclusive, and a pass is modest evidence
  (Section 6.2).
- **Literature standing changed three times** (Section 2.3). Two of the changes amended H2's threshold, before any L
  run. The leaderboard shows five decimals and may move again.

**Scope.**
- **One model family (Qwen3)**: 4-bit for 8B and 14B, AWQ for 32B. A registered gpt-oss-120b arm has not run.
- **Few seeds.**
  - Section 5's after-refinement reading rests on one control seed. [PENDING: 2 more random-family control seeds for
    Regime 2b]
  - The before-refinement result has 6 LLM runs against 2 random-family runs, pooled over two protocols.
  - Section 6 has seed 21 only for the controls [PENDING: S/M/R seeds 22-23], and no LLM run yet [PENDING: 6.4bp L arm,
    Qwen3-32B-AWQ on Kaggle, seeds 21-23; matched-program comparison vs S/M/R].
- **One main problem.** Sections 5 and 6 are on 6.4(b). The 68a case and the transfer checks are exploratory.
- **No cross-setting conclusion.** The settings differ in problem, model, optimiser, headroom and protocol (Section 1).
- **Benchmark dependence.** Saturation is a property of our 6.60 benchmark.
- **Verifiers.** All checkers were written by AI agents. They are independent in method and code. [CHECK: a human or
  third-party re-check of the headline certificate.]

## 10. Reproducibility

- **Code:**
  - `medha/discovery/`: loop, grading, `structured.py`;
  - `medha/discovery/problems/`: problem definitions (6.4bp: `signed_search.py`, `signed_search_control.py`);
  - `medha/discovery/seeds/`: engine and seeds (`signed_search_engine.py`).
- **Runs:** `scripts/run/run_discovery.py`; commands are in `PREREG_64bp.md`.
- **Studies and tools:**
  - studies: `scripts/eval/proposal_study.py`, `headroom_660.py`, `failure_decomp_660.py`, `basin_hunt_64b.py`,
    `basin_hunt2_64b.py`;
  - optimisers: `lbfgs_6_4.py`, `hires_64b.py`;
  - replay: `replay_64b.py`;
  - certificates: `verify_6_4.py`, `certify_64b_fast.py`, `research/verification/p64b_independent.py`.
- **Figures and tables:** `scripts/paper/make_figures.py` writes `research/paper/figures/` and
  `research/paper/tables.md`. [PENDING: add the Section 5.4 matched-refinement and per-refinement analysis to
  `make_figures.py`; the numbers above were computed from `results/push64b-32b/*/report.json` (`history[].refined`).]
- **Registrations and log:** `research/DISCOVERY_PLAN.md`, `research/PREREG_64bp.md`, `research/EXPERIMENTS.md`.
- **Certified constructions:** `data/constructions/6.4b_medha_*.json`.

[CHECK: archive the untracked run outputs and construction files, commit the remaining scripts, and tag a release with a
DOI.]

## 11. AI-assistance disclosure

**What the coding agents did.** AI coding agents (Claude Code, a closed frontier model, outside the open-model system
under study):
- wrote most of the system's code, the optimisers, all certifiers, the control grammars and the analysis scripts;
- ran experiments under the author's instructions, including the basin hunts and resolution pushes behind Box 1;
- drafted parts of the text, including this draft.

**What is measured.** The open models under study (Qwen3 4B, 8B, 14B and 32B) are the only models whose contributions
are measured. No certified value in this paper is credited to them.

**What the author did.** The author designed the programme, wrote the registrations, chose the controls, decided what
to report, checked the results, and is responsible for every claim. All mathematical claims are machine-certified in
exact arithmetic.

## References

[CHECK: verify every entry; renumber at submission.]

[1] B. Romera-Paredes et al. Mathematical discoveries from program search with large language models. *Nature* 625
(2024).
[2] A. Novikov et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131, 2025.
[3] B. Georgiev, J. Gómez-Serrano, T. Tao, A. Z. Wagner. Mathematical exploration and discovery at scale.
arXiv:2511.02864 (v3, 22 Dec 2025).
[4] R. T. Lange, Y. Imajuku, E. Cetin. ShinkaEvolve: towards open-ended and sample-efficient program evolution.
arXiv:2509.19349, 2025.
[5] M. Yuksekgonul, D. Koceja, X. Li, F. Bianchi et al. Learning to discover at test time (TTT-Discover). [CHECK: arXiv
number, possibly 2512.23675.]
[6] Y. Wang et al. ThetaEvolve: test-time learning on open problems. arXiv:2511.23473, 2025.
[7] J. S. Ellenberg, C. S. Fraser-Taliente, T. R. Harvey, K. Srivastava, A. V. Sutherland. Generative modeling for
mathematical discovery. arXiv:2503.11061; *Adv. Theor. Math. Phys.* (2025).
[8] F. Bianchi, Y. Kwon, A. Pappu, J. Zou. Harnessing the collective intelligence of AI agents in the wild for new
discoveries (Einstein Arena). arXiv:2606.10402 (v2, 26 Aug 2026). Live leaderboard "Third Autocorrelation Inequality
(Upper Bound)", read 21-22 Dec 2026.
[9] F. Charton, J. S. Ellenberg, A. Z. Wagner, G. Williamson. PatternBoost. 2024. [CHECK]
[10] J. Lehman et al. Evolution through large models (ELM). 2022. [CHECK: not yet read.]
[11] T. Tao et al. Optimization constants repository, `constants/1d.md` (snapshot 19 Dec 2026). [CHECK: URL and
citation form.]
[12] Qwen Team. Qwen3 technical report. 2025. [CHECK]
[13] M. Matolcsi, C. Vinuesa. Improved bounds on the supremum of autoconvolutions. [CHECK: venue and year; local PDF in
`research/paper/`.]
[14] C. Boyer, Z. K. Li. [CHECK: title and venue of the gradient-method autocorrelation paper discussed in [3].]
[15] R. Zhang, F. Liu, X. Lin, Z. Wang, Z. Lu, Q. Zhang. Understanding the importance of evolutionary search in
automated heuristic design with large language models. 2024. [CHECK: authors, venue (PPSN 2024?) and arXiv number.]
[16] [CHECK: GP-versus-LLM code-evolution comparisons.]
[B] Companion paper on the certified bounds, `research/paper/draft_bounds.md`.

---

## Appendix A. Every marker in this draft, and the changelog

**PENDING (experiments):**
1. [PENDING: 6.4bp L arm, Qwen3-32B-AWQ on Kaggle, seeds 21-23; matched-program comparison vs S/M/R]: abstracts,
   Sections 1, 6.3, 9, Table 1.
2. [PENDING: S/M/R seeds 22-23]: Section 6.3, Section 9.
3. [PENDING: 2 more random-family control seeds for Regime 2b]: Sections 5.4 and 9. The decision rule is in Section 5.4.
4. [PENDING: driver-equivalence check, same S seed under both drivers]: Sections 3.5 and 9.
5. [PENDING: frozen-set noise floor, being measured]: Sections 6.1 and 9.
6. [PENDING: pre-declared secondary metric (per-program escape share) and possibly more seeds, to be registered before
   L runs]: Section 6.2.
7. [PENDING: OSF registration]: Section 3.6.
8. [PENDING: counterfactual: the seed strategy with its re-polish sharpness swept (CBETA 30/300/3000), and hunts from
   S/M strategies at matched compute]: Box 1.
9. [PENDING: per-refinement matched curves figure], and the `make_figures.py` addition: Sections 5.4 and 10.
10. [PENDING (optional)]: random-family hybrid and polish spread (Section 5.2); C2 on a second problem (Section 5.4).

**FINAL VALUE / COMMIT:**
11. [FINAL VALUE: 1.4483414347]: Box 1. Freeze at submission, after the running pushes finish.
12. [COMMIT: confirm the hashes and add the final pre-L hash]: Section 3.6.

**CHECK:**
13. (FunSearch's main text, its Supplementary Information and ELM were checked on 22 Dec 2026: none runs a no-LLM search control at matched compute.), plus Zhang
    et al. [15], the GP-vs-LLM comparisons [16], Matolcsi-Vinuesa [13], Boyer-Li [14] and Georgiev §44.1: Section 8.
14. Further CHECKs:
    - the live leaderboard screenshot at submission (Section 2.3);
    - the third verifier's run log (Section 2.2);
    - the Downloads file's time zone and access time (Box 1);
    - report.json's 144 against 145 (Section 6.4);
    - the uncharged-work audit and a human re-check of the certificate (Section 9);
    - Claude Code token and hunt wall-clock totals (Table 1);
    - the 8B samples snapshot (Section 4.3);
    - references; the release archive.

**Changelog.**
- **v2.1 (22 Dec 2026), after an independent TMLR-style review ("reject in current form, resubmission
  encouraged"):**
  1. **Seed 12 matched refinements.** Seed 12 has 18 generations but 15 refinements. Matched at k = 15 its margin is
     2.39 × 10⁻³, not 2.2 × 10⁻⁵ (Table 1, Table 7). All three matched margins are now stated to hinge on the control's
     16th refinement.
  2. **Section 5 framing.** Section 5 now leads with matched compute. Per-seed P values are 0.84, 0.74 and 0.59, and the
     text notes that pooling ignores clustering. Equal wall-clock is secondary. "Erases" and "removes most" are gone
     from the abstracts. Abstract B no longer contradicts Section 5.4.
  3. **Cross-setting thesis.** The thesis is replaced by per-setting descriptions, with the confounds between settings
     stated (Section 1, Section 9).
  4. **Arm differences.** A new Section 3.5 covers drivers, `--proposal-quality`, the `rich_ideas` provenance, the
     missing M control and the machines. The review said `--proposal-quality` adds a 0.995 pre-evaluation filter in
     6.4bp. The code disables that filter under graded fitness (`loop.py`, line 317), and the draft says so.
  5. **Setting 1** is reworded to "the benchmark could not detect a contribution".
  6. **The record.** It is removed from the abstracts and moved to Box 1, with "no credit to the open models under study"
     and the at-least-87% compute share. The "key strategic idea" claim is dropped, and the counterfactual is added as
     PENDING. The replay finding is added (bit for bit with case seed 6401, so the REPRO marker is resolved), along with
     the Downloads-file timeline.
  7. **Pre-registration.** The noise-floor defect is disclosed, power caveats are added, the secondary metric is marked
     PENDING, commit hashes are given, and OSF is suggested.
  8. **Related work.** Zhang et al., GP-vs-LLM comparisons, Matolcsi-Vinuesa and Boyer-Li are added as CHECKs. C1 is
     weakened.
  9. **Minor.**
     - 6/6 vs 0/2 is labelled [E] (pools two protocols).
     - Case times are now 25.3 / 25.3 / 24.7 s.
     - The Section 5.2 hybrid is now named the seed-only hybrid (no random-family hybrid was run).
     - Program counts are settled at 147 evaluated and 145 children, so M is 18/145 and R is 15/145.
     - The third verifier is added.
     - Appendix D and the author notes are moved to `research/paper/draft_system_v2_notes.md`.
- **v2 (22 Dec 2026):** first draft of the redraft from `draft_system_v2_plan.md`.

## Appendix B. Engineering lessons

1. **Value-mode fitness ties.** When every child starts from the global best and must return something no worse, 95% of
   children tie exactly, and selection degenerates to "newest first" (98.7%). Grade programs as search methods.
2. **Timing-dependent grading creates phantom wins.** A +1.95 in-run margin shrank to +0.37 on fresh seeds. Use
   deterministic budgets and re-grade every claimed win on fresh seeds.
3. **Text near-duplicate filters discard correct small edits** (similarity 0.998 for a one-line fix). Check for
   duplicates by behaviour.
4. **Audit the seed.** Dead code was our seed's only real flaw, and nobody, human or model, saw it until the
   decomposition.
5. **Fit the answer to the budget.** A 3,200-token seed with 2,048-token answers truncated every full rewrite.
6. **Small models copy what they are shown.** Give them ideas, not code.
7. **Fail loudly.** A dead model-server thread produced 2,195 empty answers before we added a stop after 40 consecutive
   failed calls.
8. **Strawman seeds inflate gains.**
9. **Replay with the seed the grader used.** A replay with the run seed instead of the case seed looked like a
   reproducibility failure (Box 1).

## Appendix C. Other exploratory results (not part of the claims)

- **Online bin packing, one seed [E].** Results on held-out test instances, as excess over the L1 bound (noise floor
  0.02):
  - best fit: 4.24%;
  - random heuristics from a fixed grammar: 2.95% (1,156 programs);
  - Qwen3-14B sketch-and-fit: 2.76% (108 programs, 329,758 tokens).

  Not compared with FunSearch, whose published numbers use different instances.
- **Iteration on a converged hybrid [E].** LLM 0/116, control 0/360.
- **Edge-singular terms [E].** A joint re-fit at n = 4800 ends 4.7 × 10⁻⁶ below the plain push (1.4538013501 against
  1.4538060728).
