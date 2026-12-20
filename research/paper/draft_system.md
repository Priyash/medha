# Sketch and Fit: How Small Language Models Help Mathematical Discovery

> **Correction (20 Dec 2026, after a literature check):** our certified values are **not** best known values. 6.2
> (best 1.5026646134) and 6.6 (best 0.4103779773, Chen and Gu, arXiv 2610.18888) were beaten in October and November
> 2026. 6.3, 6.4 and 6.5 are behind newer values, and 6.50 matches them. The best published 6.4(b) value is 1.4523, not
> 1.4557. Claims of "new records" in this draft must be reframed or the bounds improved. See docs/results.html
> section 1a.


*Author: **TODO** (name, affiliation, contact). Draft of 19 Dec 2026, target: TMLR (or a NeurIPS Math-AI workshop
version). Not for circulation. Items marked **TODO** must be resolved before submission. Companion paper: "Certified new
bounds for extremal autocorrelation and related problems" (`research/paper/draft_bounds.md`, cited here as [B]); every
certified value quoted below is documented there.*

---

## Abstract

LLM-driven program search has produced new constructions in mathematics. It is rarely clear how much of a gain comes
from the language model and how much from the search scaffold and its numerical optimiser. We study this question with
open models (Qwen3 4B, 8B and 14B, 4-bit, on a 16 GB laptop) in an evolutionary program-search system that has exact
certification, deterministic graded fitness, and a seed-only control at equal wall-clock for every arm. On problems where
the model must improve a strong local-search heuristic, the models did not help. In a registered 2-hour comparison on a
discrete-geometry problem, the 14B arm's best child was +0.05 above the seed, against a noise floor of 1.2, while the
control equalled the published record. Two analyses explain why. A headroom analysis shows that even 120 random
retunings and six structurally different methods gain at most about one noise floor: the benchmark is saturated. A
failure decomposition into ideation, implementation and selection shows that the model rarely spots the seed's one real
flaw (0/10). Given the fix, it implemented it correctly 5 times out of 5, but our text-based near-duplicate filter
discarded all five. Selection was not the bottleneck (20/20). A five-arm ablation of the 8B model shows that it copies
the example programs in its prompt. We then introduce a structured-family mode: the model writes a short parametrised
construction family, and a fixed deterministic optimiser fits it. On a signed autocorrelation problem, in two seeds, 19
of 96 and 9 of 92 LLM children beat the seed family by more than the noise floor, against 0 of 1,020 in the seed-only
control and 0 of 260 for randomly generated families (one-sided Fisher p ≈ 8 × 10⁻¹² against random families;
descriptive, since children share lineages). Polished by the same optimiser, the LLM-found structures certify
C′ ≤ 1.4579982523 and C′ ≤ 1.4569358258, against 1.4603 from the control's structure and 1.4599 from scratch, closing
70% of the gap between our classical baseline and the best published 1.4557, which they do not reach. This is a
controlled, replicated, LLM-credited gain. We close with lessons for anyone building such systems.

## 1. Introduction

Program-search systems pair a language model with an evaluator. The model proposes programs that construct or search
for mathematical objects, the evaluator scores them, and an evolutionary archive keeps the best [1-4, 11]. Reported
successes use frontier models and large compute budgets. Two questions are usually left open. **Attribution:** would
the same scaffold, with its seed program and numerical optimiser but no model, have done as well at equal compute?
**Regime:** on which kinds of problem does a model help, and when is a small open model enough?

This paper reports a one-person research programme on these questions. The companion paper [B] reports what the system
and its classical optimisers produced: new certified bounds on several extremal problems. Here we ask what the language
model added. Our answer has three parts.

**Contributions.**
1. **A discovery system built for attribution** (Section 3): exact scorers and certificates, graded fitness (each
   program scored as a search method on a fixed benchmark with fixed seeds and deterministic step budgets), a seed-only
   control and a mutation control at equal wall-clock, calibrated noise floors, and pre-registered pass rules written
   before each run.
2. **Controlled studies of small open models** (Section 4): a calibration run, a five-arm proposal ablation of an 8B
   model, a 14B model with small-model fixes, fresh-seed re-grading, and a registered 14B-vs-control comparison. None
   showed a gain on local-search tasks.
3. **Why they fail** (Section 5): a headroom analysis that bounds the gain any program can achieve under the benchmark,
   and a failure decomposition into ideation, implementation and selection. Most of the failure is explained by
   saturation. Two of the failures were our own system's defects.
4. **A remedy and the first controlled LLM-credited gain** (Section 6): structured-family mode. The model contributes
   structure and a fixed optimiser contributes numbers. On a signed autocorrelation problem the LLM-found structure leads
   to a certified bound that neither the control nor the classical optimiser reached. We say plainly that it is still
   above the best published value.
5. **Lessons** (Section 7): fitness ties, timing-dependent grading, text-duplicate filters that discard correct edits,
   dead code in seeds, and silent model failures. Each was measured and is cheap to avoid.

## 2. Problems used

We use problems from a recent catalogue [1], named neutrally as in [B]. Each has an exact scorer.
- **Problem A** (first autocorrelation inequality): a minimax over a step function's autoconvolution. Used in value mode
  and graded mode.
- **Problem E** (minimum-over-shifts autocorrelation): a maximin. Used for graded-fitness calibration.
- **Problem G** (largest subset of [12]³ with no five points on a sphere or plane): integer-valued, record 33 [1]. Used
  for the policy track. The model writes a short tabu-search policy, and a fixed exact engine, identical in every arm,
  runs it. A policy that tampers with the engine is rejected before evaluation.
- **Problem C(b)** (signed autocorrelation without absolute value; upper bound, best published 1.4557 [1]): used for
  structured-family mode. We chose it because it is the one problem in [B] where our classical optimiser lost to the
  best published value (1.4599 from scratch).

## 3. The system

**Loop.** PUCT parent selection over an archive with islands; prompts containing the parent, its feedback, inspirations
and run notes; full rewrites or SEARCH/REPLACE edits; static checks; sandboxed, time- or step-budgeted evaluation with
exact scorers; and a promotion stage that reruns the top child of each generation with a longer budget for record
attempts. Models run locally (MLX, 4-bit) or on rented GPUs (vLLM). Every certified result passes through the
certification of [B].

**Fitness modes.** In *value mode* a program starts from the best construction so far and is scored by what it returns.
In *graded mode* a program is scored as a search method. It runs from scratch on a fixed benchmark of cases with fixed
seeds, and its grade is the sum (or mean) of its case scores. For G the benchmark is n = 10, 11, 12 × 3 seeds. In
structured mode it is three fixed seeds at the target resolution. We first budgeted cases in wall-clock seconds and later
switched to deterministic step budgets (800 policy steps per case for G) after measuring timing noise (Section 7).

**Noise floors.** For each benchmark we regrade the seed on several fresh seed sets and set a noise floor that a claimed
win must exceed: 1.0 for the timed G benchmark (seed grade sd 0.6), 1.2 for the deterministic one (sd 1.16 over five
calibration sets), 0.004 for the structured C(b) benchmark, and 10⁻⁶ for the hybrid-seed iteration.

**Controls.** The *seed-only control* (`--control`) runs the same loop, with the same islands, children per generation,
budgets and wall-clock, but every child is the seed program rerun with a fresh random seed and no model is called. The
*mutation control* randomly perturbs the seed's constants. Running the control on a CPU at least as fast as the LLM arm's
favours the control, so our test of the model is conservative.

**Registration.** Before each session we wrote down the arms, budgets, seeds and pass rule, and we recorded every
amendment, with its reason, before the runs it affected. For G the pass rule for an LLM-credited record was: the LLM arm
certifies a set larger than the record, no control run reaches that size, and the winning policy, rerun 10 times for 8
minutes, reaches the record size at least 3 times against at most 0 for the seed.

**Small-model mode** (`--small-model`). The prompt carries idea summaries instead of copyable example code, a different
search direction for each child, an instruction to rewrite one named function at a time, safe engine helpers, and prose
guidance.

**Structured-family mode** (Section 6). The editable block is a family: `family(params, n) → heights`,
`init_params(rng)`, and an optional `describe()`. Everything else is fixed: the objective, a projection, and an engine
with helpers (grids, piecewise-linear profiles, cosine and sine series, bumps, edge terms, sigmoids) and a deterministic
fitter (multi-start L-BFGS on a log-sum-exp smoothing with continuation, using an analytic gradient in the heights times
a forward-difference Jacobian of the family, then Nelder-Mead on the exact score for at most 12 parameters, under a
budget counted in family calls). Every evaluation fits the family from `init_params`, so a score belongs to the family,
not to an archived construction polished again. Before evaluation, static checks refuse a changed fixed part, blocks over
a length limit (which prevents hard-coded constructions), calls to the scorer or the optimiser, imports other than
numpy and math, and reflection.

## Results at a glance

**Headline (updated 20 Dec 2026; supersedes older numbers below where they differ):**
- **Signed autocorrelation 6.4(b), 3 of 3 seeds:**
  - the LLM's structures improved on the seed 45/296 times, against 0/1,280 for the seed-only control and 0/260 for
    random structured families (Fisher one-sided p < 1e-11, child-level, descriptive);
  - structure from the LLM plus the classical optimiser certifies C' <= 1.4579983, 1.4569358 and 1.4576437, against
    1.4603270 from the control's structure each time;
  - continued to n = 2400: **C' <= 1.4565956537**, 0.0009 from the best published 1.4557 (79% of the gap from our
    classical baseline closed).
- **Online bin packing (beyond mathematics), held-out test instances:** LLM sketch-and-fit 2.76% excess, random
  heuristics 2.95%, best fit 4.24%.
- **Where small LLMs did not help:** local-search tuning on a saturated benchmark (6.60; the best possible gain is
  about one noise floor).


Every number below is recomputed from the saved run outputs by `scripts/paper/make_figures.py`. It writes Figures 1-4
to `research/paper/figures/` (each with a CSV of the plotted data and all statistics in `stats.json`), and Tables
R1-R5 with the full statistics to `research/paper/tables.md`. Noise floors: 1.2 for the deterministic G benchmark
(1.0 for the earlier timed one), 0.004 for the structured C(b) benchmark. A child "beats" a program only when its grade
exceeds that program's by more than the floor.

- **Local search (Problem G): no model gain, and little room for one** (Sections 4-5). In the registered 2-hour pair
  the 14B arm's best child was +0.05 over the seed, and 1 of 72 proposals beat its parent at all (Table R3). Headroom
  (Figure 4, Table R5): the top 5 of 138 random retunings, re-graded on fresh seed sets, average +0.98 (bootstrap 95% CI
  +0.38 to +1.60). The best single program averages +1.69, about 1.4 noise floors. None of eight alternative methods or
  seven hand-written ideas has a fresh-seed mean above the floor. Failure decomposition (Table R4): ideation 0/10 found
  the seed's flaw; given the fix, implementation was correct 5/5 but the text filter discarded 5/5; selection picked a
  known-better program first 20/20.
- **Structured families (Problem C(b)): the model's structure helps, on two seeds** (Section 6, Figure 1, Table R1). Both
  14B runs beat the seed family's grade by +0.0114 and +0.0112 (about 2.8 noise floors). Both seed-only controls and the
  random-family arm stayed at the seed's grade for 90 minutes. Children beating the seed: 19/96 (seed 1) and 9/92
  (seed 2) for the LLM, against 0/1,020 for the control and 0/260 for random families. One-sided Fisher exact tests: LLM
  pooled against control p = 3.9 × 10⁻²⁴, against random families p = 7.9 × 10⁻¹²; per seed against random families
  p = 3.7 × 10⁻¹² and 4.2 × 10⁻⁶. Read these p-values as descriptive. The seed-beating children come from 4 of 4 and
  3 of 8 first-generation lineages, so they are not independent. At the run level (2/2 LLM runs against 0/3 non-LLM runs
  with any seed-beating child) p = 0.1, the smallest p available with five runs. A seed-only child in structured mode
  refits the seed family on the same fixed grading seeds, so its grade equals the seed's by construction. The random-family
  arm is therefore the informative comparator.
- **What the model adds** (Figure 2). Random families beat their own parent more often than the LLM's children do (21%
  against 14% of proposals beyond the floor), but only from weak random parents. None reaches the seed's grade. Mean gain
  over the parent among valid children is −0.045 for the LLM and −0.086 for random families (difference, bootstrap 95%
  CI +0.013 to +0.068).
- **Gap closure** (Figure 3, Table R2). The same classical polish ends at 1.460327 from the control's structure (both
  seeds) and at 1.459868 from scratch. From the LLM's structures it ends at certified 1.4579982523 and 1.4569358258.
  Those close 45% and 70% of the gap from the scratch baseline to the best published 1.4557 (0.00417 down to 0.00124).
  Neither reaches 1.4557.

## 4. Controlled studies of small open models

### 4.1 Calibration on Problem A (value mode)

A first session (Qwen3-4B, two T4 GPUs, 54 generations, 11.5 GPU-hours) reached 1.56361 from scratch. The seed-only
control, from scratch (8 CPU workers, 200 minutes, 1,672 programs, all valid), reached a certified 1.5147583526 and was
flat after about 20 generations (1.514924 at generation 1, 1.514758 at 209). Value mode produced almost no learning
signal. 95% of the control's children tied their starting score exactly, and PUCT expanded the newest generation 98.7% of
the time. This motivated graded fitness: on Problem E a good program now grades 0.4041 and a useless one 0.2822.

A second observation set the tone for the rest of the programme. On E, the seed-only control alone, warm-started from a
strong construction, certified 0.4103039113 in seven generations, above the previous published value (see [B]). Without a
control, that run would have read as an LLM-free "discovery" by the loop, and with a model in the loop it would have been
credited to the model.

### 4.2 Problem G: the 8B pilot

With the strong tabu seed (32 at n = 12 and 30 at n = 11 from scratch in about 40 s; an earlier feasible-only seed froze
at its first maximal set, with 98% of its proposals no-ops), Qwen3-8B writing policies for one hour reached 32 at n = 12.
The seed-only control reached 33, which equals the record. Only 29% of the model's programs were valid: 21 of 48 repeated
an earlier program, 5 had no program, and 1 used an engine attribute that does not exist. No child beat the seed's
grade.

### 4.3 A five-arm proposal ablation (Qwen3-8B)

To find out why, we held the parent (the seed policy) and the prompt context fixed and changed one factor per arm. Valid
candidates were run at n = 12 from scratch for 30 s on fixed seeds, where the seed policy averages 31.5.

**Table 1. Proposal ablation, Qwen3-8B 4-bit, 56 samples.**

| arm | samples | valid | near-duplicates | mean size of valid (seed 31.5) |
|---|---|---|---|---|
| A full rewrite, T = 0.7 | 12 | 58% | 33% | 31.57 |
| B SEARCH/REPLACE edits | 12 | 50% | 42% | 31.5 |
| C temperature 1.0 | 12 | 58% | 25% | 31.79 |
| D thinking on (4,096 tokens) | 8 | 38% | 38% | 31.33 (2 truncated) |
| E minimal prompt, no examples | 12 | 92% | 0% | 23.5 |

Every near-duplicate was an exact copy of one of the example programs shown, with one constant nudged. The model's stated
idea often did not match its code, and the same prompt returned nearly the same answer. Thinking mode cost 140-220 s per
answer and added nothing of substance. Without examples (arm E) the model stopped copying but wrote much worse code. No
proposal beat the seed. **TODO:** an earlier snapshot of about 50 samples differs slightly. Use the final summary
consistently and release the samples file.

### 4.4 Qwen3-14B with small-model fixes

A 25-minute pilot with `--small-model` made 16 proposals: 11 valid (69%) and none near-duplicates among the 13 with code.
One child graded +1.95 above the seed in the run, against a noise floor of 1.0. **Fresh-seed validation removed it:**
regraded side by side, it was +0.04 on the official seeds, and +0.03 and +1.04 on two fresh seed sets, a mean of +0.37.
The in-run margin came from benchmark cases timed in seconds on a busy machine. We switched to deterministic step budgets
before the registered run.

### 4.5 The registered 14B comparison

Both arms ran for 2 hours, graded with deterministic 800-step cases (noise floor 1.2). The LLM arm ran 18 generations,
72 children, of which 37.5% were valid. Its best grade was +0.05 over the seed, and no child beat it. The seed-only control
ran 38 generations and again reached 33 at n = 12. **The registered pass rule was not met.** At this model size, the
model does not improve a strong classical seed on this task.

## 5. Why: saturation and a failure decomposition

### 5.1 Headroom: can any program beat the seed?

Before blaming the model, we asked whether the benchmark leaves room for any program to win. All comparisons are paired
against the seed, on fresh seeds. The seed's official grade, 260.70, is a low draw; its fresh-seed grade is about 261.7.

**Table 2. Headroom above the seed policy (deterministic grading, noise floor 1.2).**

| test | result |
|---|---|
| 120 log-normal retunings of the seed's constants, plus an 18-point grid | top 5 averaged +1.0 ± 0.35; best +1.7 ± 0.8 (about 0.2 points of set size per case) |
| six structurally different methods (steepest tabu, penalty tabu, ruin-and-recreate, multistart, simulated annealing, iterated local search) | none beats the seed (−0.02 to −48) |
| 4× the step budget | no method's advantage appears only with more search |
| seven hand-written improvement ideas | none beats the seed beyond the noise floor on two seed sets |

The best gain any program achieves is about one noise floor. A single grading of nine cases cannot detect that reliably.
The benchmark is saturated, so a larger model would not change the outcome on it. Figure 4
(`figures/fig4_headroom_660.png`) shows the paired grade differences. On the official seed set, which was also the
selection set, the retunings spread up to +4.0. Re-graded on fresh seed sets, the top five average +0.98 (bootstrap 95%
CI +0.38 to +1.60). On fresh seeds, every alternative method and every hand-written idea is within or below the ±1.2
band.

### 5.2 Ideation, implementation, selection

We split the pipeline into three stages and tested each in isolation, using the 14B model and the loop's own prompts.

**Table 3. Failure decomposition (Qwen3-14B, Problem G).**

| stage | test | result |
|---|---|---|
| ideation | asked 10 times for 5 concrete ideas, with the loop's own context | 0/10 spotted the seed's one real flaw (a rebuild rule that never fires within 800 steps); 2/10 proposed a related destroy-and-repair idea |
| implementation | given the one-line fix as the child's direction, 5 attempts | 5/5 correct, but **all five were discarded by the text near-duplicate filter** (similarity 0.998) before grading; multi-part ideas came back as rewrites that changed nothing |
| selection | a known-better program inserted into the real archive, PUCT simulated over generations | picked first in 20/20 simulated generations |

The decomposition found two defects in our own system. The first was in the seed: its rebuild trigger (`STUCK = 800`)
was dead code under 800-step cases. The second was in the filter, which was correct for full rewrites and wrong for
one-line edits. We fixed both before any further run. The seed now uses `STUCK = 120`, chosen in a paired check of six
values. Over five calibration seed sets it is no better on average (−0.20 ± 1.16), which again confirms saturation. The
old seed is kept byte for byte as a variant, for reproduction. In graded mode the text filter is replaced by a
behavioural check: exact repeats are refused, every other child is graded, and a child whose grade is bit-identical to
its parent's is labelled "behaviourally identical" and never counts as an improvement.

**Reading.** On G, the binding constraint was the benchmark's headroom, followed by the model's ideation. Implementation
was limited mainly by our filter, and selection was fine. Small models are poor at tuning a local search, which
classical optimisers already do well. Wins in this field seem to come from structure plus optimisation, and that
suggested the next design.

## 6. Structured families: the model proposes structure, the optimiser fits numbers

### 6.1 Design rationale

If the model's comparative advantage is structure (a basis, endpoint behaviour, a symmetry, a parametrisation, starting
values) and its weakness is numerical tuning, then the model should write only the structure and a fixed optimiser
should do the tuning (Section 3). Because the fitter is identical in every arm and fits every family from scratch, any
gain belongs to the family. We tested this on Problem C(b), the one problem in [B] where our classical recipe stalls above
the best published value.

### 6.2 Results: two seeds against a seed-only control

**Table 4. Structured-family mode on C(b), Qwen3-14B 4-bit on the laptop against a seed-only control, equal wall-clock,
graded on 3 fixed seeds, noise floor 0.004.** Scores are certified upper bounds (lower is better). "Beating the seed"
means a grade more than the noise floor above the seed family's.

| run | LLM arm, best | control, best | children beating the seed family |
|---|---|---|---|
| pilot, 20 min, simple 5-parameter seed family | 1.562653 | 1.572871 | LLM 1 (+0.0087 in grade); control 0 |
| 90 min, strong 64-knot seed family (1.4992), seed 1 | **1.481875** | 1.495733 | **LLM 19 of 96** (best +0.0114 in grade, about 2.8 noise floors); control 0 of 512 |
| 90 min, same start, seed 2 | **1.479373** | 1.495733 | **LLM 9 of 92** (best +0.0112 in grade); control 0 of 508 |

The effect replicates. Figure 1 (`figures/fig1_trajectories_64b.png`) shows the best grade and the best construction
against wall-clock. Both LLM runs clear the noise floor within the first five minutes and keep improving. Both controls
stay at the seed family's grade for the full 90 minutes. In each 90-minute pair the control evaluated more than five
times as many children, because it pays no generation cost. That comparison is weaker than it looks: a seed-only child
in structured mode refits the seed family on the same fixed grading seeds, so its grade equals the seed's by
construction. The random-family ablation (Section 6.3) is the informative comparator. Pooled over both seeds, Fisher's
exact test (one-sided) on 28/188 against 0/1,020 gives p = 3.9 × 10⁻²⁴. Per seed, against the control, it gives
p = 9.9 × 10⁻²² and 1.3 × 10⁻¹⁰. Children within a lineage are not independent, so we do not read these p-values as
calibrated significance levels (`research/paper/tables.md`, Statistics).

**Table 5. Polishing each arm's best construction with the same classical optimiser** (signed L-BFGS with continuation
from [B]; resolution doubled to n = 1200, 400 restart cycles, identical settings and seed).

| start | seed 1 | seed 2 |
|---|---|---|
| LLM arm's construction | **C′ ≤ 1.4579982523** (certified exactly) | **C′ ≤ 1.4569358258** (certified exactly) |
| control arm's construction | 1.460327 (float) | 1.460327 (float) |
| classical optimiser from scratch (n = 800), same 400 cycles | 1.459868 (float) | — |
| best bound before LLM-based search | 1.45810 [**TODO** ref] | |
| best published | 1.4557 [1] | |

Only the starting structure differed. The LLM-found structures ended 0.0023 and 0.0034 below the control's, and 0.0019
and 0.0029 below the classical from-scratch result. Both beat the best bound from before LLM-based search. In both seeds
the model proposed family structures that the optimiser never found on its own. Across the two seeds, the combined
pipeline (LLM structure, then classical polish) closed 70% of the gap between our classical baseline and the best
published value: 0.00417 down to 0.00124 (Figure 3, `figures/fig3_gap_closure_64b.png`; Table R2). **It does not reach
the best published value, 1.4557**: the better of the two certified bounds is still 0.0012 above it. We regard this as a
controlled, replicated, LLM-credited gain. It is not a record.

### 6.3 Ablation: random structured families

Is the gain due to the model's proposals, or would any structural variation inside the same family framework do?
`--family-control random` draws families at random from a fixed grammar of building blocks: piecewise-linear knots,
Gaussian and rectangular bumps, exponential and power-law ends, products with the parent's family, and symmetric
variants. No LLM is called. The start (the 64-knot family, 1.4992), the grading and the 90-minute budget are the same;
the run reached 65 generations.

| Arm (6.4(b), the same strong start) | Best | Children beating the seed |
|---|---|---|
| Qwen3-14B, seed 1 / seed 2 | 1.4819 / 1.4794 | 19/96, 9/92 |
| Random families (no LLM) | 1.4957 | 0/260 |
| Seed-only control, seed 1 / seed 2 | 1.4957 | 0/512, 0/508 |

The improvement comes from the model's proposed structure, not from the structured-family framework or from random
structural variation. One-sided Fisher exact tests against the random arm give p = 7.9 × 10⁻¹² for both LLM seeds
pooled, and p = 3.7 × 10⁻¹² and 4.2 × 10⁻⁶ for seeds 1 and 2 separately (descriptive, as above). Figure 2
(`figures/fig2_gain_over_parent_64b.png`) shows why the random arm is not simply inactive. All 260 random families were
valid, and 21% of them beat their own parent by more than the floor (LLM: 14%), but these were improvements on weak
random parents. The best random family stayed 0.015 below the seed. Mean gain over the parent among valid children is
−0.045 for the LLM and −0.086 for random families (difference, bootstrap 95% CI +0.013 to +0.068). The LLM's
seed-beating children come from 4 of 4 (seed 1) and 3 of 8 (seed 2) first-generation lineages. At the level of runs,
2/2 LLM runs against 0/3 non-LLM runs had any seed-beating child (one-sided Fisher p = 0.1, the minimum available with
five runs). Unit-level replication therefore rests on two seeds.

**Caveats.** Two seeds for the LLM arm and one for the random-family arm. One polish seed per construction (the gaps
between the polished arms have not been compared with the optimiser's seed-to-seed spread). The scratch baseline ran at
n = 800 rather than 1200. The certificates use our in-house verifier only.

### 6.4 Pending (**TODO**)

- **Third seed** of the structured pair.
- **Iteration with a hybrid seed** (`results/struct4`): the certified 1.45800 construction is embedded as a fixed base,
  with an LLM-redesignable correction on top (n = 1200, noise floor 10⁻⁶). This tests whether the model can keep adding
  structure once the optimiser has converged. Iteration from the 1.45694 construction is the natural next step.
- **Polish spread:** rerun Table 5 with several optimiser seeds from each arm's construction.
- **Second problem:** structured mode is implemented for the minimum overlap problem (Problem D of [B], Erdős overlap,
  `6.5s`) but not yet run.
- **Independent re-check** of both 6.4(b) certificates.
- **Stronger open model:** a registered arm with gpt-oss-120b on one rented H200 (about $17 for three hours) has not
  run. A test-time-RL arm (session 3, registered) has not run either.

## 7. Lessons for builders of discovery systems

1. **Always run a seed-only control at equal compute.** A loop around a strong optimiser produces records by itself (our
   control certified a new bound on E, and equalled the record on G). Without the control, those results would have been
   credited to the model.
2. **Measure headroom before blaming the model.** If no program, including hand-written and structurally different ones,
   can beat the seed by several noise floors, the benchmark cannot show a model's value. Make method quality move the
   grade (larger n, more seeds, size-sensitive scores, or problems where structure matters).
3. **Value-mode fitness ties.** When every child starts from the global best and must return something no worse, 95% of
   children tie exactly, and selection degenerates to "newest first" (98.7%). Grade programs as search methods instead.
4. **Timing-dependent grading creates phantom wins.** A +1.95 in-run margin shrank to a +0.37 mean on fresh seeds. Use
   deterministic step budgets, calibrate a noise floor, and re-grade every claimed win on fresh seeds.
5. **Text near-duplicate filters discard correct small edits.** A one-line fix has similarity 0.998 to its parent. In
   graded mode, check for duplicates behaviourally.
6. **Audit the seed.** A dead trigger in our seed was the seed's only real flaw, and nobody, human or model, saw it until
   the decomposition.
7. **Fit the answer to the budget.** A 3,200-token seed with 2,048-token answers truncated every full rewrite, and
   small-model edits were then 99.7-100% copies. Short editable blocks (about 600 tokens) fixed this.
8. **Small models copy what they are shown.** Give them ideas, not code, and a different direction for each child.
9. **Fail loudly.** A local model server thread died and 2,195 empty answers went unnoticed until we added a stop after
   40 consecutive failed calls.
10. **Strawman seeds inflate gains.** Our first G seed froze at its first maximal set. Any LLM "gain" over it would have
    been a rediscovery of textbook tabu search.
11. **Register before running.** Each amendment above was written before the runs it affected, so a reader can tell
    design from hindsight.

## 8. Related work

FunSearch [11] evolved short functions with small models over millions of samples. AlphaEvolve [2] evolves whole programs
with frontier models, and its mathematical follow-up [1] reports problem-by-problem results across a large catalogue. It
notes that evaluator exploits are common and that cheaper models can be the most cost-effective. ThetaEvolve [4] showed
that an open 8B model can refine published constructions at scale (tens of thousands of programs on eight A100s).
TTT-Discover [3] trains the model at test time and reports gains over frozen-model search. ShinkaEvolve [14] focuses on
sample efficiency. Ellenberg et al. [15] re-implemented FunSearch and found model cost and effectiveness only weakly
correlated in their setting. PatternBoost [12] alternates local search and a transformer on discrete problems. Our work
differs in emphasis. We ask about attribution under controls, we bound the achievable gain before evaluating a model, and
we decompose failures by stage. Our structured-family mode is closest in spirit to systems in which the model writes
constructors and an optimiser tunes them. We isolate the model's contribution by fixing the optimiser.

## 9. Threats to validity

- **Scale.** Models up to 14B at 4-bit on a 16 GB laptop, about 70-100 proposals an hour for the 8B. Conclusions about
  "open LLMs" are about this regime. A larger open model may behave differently, which is why the gpt-oss-120b arm is
  registered.
- **Seeds and replication.** The structured-mode result has two seeds for the LLM and control arms and one for the
  random-family arm. Child-level Fisher p-values are descriptive because children share lineages; at the run level,
  2/2 against 0/3 gives p = 0.1. The G results include several control seeds but one registered LLM pair.
- **Benchmark dependence.** Saturation is a property of our G benchmark. A different benchmark could show model value
  (Lesson 2).
- **Verifiers.** The C(b) certificate uses our in-house exact verifier. The independent second checker of [B] covers
  other problems and was itself written by a separate AI agent (Section 10).
- **Literature.** Comparisons with published values are subject to the literature check of [B] (**TODO**).
- **Single machine.** All local runs shared one laptop. Wall-clock grading was affected by load, which is why we moved to
  step budgets.

## Broader impact and applications

The method decouples structure from numbers: a language model proposes a parametrised design, a classical optimiser
fits it, and an exact or trusted scorer verifies the result. It applies wherever a designable object has a reliable
score:
- **low-autocorrelation waveform and sequence design** for radar, sonar and spread-spectrum communications, which is
  directly related to the autocorrelation problems studied here;
- **engineering design** with simulators as scorers (antenna arrays, filters, optical components);
- **packing and placement** (sensor layout, spacing);
- **heuristics inside fixed solvers** (scheduling, routing, compilation);
- **mathematical research** (certified bounds and counterexamples).

Two further points matter beyond the records. The experimental protocol (registered controls, saturation and headroom
analysis, failure decomposition) is a reusable way to test whether an AI system actually contributed to a discovery.
And the results were obtained with a 4-bit 14B model on a laptop, so such discovery work is within reach of groups
without frontier-model budgets.

## 10. AI-assistance disclosure

AI coding agents (a closed frontier model, outside the open-model system under study) were used to implement most of the
system, some optimisers and the analysis scripts, and a separately instructed agent wrote the independent checker used
in [B]. The open models under study (Qwen3 4B/8B/14B) are the only models whose contributions are measured and credited
in this paper. The human author designed the programme, wrote the registrations, chose the controls, checked the
results, and is responsible for every claim. All mathematical claims are machine-certified.

## 11. Reproducibility

Code: `medha/discovery/` (loop, grading, `structured.py`), problem definitions in `medha/discovery/problems/`, and seeds
in `medha/discovery/seeds/`. Studies: `scripts/eval/proposal_study.py`, `headroom_660.py`, `failure_decomp_660.py`.
Figures, tables and statistics: `scripts/paper/make_figures.py` regenerates `research/paper/figures/` and
`research/paper/tables.md` from the run outputs. Registrations and amendments: `research/DISCOVERY_PLAN.md`. Certified constructions: `data/constructions/` (C(b):
`6.4b_medha_llm_hybrid_n1200.json` and `6.4b_medha_llm_hybrid_s2_n1200.json`; verify with `scripts/eval/verify_6_4.py`). **TODO:** archive the run outputs
(`results/{proposal_study,small14,pair14,pilot2,headroom,failure_decomp,gaps,struct2,struct3,struct4,ablate64}`,
currently untracked), commit
the 14B fresh-seed re-grading file, and tag a release with a DOI.

## References

**TODO:** verify and complete every entry.

[1] B. Georgiev, J. Gómez-Serrano, T. Tao, A. Z. Wagner. Mathematical exploration and discovery at scale. arXiv:2511.02864, 2025.
[2] A. Novikov et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. Google DeepMind, 2025.
[3] TTT-Discover, 2026. **TODO**.
[4] ThetaEvolve, 2025. **TODO**.
[11] B. Romera-Paredes et al. Mathematical discoveries from program search with large language models. Nature 625 (2024).
[12] F. Charton, J. S. Ellenberg, A. Z. Wagner, G. Williamson. PatternBoost. 2024.
[14] ShinkaEvolve, 2025. **TODO**.
[15] J. S. Ellenberg et al. (FunSearch re-implementation), 2025. **TODO**.
[16] Qwen Team. Qwen3 technical report, 2025. **TODO**.
[B] Companion paper, `research/paper/draft_bounds.md`.

## Appendix. Open TODOs

1. Structured mode: third seed; hybrid-seed iteration (`results/struct4`); polish spread (several optimiser seeds per
   arm); a second problem (D); a second seed of the random-family ablation.
2. gpt-oss-120b arm and the test-time-RL arm (registered, not run).
3. Reference for 1.45810; complete the bibliography; renumber the references.
4. Release the proposal-study samples and use one snapshot; commit the 14B fresh-seed re-grading file.
5. Figures 1-4 are generated; check them against the final text before submission.
6. Archive the untracked run outputs; DOI release.
7. Independent checker for both C(b) certificates.

*Provenance (remove before submission): `docs/results.html` (sessions, proposal study, 14B, headroom, failure
decomposition, structured families); `research/DISCOVERY_PLAN.md` (registrations, amendments 2-3, the 14B result, the
post-decomposition changes); `results/struct2/*.log` and the construction file's metadata (Table 5 settings);
docstrings of `medha/discovery/structured.py` and of the study scripts.*

**Seed 3 (19 Dec 2026, to fold into Section 6.2):** the LLM arm reached 1.482536, with 17/108 children beating the seed
(the control 0); the hybrid certifies C' <= 1.4576436844 (control hybrid 1.460327). Across three seeds the LLM hybrids
reach 1.4579983, 1.4569358 and 1.4576437, against 1.4603270 from the control in every case. Pooled at the child
level, the LLM produced 45/296 improving children against 0/1280 for the control and 0/260 for random families. At
the run level, 3/3 against 0/3.

## Appendix: full experiment log

Every experiment, test and negative result, with outputs and commits, is listed in `research/EXPERIMENTS.md` (to be included as supplementary material).

**Resolution push (20 Dec 2026, to fold into Section 6.2):** the seed-2 LLM hybrid continued to n = 2400 certifies C' <= 1.4565956537, 0.0009 from the best published 1.4557 (the 0.0042 gap from the classical baseline is now 79% closed).

### Beyond mathematics: online bin packing (20 Dec 2026, to fold into Section 6)

Held-out test instances (never used in the run): best fit 4.24% excess over the L1 bound; random heuristics from a
fixed grammar (no LLM, 289 generations) 2.95%; Qwen3-14B sketch-and-fit (about 25 generations) **2.76%**, which is 35%
less waste than best fit and better than the no-LLM control (noise floor 0.02). One seed so far. FunSearch's numbers
use different instances and are not compared.

