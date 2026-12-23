# An improved upper bound for C′_{6.4}

### The one-sided signed (third) autocorrelation constant, by iterated basin hunting

*[AUTHOR] ([AUTHOR: affiliation, contact])*

*Draft v2.3, 23 December 2026. Target: Experimental Mathematics (research note). For Problem 6.4(b) this note replaces
`research/paper/draft_bounds.md`; the other bounds in that draft are superseded (Section 8.3) and are not part of this
note. Items in square brackets are placeholders that the author must resolve before submission; all of them are listed
in one place at the end, followed by a changelog.*

---

## Abstract

Let C′ = C′_{6.4} be the largest constant such that max_t (f∗f)(t) ≥ C′ (∫f)² for every integrable real-valued f supported on
[−1/4, 1/4] with ∫f ≠ 0. This is Problem 6.4(b) in the list of Georgiev, Gómez-Serrano, Tao and Wagner, and the
"third autocorrelation inequality (upper bound)" of the Einstein Arena. We show C′ ≤ p/q for an explicit step function
on n equal cells, stored in `data/constructions/6.4b_medha_basin_deep1200_1000301_n9600.json` (n = 9600; SHA-256 289a276e8a4364b191b0366de3cd609da046c74f1f0a0b7f32fd281682397350): C′ ≤ 1.4481827503 (rounded up), 6.3 × 10⁻⁴ below the best value on the live Einstein Arena leaderboard
(1.44881, 22 Dec 2026). The bound is certified in exact rational arithmetic by three checkers written in this project
(all by AI coding agents; Section 6.1), and an AI referee reproduced the exact fraction by a fourth method. A human
re-check is still outstanding.

As of 22 December 2026 this value is below every value we know of:
- AlphaEvolve's 1.4557 (2025; listed as 1.4556 in the Einstein Arena paper);
- the Einstein Arena paper's 1.4523 (table as of May 2026);
- 1.451299567, an unrefereed certificate for the two-sided variant (17 December 2026), which also bounds C′;
- 1.44881, the best entry on the live Einstein Arena leaderboard (read 21 and 22 December 2026), which it beats by
  6.3 × 10⁻⁴ (at least 6.2 × 10⁻⁴, since the displayed five decimals may round a value as low as 1.448805).

The construction comes from a classical basin-hopping search run under a fixed evaluation budget, with no language model
inside the search loop. Its parts are: L-BFGS on a log-sum-exp smoothing, with continuation in the sharpness;
exploration at half resolution with large jittered segment reversals and mirror moves; re-polishing from low sharpness;
Metropolis acceptance; and a population of two. Two further steps follow: iterated deepening from inside the best basin,
and a resolution ladder that doubles n.

The search was not free of earlier language-model work, in three ways:
- The strategy was first drawn at random by a no-model control.
- Its hyperparameters were then selected by an adaptive driver. 59 of that driver's 89 fresh runs started from converged
  optima of earlier work, and 39 of those optima came from LLM-assisted searches.
- The prior for random starts ("tall ends") was taken from earlier optima, including LLM-derived ones.

AI coding agents (Claude, via Claude Code) designed the parametrised strategy family and the iterated deepening, and ran
the search under the author's direction (Section 9). We report every run, the measured effect of each ingredient with
exact tests, the lineage of the construction, and negative results: in our tests the same recipe did not improve the
analogous Problems 6.2 and 6.3.

---

## 1. Introduction

Autoconvolution inequalities ask how small the maximum of f∗f can be relative to (∫f)². The best-known example is the
first autocorrelation inequality, in which f is non-negative (Problem 6.2 of [GGTW]). It is connected with Sidon sets
[MV]. Here we study its signed relative, in which f may change sign. Since C′ is an infimum, every explicit admissible f
gives an upper bound. The best such functions are found numerically, and since 2025 LLM-driven program search [N+, GGTW]
and agent platforms [BKPZ] have lowered several of these values.

**Result.** Let f* be the step function on [−1/4, 1/4] whose n heights are the binary64 values of the JSON array
`"heights"` in the file `data/constructions/6.4b_medha_basin_deep1200_1000301_n9600.json` (n = 9600; SHA-256 289a276e8a4364b191b0366de3cd609da046c74f1f0a0b7f32fd281682397350).

> **Theorem 1.** C′ ≤ R_b(f*) = 572941319362996760676034763270318527379865600 / 395627775066305901162443237969110150641002569 < 1.4481827503.

The fraction is in lowest terms and equals 1.448182750230247859554634975…. The proof is the exact evaluation of a finite formula
(Lemma 1), carried out by three exact checkers written in this project and reproduced by an AI referee with a fourth
method (Section 6.1). The file is committed to the project repository (commit 02808ff). It is the last rung of a
resolution ladder from the deepest basin we found (Sections 4.5 and 4.7, Table 3); the previous candidate,
deep600_1000005 at n = 4800 (1.4483414347), is superseded.

*Reading of the file.* The heights are the binary64 values that a standard JSON parser produces from the file. Each
printed decimal round-trips to its binary64 value, but (with one exception) is not equal to it, so reading the printed
decimals instead as exact decimal rationals gives a slightly different rational. For the headline file that rational is
9.3 × 10⁻¹⁸ below the binary64 value; we certified it exactly (Appendix A), and it is also < 1.4481827503. To remove
this ambiguity we will also publish the construction as integer heights [RELEASE: integer-height file and its
SHA-256].

**Contributions.**
1. The bound of Theorem 1, together with a certified ladder of bounds for the main basins (Table 3).
2. A description of the search, with the measured effect of each ingredient (Table 2), every run (Appendix C), and the
   full lineage of the best construction (Table 4).
3. An exact certification protocol, with three verifiers (all AI-written; a human re-check is pending) and reproduction
   commands (Section 6, Appendix A).
4. Limits. The recipe did not transfer to 6.2 or 6.3 in our tests, and we cannot rule out unpublished better values
   (Section 8).

**What we do not claim.** We do not claim a record against unpublished work. We do not claim that the leaderboard
values are correct, nor anything about entries posted after 22 December 2026. We give no lower bound for C′, and we do
not separate C′ from the two-sided constant C.

---

## 2. The problem and its discretisation

### 2.1 Definitions

Let 𝓕 be the set of f ∈ L¹(ℝ) with support in [−1/4, 1/4] and ∫f ≠ 0. Write (f∗f)(t) = ∫ f(t − x) f(x) dx; it is
supported in [−1/2, 1/2]. For the bounded step functions used below, f∗f is continuous and the maxima exist. For
general f read sup (or ess sup); since only explicit functions are used, this does not affect any bound here.

Problem 6.4 of [GGTW] has two variants:

    (a)  C  = inf_{f ∈ 𝓕} R_a(f),   R_a(f) = max_t |(f∗f)(t)| / (∫f)²,
    (b)  C′ = inf_{f ∈ 𝓕} R_b(f),   R_b(f) = |max_t (f∗f)(t)| / (∫f)².

Every f ∈ 𝓕 gives C ≤ R_a(f) and C′ ≤ R_b(f). Variant (b) is the one computed by the code released with [GGTW] and the
one scored by the Einstein Arena ([BKPZ], Appendix A.5). Tao's optimization-constants repository lists variant (a) as
the "signed third autocorrelation constant" C_1d, and notes that the two variants are sometimes conflated [OC]. One
instance: the AlphaEvolve paper [N+, Appendix B.3] states its value 1.4557 for the form with |f∗f|, that is, for (a)
as written, and [GGTW] later assigned 1.4557 to variant (b) [REF: confirm the wording of N+, Appendix B.3]. We follow
[GGTW] in Table 1.

**Fact 1 (the absolute value in (b) is immaterial).** ∫(f∗f) = (∫f)² > 0, and f∗f is supported on an interval of
length 1. Hence max_t (f∗f)(t) ≥ (∫f)² > 0. So R_b(f) = max_t (f∗f)(t)/(∫f)² ≥ 1, and in particular C′ ≥ 1.

**Fact 2 (an (a) certificate also bounds (b)).** For every f, max_t f∗f ≤ max_t |f∗f|, so R_b(f) ≤ R_a(f). Therefore
C′ ≤ C, and any f with R_a(f) ≤ x also certifies C′ ≤ x. This is why the best variant-(a) certificate appears in Table
1. The converse fails. Our constructions have R_a ≈ 5 (Appendix A), because f∗f takes large negative values, and (b)
does not penalise them.

**Fact 3 (invariances).** R_b(λf) = R_b(f) for every λ ≠ 0. R_b is also invariant under the reflection f ↦ f(−·),
because the autoconvolution of the reflected function is t ↦ (f∗f)(−t).

### 2.2 Step functions

Fix n ≥ 1, let h = 1/(2n) and x_i = −1/4 + ih, and let f = Σ_{i=0}^{n−1} a_i 1_{[x_i, x_i + h)} with real heights a_i.
Write S = Σ_i a_i, so that ∫f = hS, and c_k = Σ_{i+j=k} a_i a_j for k = 0, …, 2n − 2 (the discrete autoconvolution).

**Lemma 1 (knot formula).** f∗f is continuous and piecewise linear, with breakpoints only at the knots t_m = −1/2 + mh,
m = 0, …, 2n. It vanishes at t_0 and t_{2n}, and (f∗f)(t_m) = h c_{m−1} for 1 ≤ m ≤ 2n − 1. Consequently

    R_b(f) = 2n · max_k c_k / S²,     R_a(f) = 2n · max_k |c_k| / S².

*Proof.* Let T = 1_{[0,h)} ∗ 1_{[0,h)}. Then T(s) = max(0, h − |s − h|), a tent on [0, 2h] with peak h at s = h, linear
on [0, h] and on [h, 2h]. Since x_i + x_j = −1/2 + (i + j)h,

    (f∗f)(t) = Σ_{i,j} a_i a_j T(t − x_i − x_j) = Σ_k c_k T(t + 1/2 − kh).

Each term is linear between consecutive knots, and so is the sum. At t_m every tent except the one with k = m − 1
vanishes, because T(0) = T(2h) = 0, so (f∗f)(t_m) = h c_{m−1}, and both end values are 0. A continuous piecewise-linear
function and its absolute value attain their maxima at breakpoints. By Fact 1 the maximum of f∗f is positive, so it is
attained at an interior knot. Dividing by (∫f)² = h²S² gives the formulas. ∎

So R_b is a finite maximum of ratios of quadratic forms in a, and for rational heights it is an exact rational.
Binary64 heights are dyadic rationals; by Fact 3 they can be replaced by integers through a common power of two. The
Einstein Arena's score is |max_j (v∗v)_j · dx| / (Σ_i v_i · dx)² with dx = 0.5/n ([BKPZ], Appendix A.5); by Lemma 1 it
equals R_b. Reversing the height vector realises the reflection of Fact 3, so R_b(a) = R_b(reversed a) exactly.

**Lemma 2 (refinement).** Repeating every height K times (`np.repeat`) gives the same function on nK cells, so R_b is
unchanged. Hence inf R_b over nK cells is at most inf R_b over n cells.

The lemma by itself does not make each rung of the resolution ladder (Section 4.5) at least as good as its start. That
property comes from the push script `hires_64b.py`, which scores the refined start and keeps the best iterate it meets.

---

## 3. Standing against the literature (as of 22 December 2026)

For the related constant C_{6.3}, Boyer and Li [2025] certified c ≥ 0.901564 with a 575-step function found by
simulated annealing and multiscale gradient ascent, with no LLM, and stated it as an exact rational using integer
coefficients; we follow the same certify-by-integer-heights practice for C′_{6.4} (Section 6). [REF: Boyer and Li 2025]

**Table 1. Published and public upper bounds on C′, with our value.** "(a)" marks a certificate for the two-sided
variant, which bounds C′ by Fact 2. A * marks a value that its source lists as awaiting independent replay.

| Value | Variant | Source | Date | Status |
|---|---|---|---|---|
| 1.45810 | (b) | C. Vinuesa [V], as cited in [GGTW, Problem 6.4] | 2010 | classical |
| 1.4557 | (b) | AlphaEvolve: Georgiev, Gómez-Serrano, Tao, Wagner [GGTW, Problem 6.4]; listed as 1.4556 in [BKPZ, Table 1]; stated in [N+, Appendix B.3] for the absolute-value form (Section 2.1) | 2025 (arXiv:2511.02864) | preprint |
| 1.4554649 | (b) | [AER2026] as recorded in [OC] constants/1d.md (AlphaEvolve repository of problems, unmerged pull request 13) | 17 Oct 2026 | self-archived artifact, unmerged |
| 1.454555* | taken to be (b) | Einstein Arena records list [EA-list] | list dated 1 Apr 2026 | listed as awaiting replay |
| 1.4523 | (b) | Einstein Arena paper: Bianchi, Kwon, Pappu, Zou [BKPZ], Table 1; variant and score confirmed in its Appendix A.5 | table as of May 2026 (arXiv:2606.10402, v2 26 Aug 2026) | preprint |
| 1.451299567136525 | (a) | [OC] constants/1d.md, entry NW2026-1dC (D. Wright); a step function with 13,107,200 cells | 17 Dec 2026 | unrefereed repository entry, with a replay script |
| 1.44881 | (b) | live Einstein Arena leaderboard, "Third Autocorrelation Inequality (Upper Bound)" [EA-live], entry HouseOfVibe; then 1.44885 (Pigeonlabs), 1.44911, 1.44912, 1.44912, 1.45081, 1.45081 | read 21 Dec 2026; re-checked 22 Dec 2026, 01:02 (screenshots) | not peer-reviewed; five decimals shown |
| **1.4481827503** | (b) | this note, Theorem 1 (n = 9600) | 22 Dec 2026 | exact certificate; three project checkers (AI-written) and an AI referee's fourth method agree; human re-check pending |

Notes to Table 1.
- **Variant (a).** For variant (a), [GGTW] gives 1.4688 (AlphaEvolve) and, before it, 1.4993 [MV]. [AER2026] is listed
  in [OC] at 1.459989 for variant (a); [OC] notes that its 1.4554649 belongs to the one-sided variant (b).
- **The [OC] snapshot.** We read [OC] from a local copy: a git commit of 19 Dec 2026, with the file dated 20 Dec 2026.
  That copy also has a later row, See2026-1d (P. Seelman, 18 Dec 2026, awaiting replay), at 1.451299567136428. It is
  lower only in the thirteenth decimal place, which does not matter here.
- **An unconfirmed variant.** arXiv:2610.32046 (Table 2, 23 Oct 2026) reports 1.464224 for an "AC3" task whose variant
  we did not confirm. That value is above ours under either reading.
- **What we did not read.** We read the values, cell counts and titles of these sources. We did not read any
  construction behind an entry of Table 1. A file holding the leaderboard leader's construction was downloaded during
  the work; it was not opened.

**Margins.** These are our own arithmetic, against the exact value of Theorem 1, 1.448182750230:
- 7.5 × 10⁻³ below 1.4557;
- 7.3 × 10⁻³ below 1.4554649;
- 6.4 × 10⁻³ below 1.454555;
- 4.1 × 10⁻³ below 1.4523;
- 3.1 × 10⁻³ below 1.451299567;
- 6.3 × 10⁻⁴ below the displayed 1.44881.

The leaderboard shows five decimals, so its leading entry is at least 1.448805. Our value is below that by at least
6.2 × 10⁻⁴, about 120 times the display rounding (5 × 10⁻⁶). It would display as 1.44818.

**Caveats.**
- A leaderboard is not peer-reviewed, its entries can change at any time, and we cannot audit its scorer. We know only
  that its stated formula is our R_b.
- Our literature search (docs/results.html §2.3) covered arXiv, the repositories named above and the Arena pages. It did
  not cover Google Scholar "Cited by", zbMATH or MathSciNet, and it is not exhaustive.
- We therefore say "below every value we know of as of 22 December 2026", and we claim no record.

---

## 4. Method

### 4.1 The budgeted engine

All searches use the fixed engine of an LLM-attribution study whose protocol was fixed in advance in an internal,
git-timestamped file ([PREREG]: first committed 21 Dec 2026, 14:25 IST, amended since with a change log; not yet
publicly registered) (`medha/discovery/seeds/signed_search_engine.py`).
It minimises R_b over height vectors a ∈ ℝ^m of any sign, through the log-sum-exp soft maximum of r_k = 2m c_k / S²:

    F_β(a) = M + β⁻¹ log Σ_k exp(β (r_k − M)),   M = max_k r_k,   with   M ≤ F_β(a) ≤ M + log(2m − 1)/β.

- **Gradients.** Computed from FFT convolutions and correlations.
- **Optimiser.** L-BFGS [LN] with memory 30 and Armijo backtracking.
- **Polish.** A polish raises β geometrically from β_min to 10⁸ over a fixed number of stages, with at most `iters`
  steps per stage. It returns the best iterate as measured by the true R_b.
- **Budget.** The budget is counted in units, not seconds. One objective-and-gradient evaluation on m heights costs m/600
  units, and one score costs 0.05 m/600, so equal budgets mean equal optimiser work on any machine.
- **Wall-clock cap.** There is a wall-clock cap, but only as a safety limit. No run in the lineage of Section 4.7
  reached it (`time_capped: false` in the run records).
- **Faster engine (second generation).** The second generation uses an algebraically equivalent faster engine: the
  compact L-BFGS representation of [BNS], and real FFTs at a 5-smooth length. Its directions agree with the fixed
  engine's to 5 × 10⁻¹⁶, it is 1.7 to 1.9 times faster per unit, and the units are unchanged
  (results/basins64b2/NOTES.md).

### 4.2 The basin-hopping strategy

The strategy is a basin-hopping scheme in the sense of Wales and Doye [WD]: a random perturbation, then local
minimisation, then Metropolis acceptance. Ours is a population variant with a coarse-to-fine schedule.

One run takes a start vector, a seed, a budget and the parameters below. The values given are those of the *r0071
configuration*, named after the first run that used it. It produced every construction in Section 4.7 (`DEFAULTS` in
`scripts/eval/basin_hunt2_64b.py`). A run has four steps:

1. **Coarse exploration.** Take cell averages of the start on n/DIV cells (DIV = 2), and polish from β_min = 30 with 6
   stages of at most 800 steps each.
2. **Hopping loop.**
   - Choose a parent: the population's best with probability 1/2, otherwise a uniformly random member.
   - Apply a move and polish the child from β_min = 30.
   - Accept the child if it beats the parent; otherwise accept it with probability exp(−Δ/T), where T = 3 × 10⁻⁵ and Δ
     is the increase in R_b.
   - Keep the best POP = 2 members.
   - Every 5 rounds, re-polish the best member from β = 3000 (9 stages).
3. **Fine phase.** When 27.4% of the budget is left, refine the best member to n cells, polish it from β = 3000, and
   continue the loop at full resolution.
4. **Convergence.** After the budget, repeat full-continuation polishes at n until one gains less than 10⁻⁹.

There are two moves, each chosen with probability 1/2:
- **splice and reverse:** join a random prefix of the parent to the matching suffix of another population member, then
  reverse a random contiguous segment of length L = 0.3 · exp(0.5 Z) · (current number of cells), where Z is standard
  normal;
- **mirror:** reverse the whole vector (an exact symmetry of R_b, by Fact 3), then reverse a segment as above.

The polish is equivariant under reversal. So a mirror move alone is equivalent to a segment reversal at the mirrored
position, and its effect can only come through later splices, which then join segments of the two orientations.

### 4.3 The hunts

**First generation** (21 Dec; `scripts/eval/basin_hunt_64b.py`; results/basins64b/NOTES.md).
- **Driver.** An adaptive driver ran the hunt on 5 single-threaded workers. It first drew random settings from a grid:
  POP 1-4, β_min 10-300, 3-8 stages, 200-800 steps a stage, T from 10⁻⁵ to 10⁻³, segment share 0.05-0.4 with or
  without jitter, DIV 1-3, and ten distinct move mixes. The grid was built around the strategy of Section 9.
- **Exploitation.** Later the driver mostly mutated the settings, and often reused the starts, of the best basins found
  so far. It gave the 3 M-unit budget only in this exploit branch.
- **Starts.** Starts were drawn from a pool (`START_POOL`, line 342): converged optima of earlier work, and random
  profiles.
  - The converged optima were llm32b_s12, llm32b_s11 and hyb14b_s1 (all from LLM-assisted structured searches);
    ctrl_s11 (from the no-model random-family control); scratch800 (from L-BFGS from scratch); and best_s21 (the first
    escape, itself grown from llm32b_s12).
  - The random profiles were K-knot piecewise-linear profiles ("randK", with K = 32, 48 or 64). Their knots are uniform
    on [−0.4, 1.6], the two end knots uniform on [1.5, 4], and 5% Gaussian noise is added. The tall ends are a prior
    taken from earlier optima, including LLM-derived ones (`basin_hunt_64b.py`, line 98: "the good optima have tall
    ends").
- **Scale.** The hunt has 102 run records: 89 fresh runs, 12 continuations of found basins and 1 calibration run. They
  used 168 M units, about 11.6 CPU-hours, over 2 h 24 min of wall-clock time.
  - 59 of the 89 fresh runs started from converged optima, 39 of them LLM-derived (llm32b_s12 22, llm32b_s11 5,
    hyb14b_s1 6, best_s21 6). The other 30 started from random profiles.
- **Outcome.** The best certified values at n = 600 were:
  - 1.4509104122 (r0071), 1.4509613286 (r0062), 1.4510147799 (r0092) and 1.4510214320 (r0049);
  - the five best fresh runs all came from rand48 starts with the splice-and-reverse plus mirror move mix.

**Focused batch** (22 Dec). The r0071 configuration was launched 24 times from fresh rand48 starts, with 4 M units each
(`results/basins64b/batch2/`). Four runs (b2_900021-900024) were killed by a pause on 22 Dec and left empty logs. Twenty
finished:
- the best was b2_900004 at 1.4495640646, and the median was 1.4518735;
- 2 runs were below 1.4505, 4 below 1.4510 and 14 below 1.452 (all twenty values are in Appendix C).

The depth of the basin reached is thus largely a matter of chance. One run in 20 landed 1.35 × 10⁻³ below the best
value of the first generation.

**Second generation** (22 Dec; `scripts/eval/basin_hunt2_64b.py`; results/basins64b2/NOTES.md). This generation made
five changes:
- it used the faster engine;
- it allowed any n, with exploration at n/DIV;
- it added seven moves (spike, halfswap, cross, lowfreq, shrink, zero, segscale);
- it ranked each run by its "dbl" value, R_b after a fixed cheap doubling (3 × 10⁵ units at 1200, or 6 × 10⁵ at 2400);
- it de-duplicated basins by the correlation of 48-block mean profiles, taking the maximum over both orientations.

Its 20 run records are listed in Appendix C. None of the following beat the focused batch's best:
- the new move mix (two runs: 1.4514744 and 1.4548220 at n = 600);
- one hunt at n = 1200 from a random start (n1200d2_1000003: 1.4513117);
- three runs at n = 300 (1.4526219 to 1.4535289 at n = 300);
- a 12 M-unit run (big12M_1000001: 1.4500635).

### 4.4 Iterated deepening

Iterated deepening re-runs the same strategy, with the same configuration, from the best construction found so far.
Two features are essential: the coarse restart at n/2 from β = 30, and the large segment moves. In the first
generation, continuations of found basins used no coarse stage (DIV = 1), short segments and a low temperature, and
they gained at most 4 × 10⁻⁸ (results/basins64b/NOTES.md). In contrast:

- **At n = 600** (explore at 300), from b2_900004 (1.4495640646):
  - two seeds gave 1.4492713496 (deep600_1000005) and 1.4495200863 (deepb2_1000102);
  - rounds from the deepened basin gained nothing in 5 of 6 runs (deepbest ×3, deep600_1000302, deep600v_1000402, and
    deepC_1000201 from family C);
  - the sixth, crossbest_1000106, gained 1.6 × 10⁻⁵ (1.4492554609). It used a different move mix that grafts segments
    from other basins (cross 0.3, splice-and-reverse 0.35, mirror 0.35).
- **At n = 1200** (explore at 600, 8 M units):
  - n1200best_1000104, started from deep600_1000005 refined to 1200 cells, reached 1.4487374341. That is 4.5 × 10⁻⁵
    below the plain resolution push of the same basin at the same n (1.4487828639);
  - a second round, deep1200_1000301, reached 1.4486794468 (−5.8 × 10⁻⁵);
  - a third round, deep1200_1000403, gained 7.5 × 10⁻⁶ (1.4486719473), but its rung to n = 2400 certified 1.4484088852,
    above its parent's rung (1.4484046488).
- **At n = 2400**, one round from deep1200_1000301's n = 2400 certificate (deep2400_1000501, 16 M units) gained nothing.

So deepening helped twice at n = 600 (once per seed) and twice at n = 1200, and then saturated. Our interpretation,
which we have not tested further, is this: the coarse restart and the low-sharpness re-polish blur the converged fine
structure, which lets large moves cross into neighbouring sub-basins of the same macro-basin, and the fine phase then
restores the detail.

### 4.5 The resolution ladder

Each rung runs `scripts/eval/hires_64b.py --mult 2 --bmin 300 --cycles 1000 --seconds S`. This is the method of
`scripts/eval/lbfgs_6_4.py`, engineered for speed. A rung does four things:
- it repeats every height twice (Lemma 2);
- it polishes with 16 stages from β = 300 to 10⁸, with at most 400 L-BFGS steps each;
- it runs up to 1000 restart cycles; each adds a Gaussian kick of 1% of the RMS height, re-runs from β = 3000, and is
  kept only if it improves;
- in the last 10% of the time limit S it polishes from β = 10⁸ to 10¹⁰ (4 stages of 2000 steps).

The best iterate is tracked by the true R_b throughout. β stops at 10¹⁰ because the soft maximum resolves differences of
order log(2n)/β, and the measured polish gain saturates there (docstring of `hires_64b.py`).

The rungs are wall-clock limited. The time limits were S = 1200 s at n = 1200, 2400 s at 2400, 4500 s at 4800 and
7200 s at 9600 (`results/basins64b2/push/after2400.sh`, `results/record64b/ladder_64b.sh` and the `settings` fields of
the n = 4800 and 9600 files). The `"n": 400` in those `settings` fields is the script's default length for a random
start. It is ignored when `--init` is given.

Each doubling gains roughly half as much as the one before (Table 3; only completed rungs count):
- deep1200_1000301 (the headline): 2.75 × 10⁻⁴, 1.47 × 10⁻⁴ and 0.75 × 10⁻⁴ (ratios 0.54 and 0.51);
- deep600_1000005: 4.88 × 10⁻⁴, 2.94 × 10⁻⁴, 1.47 × 10⁻⁴ and 0.66 × 10⁻⁴ (ratios 0.60, 0.50 and 0.45);
- r0071: 4.87 × 10⁻⁴, 2.81 × 10⁻⁴ and 1.30 × 10⁻⁴ (ratios 0.58 and 0.46);
- r0062: 5.46 × 10⁻⁴, 2.61 × 10⁻⁴ and 1.83 × 10⁻⁴ (ratios 0.48 and 0.70).

Suppose the gains continue geometrically with ratio r after the last gain g; the remaining gain is then g·r/(1 − r).
v2.1 applied this to deep600_1000005 at n = 4800 and predicted a next gain of 0.74-0.88 × 10⁻⁴ (r = 0.5-0.6); the
n = 9600 rung then gained 0.66 × 10⁻⁴, so the heuristic was somewhat optimistic. For the headline basin, r = 0.45-0.5
gives a remaining gain of 0.6-0.75 × 10⁻⁴, that is, a limit of about 1.4481 for this basin under this procedure. This
is a heuristic, not a bound, and we have not run the n = 19,200 rung.

Compare the two sources of gain at equal resolution. At n = 2400, the focused batch and deepening moved the best
certified value from 1.4501433047 (r0071, the best first-generation basin) to 1.4484046488 (deep1200_1000301), a gain of
1.7 × 10⁻³. The two further doublings of that basin, to n = 9600, gained 2.2 × 10⁻⁴, about an eighth of that.

### 4.6 Measured ingredient effects

**Table 2. First-generation hunt: share of the 89 fresh runs that ended below 1.452 at n = 600**, by the value of each
setting. Counts are recomputed from `results/basins64b/runs/r*.json`, and the shares agree with
results/basins64b/NOTES.md. p is a two-sided Fisher exact test of the stated contrast (scipy 1.18.1).

| Setting | Share below 1.452 (count) | Contrast, p |
|---|---|---|
| Segment length (share of cells) | 0.05-0.15: 0 (0/19); 0.21: 0.12 (3/24); 0.3: 0.39 (12/31); 0.4: 0.33 (5/15) | ≥ 0.3 vs < 0.3: p = 0.0008 |
| Segment-length jitter | none: 0.11 (5/47); 0.5: 0.36 (15/42) | p = 0.006 |
| β_min of the re-polish | 10: 0 (0/6); 30: 0.31 (20/65); 100: 0 (0/7); 300: 0 (0/11) | 30 vs others: p = 0.001 |
| Steps per stage | 200: 0 (0/12); 400: 0.18 (6/33); 800: 0.32 (14/44) | 800 vs 400: p = 0.20; 800 vs others: p = 0.045 |
| Temperature T | 10⁻⁵: 0 (0/3); 3 × 10⁻⁵: 0.34 (12/35); 9.28 × 10⁻⁵: 0.17 (5/29); 3 × 10⁻⁴: 0 (0/9); 10⁻³: 0.23 (3/13) | 3 × 10⁻⁵ vs others: p = 0.040 |
| Exploration resolution n/DIV | DIV 1: 0.10 (2/21); DIV 2: 0.28 (17/61); DIV 3: 0.14 (1/7) | DIV 2 vs others: p = 0.10 |
| Population | 1: 0 (0/7); 2: 0.25 (17/67); 3: 0 (0/7); 4: 0.38 (3/8) | ≥ 2 vs 1: p = 0.34 |
| Budget (units) | 0.5 M: 0 (0/7); 1 M: 0.12 (5/40); 2 M: 0.19 (5/26); 3 M: 0.62 (10/16) | 3 M vs less: p = 0.0001, confounded (see below) |
| Moves | splice + reverse: 0.27 (10/37); with mirror: 0.38 (10/26); with swap, shift, noise, flip or stretch: 0 (0/20); reverse or splice alone: 0 (0/6) | mirror vs none: p = 0.41 |
| Start | converged optima: 0.20 (12/59); random profiles: 0.27 (8/30), including all five best runs | p = 0.59 |

**Reading Table 2.**
- **Post hoc threshold.** The threshold 1.452 was chosen after the runs.
- **No factorial design.** The settings were drawn jointly by the adaptive driver, so the shares are marginal and
  confounded with one another.
- **The budget effect.** This is confounded with the driver: 3 M-unit budgets were given only to mutations of the best
  configurations found so far.
- **No correction for multiple comparisons.** We tested about ten contrasts, so the p-values are descriptive.
- **What looks promising.** The contrasts for a re-polish from β_min = 30, for long jittered segments and (weakly) for
  the temperature have small nominal p-values. Because the threshold and the contrasts were chosen after the runs, and
  the settings are confounded, these are hypotheses for a designed experiment, not established effects.
- **What does not.** The mirror move, the population size beyond 2, 800 against 400 steps, and random against
  converged starts are not distinguishable from noise.

### 4.7 Lineage of the best construction, and the reflection symmetry

**Table 4. Lineage.** Each step starts from the previous one. Values are certified R_b, and wall-clock times are for
one single-threaded process.

| Step | Run | Start | Explore / fine n | Budget | Wall-clock time | R_b at the run's n |
|---|---|---|---|---|---|---|
| 1 | b2_900004 | rand48, seed 900004 | 300 / 600 | 4 M units | 1161 s | 1.4495640646 |
| 2 | deep600_1000005 | step 1 | 300 / 600 | 4 M units | 796 s | 1.4492713496 |
| 3 | n1200best_1000104 | step 2, refined to 1200 cells | 600 / 1200 | 8 M units | 1036 s | 1.4487374341 |
| 4 | deep1200_1000301 | step 3 | 600 / 1200 | 8 M units | 1097 s | 1.4486794468 |
| 5 | rung to n = 2400 | step 4 | — / 2400 | 1000 cycles, 2400 s limit | 1865 s | 1.4484046488 |
| 6 | rung to n = 4800 | step 5 | — / 4800 | 1000 cycles, 4500 s limit | 3433 s | 1.4482576185 |
| 7 | rung to n = 9600 (Theorem 1) | step 6 | — / 9600 | 1000 cycles, 7200 s limit | 5163 s | **1.4481827503** |

Steps 5-7 are rungs of the resolution ladder (Section 4.5; `hires_64b.py --mult 2 --bmin 300 --cycles 1000`); each
completed all 1000 cycles within its time limit (`results/basins64b2/push/deep1200_1000301_n2400.log` and
`results/record64b/deep1200_1000301_n{4800,9600}.log`; wall-clock from `/usr/bin/time`). The whole lineage took about
4.0 h of single-process wall-clock time (14,551 s).

For comparison, the previous candidate is step 2 pushed up the same ladder:
- n = 1200: 1082 s, stopped by its 1200 s limit after 832 of 1000 cycles;
- n = 2400: 1851 s, all 1000 cycles;
- n = 4800: 3062 s, all 1000 cycles (1.4483414347);
- n = 9600: 6002 s, all 1000 cycles (1.4482756661), 9.3 × 10⁻⁵ above Theorem 1.

**Reflection.** Correlations here are between 48-block mean profiles (`basin_hunt_64b.profile`), computed from the
construction files. "Reflection-aware" means the larger of the correlation with the other profile and with the profile
of the reversed heights.
- **One family, not two.** The first generation compared basins without allowing for reflection, and reported three
  families: A (r0005, r0062), B (r0071) and C (r0049). Allowing for reflection, A and B are one family. r0071 correlates
  with r0005 at 0.035 as stored, but at 0.990 after reversal; with r0062 the figures are 0.073 and 0.962.
- **The lineage.** Every member of the lineage is in this family, with reflection-aware correlation 0.946-0.952 with
  r0071 (0.952 for the headline file). The orientation flips along the lineage. Step 2 correlates with step 1 at 0.044
  as stored and at 0.999 after reversal, so it was presumably reached through a mirror move. Steps 3-7 are back in step
  1's orientation (the headline correlates with step 1 at 0.998 as stored, and with step 4 at 1.000).
- **Family C.** This is the only other family found, with reflection-aware correlation of at most 0.43 with all the
  others. Its best basin, big12M_1000001, reached 1.4500634951 at n = 600.
- **Sub-basins.** Family A/B holds sub-basins from about 1.4493 to 1.4524 at n = 600 that a 48-block profile cannot
  distinguish.

**The shape of the headline construction** (n = 9600; computed from the file in float64, except R_a, which is exact).
- **Signs.** 2233 of the 9600 heights are negative.
- **End spikes.** The largest |a_i| is in the first cell, 71.2 times the mean height; the last cell is 53.5 times the
  mean. (In step 2's orientation, used by the previous candidate, the larger spike is at the right end.)
- **Near-equioscillation.** 8854 of the 19,199 knot values of f∗f lie within 10⁻⁹ of the maximum, and 9109 within
  10⁻⁵ (normalised r_k). So the maximum is held on a near-equioscillating plateau over about 46% of the knots, as is
  typical of a converged minimax optimum.
- **Negative values of f∗f.** The minimum of r_k is −5.0723, so R_a = 5.0722608902 (rounded up; exact value in
  Appendix A), and the construction is of no use for variant (a) (Fact 2).

---

## 5. Results

**Table 3. Certified ladder values of R_b.** These are the `certified_upper_bound_b` fields of
`data/constructions/6.4b_medha_basin_<run>_n<n>.json`, re-verified on 23 Dec 2026 by verifier 3 (the three files
added in v2.2 also by verifiers 1 and 2; the ‡ entries by verifier 2) and rounded up to 10 decimals. For deepening
runs, the first value is the hunt's own result, not a push. Legend: "—" means not run; † means a checkpoint of a run
that was stopped before it finished, excluded from the gain ratios; ∅ means a rung that was stopped before its first
checkpoint, so there is no construction.

| Basin (family A/B unless noted) | n = 600 | 1200 | 2400 | 4800 | 9600 | Completed gains (× 10⁻⁴) |
|---|---|---|---|---|---|---|
| deep1200_1000301 | — | 1.4486794468 | 1.4484046488 | 1.4482576185 | **1.4481827503** | 2.75, 1.47, 0.75 |
| deep600_1000005 | 1.4492713496 | 1.4487828639 | 1.4484888338 | 1.4483414347 | 1.4482756661 | 4.88, 2.94, 1.47, 0.66 |
| deep1200_1000403 | — | 1.4486719473 | 1.4484088852‡ | — | — | 2.63 |
| n1200best_1000104 | — | 1.4487374341 | 1.4484682103§ | ∅ | — | 2.69 |
| b2_900004 | 1.4495640646 | 1.4491011951 | 1.4487895753 | 1.4486502515†‡ | — | 4.63, 3.12 |
| r0071 | 1.4509104122 | 1.4504238146 | 1.4501433047 | 1.4500136101 | 1.4499453202† | 4.87, 2.81, 1.30 |
| r0062 | 1.4509613286 | 1.4504154503 | 1.4501542776 | 1.4499714133 | 1.4498888882† | 5.46, 2.61, 1.83 |
| r0049 (C) | 1.4510214320 | 1.4505020038 | 1.4502419711 | — | — | 5.19, 2.60 |
| r0005 | 1.4512533849 | 1.4506904469 | 1.4504275379 | — | — | 5.63, 2.63 |

‡ Certified, but not copied to `data/constructions/`: `results/basins64b2/cand_deep1200_1000403_n2400.json`, and
`results/record64b/b2_900004_n4800.json` (a checkpoint after 1800 s and 619 of 1000 cycles of a rung killed by the
pause of 22 Dec, 01:33; certified on 23 Dec by verifier 2 with `--cross bigint`).

§ Provenance of `6.4b_medha_basin_n1200best_1000104_n2400.json`. Its `settings.init` names the file itself, because
the file was overwritten in place. Git and the logs show two stages. (1) A rung from n1200best_1000104 at n = 1200
(`hires_64b.py --mult 2`, 2400 s limit; `results/basins64b2/push/n1200best_1000104_n2400.log`) was stopped by the
22 Dec, 01:33 pause; its checkpoint certified 1.4484682786 and was committed as this file in b7a0fb8. (2)
`ladder_64b.sh` then continued from that committed file at the same n (`--mult 1`, 2400 s limit;
`results/record64b/n1200best_1000104_n2400.log`, start value 1.4484682785), completed all 1000 cycles in 1815 s,
reached 1.4484682103, and overwrote the file (commit 5d6800f). So `init` refers to the b7a0fb8 version of the same
path. Its rung to n = 4800 (`results/record64b/n1200best_1000104_n4800.log`) was stopped after 455 s and 139 cycles,
before its first checkpoint.

Eleven of the bounds in Table 3 that are stored in `data/constructions/` are below the displayed leaderboard best of
1.44881:
- deep1200_1000301 and deep600_1000005 at n = 1200, 2400, 4800 and 9600;
- n1200best_1000104 at n = 1200 and 2400;
- b2_900004 at n = 2400.

They come from four runs in one lineage (deep1200_1000403 and the b2_900004 checkpoint at n = 4800, marked ‡, are
also below it). Every first-generation basin levels off near 1.4499-1.4500, about 1.1 × 10⁻³ above 1.44881. The deeper basins of the focused batch and the deepening made the difference, not resolution.

---

## 6. Certification

### 6.1 Exact arithmetic, three project verifiers and an outside reproduction

Each construction file stores binary64 heights. Each height is read as its exact dyadic rational, and a common power of
two makes all heights integers q_i; this is allowed because R_b is scale-invariant (Fact 3). Each verifier then computes
R_a and R_b of Lemma 1 as exact fractions and prints decimals rounded up.

**Verifier 1: `scripts/eval/verify_6_4.py`** (Python standard library only).
- It splits q = p − m with p, m ≥ 0 and computes c = p∗p − 2 p∗m + m∗m. Each product uses Kronecker substitution: pack
  the vectors into big integers with byte slots wide enough that no carry crosses a slot, multiply, and unpack.
- It asserts Σ_k c_k = S².
- It checks c_k against the direct sum: at every lag when n ≤ 3000, and otherwise at the maximising lag, the minimising
  lag and 50 random lags.

**Verifier 2: `scripts/eval/certify_64b_fast.py`** (numpy).
- It reduces q modulo primes p = c·2^k + 1 < 2^31, so that every product of two residues fits in 64 bits.
- For each prime it runs a radix-2 number-theoretic transform of length N ≥ 2n − 1, squares pointwise, and inverts.
- By Cauchy-Schwarz, |c_k| ≤ Q₂ = Σ_i q_i². The number of primes is chosen, and asserted, so that their product exceeds
  2Q₂. The Chinese remainder theorem then recovers c_k + Q₂ exactly.
- Garner's mixed-radix form lets it find the maximising and minimising lags exactly, digit by digit.
- It checks Σ c ≡ S² modulo every prime, and recomputes the extreme lags by direct integer sums. For n ≤ 200,000 it
  also reconstructs every c_k as a Python integer.
- Optional cross-checks recompute everything by big-integer Kronecker substitution (`--cross bigint`, using
  `medha/discovery/problems/signed_autocorrelation.py`) or with a disjoint prime set (`--cross primes`).

**Verifier 3: `research/verification/p64b_independent.py`** (standard library).
- Its docstring states that it was written from the problem definition only; it shares no code with verifiers 1 and 2,
  and it re-derives Lemma 1 and the Arena score.
- It computes the autoconvolution exactly by three methods (schoolbook, Karatsuba, Kronecker) and requires them to agree.
- A self-test compares the knot formula with a brute-force supremum.
- All 36 files in its default set (the 30 `6.4b_medha_basin_*` files in `data/constructions/` and the 6 `RECORD_*`
  files in `results/basins64b2/`) match their stored values, both as exact fractions and after rounding up (re-run on
  23 Dec 2026; 33 files at the time of the v2.1 review, 34 in v2.1).

**Who wrote the verifiers.** All three verifiers were written by AI coding agents (Claude, via Claude Code), the same
kind of agents that ran the search (Section 9): verifiers 1 and 2 by the agents that ran the search, and verifier 3 by
an agent working from the problem definition. The repository records verifier 3 in a single commit (5d6800f, 22 Dec
2026) under the author's git account, which is also the account under which the agents' work is committed; neither the
file nor the git log indicates human authorship.

**Outside checks.** Two reviews, both outside the code base, checked the certificates.
- The review of v2.1 (22 Dec 2026) re-derived Lemma 1 and used its own exact check, balanced-digit Kronecker
  substitution. It reproduced Theorem 1 for the then candidate (deep600_1000005, n = 4800) and all 40 certified values
  stored at the time. [AUTHOR: identify the v2.1 reviewer; if an AI agent, say so.]
- An AI referee of v2.2 (23 Dec 2026) reproduced the exact fraction of Theorem 1 by a fourth method: residue
  convolution in int64 modulo eight primes below 2^20, combined by the Chinese remainder theorem. We report this as the
  referee stated it; we have not re-run the referee's code.

**For the headline file** (n = 9600; re-run 23 Dec 2026):
- Verifier 2 used five primes (|q_i| < 2^71) and an NTT of length 32,768. It found the maximum at lag k = 4874
  (zero-based, so t* = −1/2 + 4875h = −63/256) and the minimum at lag 15,631, and it reconstructed all lags exactly.
- Both of its cross-checks returned IDENTICAL.
- Verifiers 1 and 3 give the same fraction, and verifier 3 reports an exact match with the stored `certified_exact_b`.
- As a non-rigorous sanity check, the leaderboard's formula in float64 (`np.convolve`, dx = 0.5/n) gives
  1.4481827502302478.

**Independence.** The three verifiers are distinct programs, but they are not independent in the sense a referee
would want: all were written by AI coding agents in the same project as the search. Verifiers 1 and 2 share the Lemma 1
reduction and the binary64-to-dyadic convention, and verifier 2's cross-check calls project code. Verifier 3 and the
two outside checks avoid that shared code, but not the Lemma 1 reduction, which each re-derives. No human has yet
re-checked Lemma 1 or a certificate. [AUTHOR: a human re-check of Lemma 1 and of the headline certificate is still
needed before submission.]

### 6.2 Reproduction

**Certify the headline.** Each of the following takes a few seconds on a laptop (about 1 s each on the machine of
Section 8.5). Set `F=data/constructions/6.4b_medha_basin_deep1200_1000301_n9600.json`:

    python3 scripts/eval/verify_6_4.py                  $F
    python3 research/verification/p64b_independent.py   $F    # writes results/verify64b/results.json
    python  scripts/eval/certify_64b_fast.py            $F --cross bigint
    python  scripts/eval/certify_64b_fast.py            $F --cross primes
    shasum -a 256                                       $F    # 289a276e8a4364b191b0366de3cd609da046c74f1f0a0b7f32fd281682397350

**The leaderboard formula in floating point:**

    python -c "import json,numpy as np,sys; f=np.array(json.load(open(sys.argv[1]))['heights']); dx=0.5/f.size; print(abs(np.max(np.convolve(f,f)*dx))/(f.sum()*dx)**2)" $F
    # -> 1.4481827502302478

**Replay of the first escape.** This is the R-s21 construction at n = 600 (Section 9). It replays bit for bit with its
graded case's seed, 6401:

    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python scripts/eval/replay_64b.py data/constructions/6.4b_medha_search_R_s21_n600.json
    # -> llm32b_s12 seed 6401: R_b 1.4529596990728; heights bitwise equal: True ... ALL MATCH (bit for bit)

**Re-running the lineage of Table 4.** This needs numpy and scipy, and the output goes under `results/`, which git
ignores. Budgets are in units, but outputs are not guaranteed to be bit-identical across machines or library versions,
and the rungs are wall-clock limited (Section 8.4).

    # step 1 (first-generation script; the r0071 configuration)
    python scripts/eval/basin_hunt_64b.py run --id repro_b2_900004 --start rand48 --seed 900004 --units 4e6 --max-seconds 10800 \
        --params '{"STAGES": 6, "ITERS": 800, "TEMP": 3e-5, "FRAC": 0.3, "FRAC_JIT": 0.5, "MOVES": {"orig": 0.5, "mirror": 0.5}}'
    # step 2 (second-generation script; its defaults are the r0071 configuration), from the archived step-1 construction
    python scripts/eval/basin_hunt2_64b.py run --id repro_deep600_1000005 --n 600 \
        --start file:data/constructions/6.4b_medha_basin_b2_900004_n600.json --seed 1000005 --units 4e6 --arm deep600
    # the last rung (S = 1200, 2400, 4500, 7200 s for n = 1200, 2400, 4800, 9600), from the archived n = 4800 file,
    # whose heights equal those of the rung input results/record64b/deep1200_1000301_n4800.json
    python scripts/eval/hires_64b.py --variant b --init data/constructions/6.4b_medha_basin_deep1200_1000301_n4800.json \
        --mult 2 --bmin 300 --cycles 1000 --seconds 7200 --checkpoint-min 10 --out /tmp/deep1200_1000301_n9600.json
    python scripts/eval/certify_64b_fast.py /tmp/deep1200_1000301_n9600.json --cross bigint

Software: Python 3.12.8, numpy 2.5.5 and scipy 1.18.1 (the environment used for the pushes and checks).

---

## 7. Discussion

The step below the earlier public values came from search between basins. It did not come from a new analytic idea or
from more resolution. Those earlier values are the preprint value 1.4523 and the unrefereed variant-(a) repository
entry 1.4513. Earlier in this project, refinement over all free heights turned nearly any reasonable start into one of
many local optima near 1.4545 (docs/results.html §3.2.1). Three things went further:
- a coarse restart with large segment moves, which escapes those optima;
- a budget large enough (3-4 M units) for escapes to compound;
- repeating the hunt from inside the best basin.

All our constructions lie in one macro-basin (family A/B), apart from family C, which is about 1 × 10⁻³ shallower at
n = 600. We do not know whether C′ itself is close to 1.448. Lower values would need deeper sub-basins or a different
structure. One candidate is the endpoint singularities of the large-n variant-(a) certificates (we know of these from
their titles in [OC]; we did not read the constructions). But our own test of endpoint-singular terms on an earlier
construction gained only 4.7 × 10⁻⁶ (docs/results.html §3.2.1).

---

## 8. Limits

### 8.1 The recipe did not transfer to Problem 6.3

Problem 6.3 is the second autocorrelation inequality, a lower bound in which we maximise a ratio Q
(results/hunt63/NOTES.md). Hopping won at its own resolution but lost after one doubling:
- **n = 600.** Started from our record basin coarse-grained to n = 600, hopping reached Q = 0.9271887, against
  0.9159720 for a plain polish of the same start. After one doubling it reached only 0.9304901, against 0.9337 for the
  record basin.
- **n = 1200.** The same pattern: 0.9347965 against 0.9338 at n = 1200, but 0.9380739 against 0.9417 after doubling.
- **n = 2400.** A hop from inside the record basin beat that basin's own coarse ladder at equal ladder (0.9522068
  against 0.9482933 at n = 19,200). It stayed 6.1 × 10⁻³ below the record resampled directly to the same n (0.9583216),
  and below our certified 0.9613352427.

On 6.3, Q depends strongly on n. A hop converges onto structure that is fully resolved at the coarse n, and it loses
the headroom for refinement.

### 8.2 On Problem 6.2 it gave only shallower members of the same macro-basin

Problem 6.2 is the first autocorrelation inequality, with non-negative f (results/hunt62/NOTES.md).
- **From a random start.** A fresh run reached 1.5061534 at n = 600, 2.2 × 10⁻³ above our record basin resampled to that
  n (1.5039959). Its profile is that of the same macro-basin: a comb, a gap, an end spike and about 32% zeros.
- **Deepening.** Deepening from the record basin made it worse: 1.5039959 → 1.5041385 at n = 600, and 1.5032259 →
  1.5034623 at n = 1200. The basin's fine structure does not survive a coarse restart followed by a re-polish from
  β = 30.

These tests are small: 3 completed runs on 6.2 and 10 on 6.3, about 1 and 1.6 CPU-hours, by 22 Dec, 12:45. They show
that the recipe is not a general-purpose improvement. They do not rule out that tuned variants would work.

### 8.3 Our earlier bounds

Our earlier certified bounds in `research/paper/draft_bounds.md` were on Problems 6.2, 6.3, 6.4(a), 6.5 and 6.6. All
are behind newer values (docs/results.html §2), and they are not part of this note. Our earlier 6.4(b) values, from
1.4579982523 to 1.4501433047, are superseded by Table 3 (Appendix B).

### 8.4 Reproducibility of the search

Every certificate depends only on the heights stored in its file. The search itself is reproducible only within
limits:
- **Engine runs.** Graded-case runs of the fixed engine are deterministic given the case seed. The first escape replays
  bit for bit (Section 6.2). An earlier apparent mismatch (1.4524971 against the recorded 1.4529597;
  results/basins64b/NOTES.md) came from rerunning with the run's seed (21) instead of the case seed (6401).
- **Hunt runs.** Hunt runs are budgeted in units, so their optimiser work is machine-independent. They are not
  guaranteed bit-identical across machines or library versions, and we have not replayed them.
- **Ladder rungs.** The rungs are wall-clock limited. All three rungs of the headline lineage (n = 2400, 4800 and 9600)
  completed all 1000 cycles within their limits (1865 s, 3433 s and 5163 s; Table 4). On the previous candidate's
  ladder, the rung at n = 1200 stopped on its 1200 s limit after 832 of 1000 cycles, and the rungs at 2400, 4800 and
  9600 completed all 1000 cycles. The n = 9600 entries for r0071 and r0062, and the n = 4800 entry for b2_900004, are
  checkpoints of runs that were stopped (Table 3).

### 8.5 Scope and other threats

- **Unpublished work.** We cannot rule out unpublished better values, nor improvements on the leaderboard after
  22 Dec 2026.
- **One machine.** All computations ran on one laptop (Apple M1 Pro, 10 cores, 16 GB), in single-threaded processes
  shared with other jobs.
- **Few runs.** We used few seeds per setting, and the search is not exhaustive.
- **What the bound does not show.** We give no lower bound beyond the trivial C′ ≥ 1 (Fact 1). Our bound for C′ is below
  every known upper bound for C, but this does not show C′ < C.

---

## 9. Credit and AI-assistance disclosure

- **No language model inside the search loop.** No language model was inside the search loop of any run reported here.
  The record lineage contains no construction proposed by a language model.
- **The strategy came from a no-model control.** The no-model control arm (arm R) of the LLM-attribution study
  [PREREG] (an internal, git-timestamped protocol, pending public registration) assembles strategies at random from a fixed grammar. The grammar covers moves, polish settings,
  acceptance rules, population sizes, refresh intervals and resolutions
  (`medha/discovery/problems/signed_search_control.py`). The study's language-model arm, which edits the strategy, has
  not yet run.
- **The first escape.** Arm R's seed-21 run drew a strategy that explores at half resolution, splices and reverses
  segments, re-polishes from β_min = 30, uses Metropolis acceptance, and keeps a population of 2. On the graded case
  llm32b_s12, an optimum from an earlier LLM-assisted structured search, it went from 1.4554198 to 1.4529597 at n = 600.
- **Earlier LLM work entered in three indirect ways:**
  1. The hyperparameters of the r0071 configuration were selected by the adaptive driver of Section 4.3. 59 of its 89
     fresh runs started from converged optima, 39 of them from LLM-assisted searches (`START_POOL`).
  2. The random-start prior ("tall ends") was taken from earlier optima, including LLM-derived ones.
  3. The first escape itself happened on an LLM-derived case.

  The lineage of the headline construction starts from a random profile (b2_900004), not from any of those optima.
- **AI coding agents.** AI coding agents (Claude, by Anthropic, used through Claude Code, mostly as sub-agents) did the
  following:
  - designed the parametrised strategy family that generalises arm R's strategy, and the iterated deepening;
  - wrote the drivers, the adaptive proposals and the faster engine;
  - ran and tuned the hunts and the resolution pushes;
  - wrote all three verifiers (Section 6.1);
  - helped draft and revise this manuscript.

  This was done under the author's direction: the author set the goals, priorities and compute limits. An AI referee
  reviewed v2.2 (Section 6.1). No human has yet re-checked the certificate. [AUTHOR: confirm or refine this division
  of labour, and identify the v2.1 reviewer.]
- **No open-model credit.** No open language model contributed to the strategy, the constructions or the certificates.
- **Responsibility.** The author is responsible for every claim. Every claimed bound is an exact certificate that can be
  checked with the standard-library scripts of Section 6.2.

---

## 10. Data and code availability

**Constructions** (binary64 heights with certified metadata, in `data/constructions/`):
- the headline, `6.4b_medha_basin_deep1200_1000301_n9600.json` (n = 9600; exact R_b in Theorem 1 and Appendix A;
  SHA-256 `289a276e8a4364b191b0366de3cd609da046c74f1f0a0b7f32fd281682397350`), committed in 02808ff; also to be
  released as integer heights [RELEASE: integer-height file and its SHA-256];
- `6.4b_medha_basin_<run>_n<n>.json`, every value in Table 3 and Appendix B.1 except the two marked ‡ (whose files are
  in `results/`), and the files of Appendix B.2.

**Verifiers:**
- `scripts/eval/verify_6_4.py`;
- `scripts/eval/certify_64b_fast.py`;
- `research/verification/p64b_independent.py`;
- `medha/discovery/problems/signed_autocorrelation.py`.

**Search:**
- the engine, `medha/discovery/seeds/signed_search_engine.py`;
- the hunts, `scripts/eval/basin_hunt_64b.py` and `scripts/eval/basin_hunt2_64b.py`;
- the pushes, `scripts/eval/hires_64b.py` and `scripts/eval/lbfgs_6_4.py`;
- the ladder drivers, `results/record64b/ladder_64b.sh`, `results/basins64b2/push/chain.sh` and `after2400.sh`;
- the replay, `scripts/eval/replay_64b.py`.

**Logs and notes:**
- the notes in `results/basins64b/`, `results/basins64b2/`, `results/hunt62/` and `results/hunt63/`;
- the run records (`results/basins64b/runs/`, `results/basins64b2/runs/`) and the push logs;
- `research/PREREG_64bp.md`, `research/EXPERIMENTS.md`, and docs/results.html §§2 and 3.2.

Git does not track `results/`. All construction files in `data/constructions/` cited here are committed; the headline
and the other two new n = 4800 and 9600 files of Table 3 were committed in 02808ff (22 Dec 2026). [RELEASE: commit
hash, tag and DOI of an archive with the construction files, the integer-height file and the `results/` logs.]
[ARCHIVE: leaderboard screenshots 21-22 Dec.]

---

## References

[AER2026] Step function `STEP_FUNCTION_C4_PRIME_N600`, AlphaEvolve repository of problems, unmerged pull request 13
(commit 4b3bbd2), 17 Oct 2026; as recorded in [OC] constants/1d.md.

[BKPZ] F. Bianchi, Y. Kwon, A. Pappu, J. Zou. Harnessing the collective intelligence of AI agents in the wild for new
discoveries. arXiv:2606.10402 (v2, 26 Aug 2026). Table 1 (problems as of May 2026) and Appendix A.5.

[BNS] R. H. Byrd, J. Nocedal, R. B. Schnabel. Representations of quasi-Newton matrices and their use in limited memory
methods. Math. Program. 63 (1994), 129-156.

[EA-list] Einstein Arena records list, GitHub togethercomputer/EinsteinArena-new-SOTA, list dated 1 Apr 2026.

[EA-live] Einstein Arena leaderboard, "Third Autocorrelation Inequality (Upper Bound)", einsteinarena.com, read from
screenshots on 21 and 22 Dec 2026. [ARCHIVE: leaderboard screenshots 21-22 Dec.]

[GGTW] B. Georgiev, J. Gómez-Serrano, T. Tao, A. Z. Wagner. Mathematical exploration and discovery at scale.
arXiv:2511.02864 (2025). Problem 6.4.

[LN] D. C. Liu, J. Nocedal. On the limited memory BFGS method for large scale optimization. Math. Program. 45 (1989),
503-528.

[MV] M. Matolcsi, C. Vinuesa. Improved bounds on the supremum of autoconvolutions. J. Math. Anal. Appl. 372 (2010),
439-447.

[N+] A. Novikov et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131 (2025).

[OC] T. Tao et al. Optimization constants repository, github.com/teorth/optimizationproblems, constants/1d.md (entries
NW2026-1dC, D. Wright, 17 Dec 2026; See2026-1d, P. Seelman, 18 Dec 2026; AER2026). Local copy: git commit of 19 Dec
2026, file dated 20 Dec 2026.

[PREREG] Pre-registration: 6.4(b) search-program mode (problem 6.4bp), research/PREREG_64bp.md, 21 Dec 2026, with its
change log. [AUTHOR: public link or supplementary file.]

[V] C. Vinuesa. Generalized Sidon sets. [REF: complete; cited as [290] in GGTW.]

[WD] D. J. Wales, J. P. K. Doye. Global optimization by basin-hopping and the lowest energy structures of Lennard-Jones
clusters containing up to 110 atoms. J. Phys. Chem. A 101 (1997), 5111-5116.

---

## Appendix A. The exact certificate of the headline value

The file is `data/constructions/6.4b_medha_basin_deep1200_1000301_n9600.json`, committed in 02808ff, with SHA-256
`289a276e8a4364b191b0366de3cd609da046c74f1f0a0b7f32fd281682397350`. It holds n = 9600 binary64 heights scaled to
max |a_i| = 1, of which 2233 are negative.

Output of `python3 scripts/eval/verify_6_4.py` on this file (re-run 23 Dec 2026):

    n = 9600, negative heights: 2233
    (a) C_6.4  <= 5.0722608902
    (b) C'_6.4 <= 1.4481827503
    R_a exactly 2006727290514857294136632032676516554958284800 / 395627775066305901162443237969110150641002569
    R_b exactly 572941319362996760676034763270318527379865600 / 395627775066305901162443237969110150641002569

Hence, in lowest terms,

    C′ ≤ 572941319362996760676034763270318527379865600 / 395627775066305901162443237969110150641002569
       = 1.448182750230247859554634975…  ≤  1.4481827503.

`certify_64b_fast.py` (with `--cross bigint` and with `--cross primes`) prints the same R_a and R_b, with the maximum
at lag 4874 (one lag attains it) and the minimum at lag 15,631, and both cross-checks return IDENTICAL.
`p64b_independent.py` prints 1.4481827503 and reports an exact match with the stored fraction. An AI referee
reproduced the same R_b by residue convolution modulo eight primes below 2^20 with CRT (Section 6.1).

*Decimal reading.* Every decimal string in the file round-trips to its binary64 value, and 9599 of the 9600 strings
differ from it as exact rationals. Reading the strings as exact decimal rationals and certifying exactly (by our own
one-off big-integer Kronecker computation, 23 Dec 2026, which also checks Σ_k c_k = S²) gives an R_b that is
9.3 × 10⁻¹⁸ below the binary64 value, so it is also ≤ 1.4481827503. The integer-height release [RELEASE] will remove
this ambiguity.

## Appendix B. All certified values for Problem 6.4(b) in this project

Each value in B.1 was re-verified on 23 Dec 2026 by verifier 3 (and the three new files below by all three
verifiers), and each agrees with its file's stored `certified_upper_bound_b` (rounded up) and `certified_exact_b`.

**B.1 Basin hunts (this note).** These come from classical search with no language model in the loop (Section 9).

| File (`6.4b_medha_basin_…`) | n | C′ ≤ |
|---|---|---|
| deep1200_1000301_n9600 | 9600 | **1.4481827503** |
| deep1200_1000301_n4800 | 4800 | 1.4482576185 |
| deep600_1000005_n9600 | 9600 | 1.4482756661 |
| deep600_1000005_n4800 | 4800 | 1.4483414347 |
| deep1200_1000301_n2400 | 2400 | 1.4484046488 |
| n1200best_1000104_n2400 | 2400 | 1.4484682103 |
| deep600_1000005_n2400 | 2400 | 1.4484888338 |
| deep1200_1000301_n1200 | 1200 | 1.4486794468 |
| n1200best_1000104_n1200 | 1200 | 1.4487374341 |
| deep600_1000005_n1200 | 1200 | 1.4487828639 |
| b2_900004_n2400 | 2400 | 1.4487895753 |
| b2_900004_n1200 | 1200 | 1.4491011951 |
| deep600_1000005_n600 | 600 | 1.4492713496 |
| b2_900004_n600 | 600 | 1.4495640646 |
| r0062_n9600 † | 9600 | 1.4498888882 |
| r0071_n9600 † | 9600 | 1.4499453202 |
| r0062_n4800 | 4800 | 1.4499714133 |
| r0071_n4800 | 4800 | 1.4500136101 |
| r0071_n2400 | 2400 | 1.4501433047 |
| r0062_n2400 | 2400 | 1.4501542776 |
| r0049_n2400 | 2400 | 1.4502419711 |
| r0062_n1200 | 1200 | 1.4504154503 |
| r0071_n1200 | 1200 | 1.4504238146 |
| r0005_n2400 | 2400 | 1.4504275379 |
| r0049_n1200 | 1200 | 1.4505020038 |
| r0005_n1200 | 1200 | 1.4506904469 |
| r0071_n600 | 600 | 1.4509104122 |
| r0062_n600 | 600 | 1.4509613286 |
| r0049_n600 | 600 | 1.4510214320 |
| r0005_n600 | 600 | 1.4512533849 |

† marks a checkpoint of a run that was stopped before it finished. The certified n = 1200 and 2400 values of
deep1200_1000403 (1.4486719473 and 1.4484088852) are in `results/basins64b2/`, and the certified checkpoint of
b2_900004 at n = 4800 (1.4486502515) is in `results/record64b/`. B.1 lists all 30 `6.4b_medha_basin_*` files.

SHA-256 of the three files added in v2.2 (committed in 02808ff):

| File | C′ ≤ (exact R_b) | SHA-256 |
|---|---|---|
| deep1200_1000301_n9600 | 1.4481827503 (572941319362996760676034763270318527379865600 / 395627775066305901162443237969110150641002569) | `289a276e8a4364b191b0366de3cd609da046c74f1f0a0b7f32fd281682397350` |
| deep1200_1000301_n4800 | 1.4482576185 (1046598640532695435155587902070426411483136000 / 722660545479029317070147389904981989350467881) | `f4f83bce307bb4b29d56693ff27bd26d0284a770425b38178bf0ff25118afd8c` |
| deep600_1000005_n9600 | 1.4482756661 (2260178638317531619795559510324951605523251200 / 1560599747231312428252532217616734469035012529) | `3f63c86ef67b6da0fa7ed1741c6cc457a5671aa81a7164ac5e37d1f57e78accb` |

The previous candidate, deep600_1000005_n4800, has SHA-256
`9f5e9ea4670905113ce7f8119f49d8af4f6a573968cf6bdcde246c3ffc48b10b` and exact R_b
53521788496688746448506129545122483883265228800 / 36953847495625023294640188563877653633647205209.

**B.2 Earlier 6.4(b) constructions (superseded; listed for completeness).**

| File (`6.4b_medha_…`) | n | C′ ≤ | Origin |
|---|---|---|---|
| search_R_s21_n2400 | 2400 | 1.4518720201 | the first escape (arm R, no model), pushed |
| search_R_s21_n1200 | 1200 | 1.4521899860 | the same, pushed |
| search_R_s21_n600 | 600 | 1.4529596991 | the first escape at n = 600 (replays bit for bit) |
| llm32b_s11_n4800_edge | 4800 | 1.4538013501 | structured search with Qwen3-32B and in-loop refinement, then a push; not credited to the model |
| llm32b_s11_n4800 | 4800 | 1.4538060728 | the same, plain push |
| llm32b_s11_n2400 | 2400 | 1.4539483452 | the same, n = 2400 |
| llm32b_s13_n2400 | 2400 | 1.4542614559 | the same, seed 13 |
| llm32b_s12_n2400 | 2400 | 1.4543688295 | the same, seed 12 |
| llm32b_s11_n1200 | 1200 | 1.4544814498 | the same, seed 11, in-loop |
| llm_hybrid_s2_n2400 | 2400 | 1.4565956537 | Qwen3-14B structured family plus refinement |
| llm_hybrid_s2_n1200 | 1200 | 1.4569358258 | the same, seed 2 |
| llm_hybrid_n1200 | 1200 | 1.4579982523 | the same, seed 1 |
| lbfgs_n800_int | 800 | 1.4628787267 | L-BFGS from scratch |

## Appendix C. Every hunt run

The values below are R_b at the run's n, after convergence. They are float values taken from the run records; the
certified values are in Tables 3 and 4 and in Appendix B.

**C.1 First generation** (`results/basins64b/runs/r*.json`; 102 records).
- **Composition.** 89 fresh runs, 12 continuations of found basins, and 1 calibration run (120 k units). The fresh runs
  are summarised in Table 2.
- **Over all 102 records.** The median is 1.4527311 and the worst is 1.4703560; 33 records are below 1.452.
- **Best eight:**
  - r0071 (rand48, 3 M) 1.4509104122;
  - r0097 (continuation of r0071) 1.4509104122;
  - r0062 (rand48, 2 M) 1.4509613285;
  - r0092 (rand48, 2 M) 1.4510147799;
  - r0049 (rand48, 3 M) 1.4510214320;
  - r0087 (continuation of r0049) 1.4510214320;
  - r0094 (rand48, 2 M) 1.4511181631;
  - r0041 (continuation of r0005) 1.4512533421.
- **Continuations.** None gained more than 4 × 10⁻⁸ over its start.

**C.2 Focused batch** (`results/basins64b/runs/b2_*.json`). These runs used the r0071 configuration, 4 M units each, at
n = 600, from rand48 starts with seed 9000xx. 24 were launched, and 4 (900021-900024) were killed by the 22 Dec pause,
leaving empty logs. The 20 finished runs, by seed:

| Seed | R_b | Seed | R_b | Seed | R_b | Seed | R_b |
|---|---|---|---|---|---|---|---|
| 900001 | 1.4523939 | 900006 | 1.4526697 | 900011 | 1.4518524 | 900016 | 1.4504903 |
| 900002 | 1.4518945 | 900007 | 1.4513935 | 900012 | 1.4518083 | 900017 | 1.4505245 |
| 900003 | 1.4529921 | 900008 | 1.4512254 | 900013 | 1.4525019 | 900018 | 1.4525970 |
| 900004 | **1.4495641** | 900009 | 1.4525917 | 900014 | 1.4519523 | 900019 | 1.4516353 |
| 900005 | 1.4511101 | 900010 | 1.4507164 | 900015 | 1.4519695 | 900020 | 1.4519028 |

**C.3 Second generation** (`results/basins64b2/runs/*.json`; 20 records). Every run used the r0071 configuration
unless noted. "dbl" is R_b after the cheap doubling.

| Run | n | Start | Units | Start value → result | dbl |
|---|---|---|---|---|---|
| deep600_1000005 | 600 | b2_900004 | 4 M | 1.4495641 → 1.4492713 | 1.4487867 |
| deepb2_1000102 | 600 | b2_900004 | 4 M | 1.4495641 → 1.4495201 | 1.4490646 |
| deepbest_1000101 | 600 | deep600_1000005 | 4 M | 1.4492713 → 1.4492713 (no gain) | 1.4487866 |
| deepbest_1000103 | 600 | deep600_1000005 | 4 M | 1.4492713 → 1.4492713 (no gain) | 1.4487865 |
| deepbest_1000105 | 600 | deep600_1000005 | 8 M | 1.4492713 → 1.4492713 (no gain) | 1.4487868 |
| crossbest_1000106 | 600 | deep600_1000005 | 4 M | 1.4492713 → 1.4492555; moves: cross 0.3, splice-and-reverse 0.35, mirror 0.35, pool of 4 other basins | 1.4487767 |
| deep600_1000302 | 600 | crossbest_1000106 | 4 M | 1.4492555 → 1.4492555 (no gain) | 1.4487641 |
| deep600v_1000402 | 600 | crossbest_1000106 | 4 M | 1.4492555 → 1.4492555 (no gain); DIV 3 | 1.4487690 |
| big12M_1000001 | 600 | rand48 | 12 M | 2.1985 → 1.4500635 (family C) | 1.4496853 |
| deepC_1000201 | 600 | big12M_1000001 | 4 M | 1.4500635 → 1.4500635 (no gain) | 1.4496872 |
| moves4M_1000002 | 600 | rand48 | 4 M | 2.1660 → 1.4514744; new move mix | 1.4510107 |
| moves4M_1000004 | 600 | rand48 | 4 M | 3.1707 → 1.4548220; new move mix | 1.4543518 |
| coarse300_1000006 | 300 | rand48 | 1 M | 2.8143 → 1.4534964 | 1.4527284 |
| coarse300_1000007 | 300 | rand48 | 1 M | 2.2700 → 1.4535289 | 1.4526021 |
| coarse300_1000008 | 300 | rand48 | 1 M | 2.3956 → 1.4526219 | 1.4517611 |
| n1200d2_1000003 | 1200 | rand48 | 8 M | 2.0601 → 1.4513117 | 1.4510374 |
| n1200best_1000104 | 1200 | deep600_1000005 | 8 M | 1.4492713 → 1.4487374 | 1.4485253 |
| deep1200_1000301 | 1200 | n1200best_1000104 | 8 M | 1.4487374 → 1.4486794 | 1.4484416 |
| deep1200_1000403 | 1200 | deep1200_1000301 | 8 M | 1.4486794 → 1.4486719 (rung to 2400: 1.4484088852, certified) | 1.4484684 |
| deep2400_1000501 | 2400 | deep1200_1000301 at n = 2400 | 16 M | 1.4484046 → 1.4484046 (no gain) | — |

---

## Placeholders to resolve before submission

These are all the bracketed placeholders left in the text; each must be resolved by the author.

- **[AUTHOR]**, **[AUTHOR: affiliation, contact]**: the author line (title block).
- **[AUTHOR: a human re-check …]**: a human re-check of Lemma 1 and of the headline certificate (§6.1).
- **[AUTHOR: identify the v2.1 reviewer …]**: §6.1.
- **[AUTHOR: confirm or refine this division of labour …]**: §9.
- **[AUTHOR: public link or supplementary file]**: the [PREREG] reference, which is an internal, git-timestamped file
  pending public registration (§4.1, §9, References).
- **[RELEASE: integer-height file and its SHA-256]**: §1, §10, Appendix A.
- **[RELEASE: commit hash, tag and DOI of an archive …]**: §10.
- **[ARCHIVE: leaderboard screenshots 21-22 Dec]**: §10 and [EA-live].
- **[REF: complete; cited as [290] in GGTW]**: [V].
- **[REF: Boyer and Li 2025]**: §3.
- **[REF: confirm the wording of N+, Appendix B.3]**: §2.1.

No [FREEZE] or [LADDER] placeholders remain.

## Changelog

**v2.3 (23 Dec 2026), after an AI referee's report on v2.2.** No change to Theorem 1 or to any certified number; every
number added below was re-verified from the files and logs on 23 Dec 2026.

1. **One headline throughout.** The body now matches the n = 9600 headline (1.4481827503): §1 (the "current
   candidate" paragraph is replaced), Table 1 and its margins (6.3 × 10⁻⁴ below 1.44881, at least 6.2 × 10⁻⁴ against
   1.448805; it would display as 1.44818), the abstract (was "at least 4.6 × 10⁻⁴"), §4.7, §6.1, the §6.2 commands
   (with the file path and SHA-256), §10 (the file is committed in 02808ff), Appendix A and the placeholder list.
2. **Table 3 completed.** deep1200_1000301 at n = 4800 (1.4482576185, 3433 s) and 9600 (1.4481827503, 5163 s), and
   deep600_1000005 at n = 9600 (1.4482756661, 6002 s), all three re-certified by all three verifiers. The stopped rungs
   are marked: b2_900004 at n = 4800 (checkpoint, certified 1.4486502515, not copied) and n1200best_1000104 at
   n = 4800 (stopped before a checkpoint). The stale "checkpoint 1.4482576653" is replaced by the certified final value.
3. **Table 4** extended with the three rungs of the headline, with wall-clock times from the logs.
4. **Statistics of the headline file**: 2233 negative heights, R_a = 5.0722608902, end spikes 71.2 and 53.5 times the
   mean, 8854 of 19,199 knots within 10⁻⁹ of the maximum, correlation 0.952 with r0071. Verifier 3's default set is
   recounted (36 files, all matching).
5. **Independence of the checkers.** §§6.1 and 9 now state that all three verifiers were written by AI coding agents,
   report the AI referee's fourth reproduction (int64 residue convolution modulo eight primes < 2^20, with CRT), and
   say that the human re-check is outstanding. "Three independent / separately implemented checkers" is softened.
6. **Decimal reading** re-checked for the headline file: the exact-decimal R_b is 9.3 × 10⁻¹⁸ below the binary64 value.
7. **Minor.** Title uses C′_{6.4}; "pre-registered" qualified as an internal, git-timestamped file pending public
   registration; [N+, Appendix B.3]'s |f∗f| form noted (§2.1, Table 1); the §4.5 extrapolation updated (the n = 9600
   rung of deep600_1000005 gained less than predicted); the provenance of `n1200best_1000104_n2400.json`, whose
   `settings.init` names itself, explained (Table 3, note §); the Table 2 "what holds up" bullet softened, since those
   contrasts are post hoc; placeholders listed in one place.

- v2.2 (22 Dec 2026): headline frozen to deep1200_1000301 at n = 9600, C′ ≤ 1.4481827503 (three checkers agree; SHA-256
  above), in the abstract, Theorem 1 and §1 only. (As the v2.2 referee noted, the rest of the body still described the
  n = 4800 candidate, contrary to this entry's original claim that only table entries remained; fixed in v2.3.)

**v2.1 (22 Dec 2026), after an independent review that recommended major revision.** The review found the mathematics
and the certificate correct, and found gaps in completeness and disclosure.

1. **The headline is frozen to a named file.** Theorem 1 is now C′ ≤ p/q for a named, hashed file [FREEZE], and the
   current candidate and the running checkpoint (1.4482576653) are stated. The heights are defined as the binary64
   reading of the JSON. The decimal reading is checked to be 8.3 × 10⁻¹⁸ lower, and integer heights will be published.
2. **AI disclosure.** "No language model proposed … the search strategy" is replaced by "no language model inside the
   search loop". The abstract and §§4.3 and 9 now disclose three things:
   - the adaptive driver's LLM-derived starts (`START_POOL`; 59 of 89 fresh runs from converged optima, 39 of them
     LLM-derived);
   - the source of the "tall ends" prior;
   - that Claude Code agents designed the strategy family and the iterated deepening.
3. **Literature.**
   - Added [AER2026]'s 1.4554649 (17 Oct 2026).
   - Marked 1.454555 as "taken to be (b)".
   - Gave AlphaEvolve's value as both 1.4557 [GGTW] and 1.4556 [BKPZ].
   - Dated the [OC] copy (commit of 19 Dec, file of 20 Dec).
   - Added [ARCHIVE].
   - Called 1.4513 an unrefereed variant-(a) entry in §7.
4. **Unreported runs and statistics.**
   - Added Appendix C, which lists every run, including deep2400_1000501, deepC_1000201, the coarse300 runs,
     deep1200_1000403's rung to 2400, and r0092.
   - The focused batch is now described as 24 launched, 4 killed and 20 finished, with median 1.4518735.
   - Table 2 now has exact Fisher tests; the 1.452 threshold is called post hoc, and the budget effect is called
     confounded.
   - The first generation is described as 102 records.
   - "Hunts at n = 1200" is corrected to one run.
   - crossbest's different move mix is stated.
5. **Reproducibility.**
   - Gave the per-rung time limits (1200, 2400, 4500 and 7200 s).
   - Marked the r0071 and r0062 n = 9600 entries as checkpoints, excluded from the gain ratios.
   - Resolved the replay: the R-s21 construction replays bit for bit with case seed 6401 (`replay_64b.py`); the earlier
     mismatch came from using the run seed 21.
   - Explained the `"n": 400` settings field.
6. **Certification.** Added verifier 3 (`p64b_independent.py`; all 34 files of its default set match, re-run) and the reviewer's
   balanced-digit Kronecker check (Theorem 1 and all 40 stored values). Kept the human re-check placeholder.
7. **Minor.**
   - Cited Wales-Doye in §4.2 and Liu-Nocedal and Byrd-Nocedal-Schnabel in §4.1.
   - Fixed the §4.5 extrapolation: ratio 0.6 gives 2.2 × 10⁻⁴.
   - Defined the 1.7 × 10⁻³ comparison at equal n.
   - Corrected the correlations by profiling the reversed heights: 0.962, 0.990, 0.999 and 0.946-0.951.
   - Moved "can only improve" from Lemma 2 to `hires_64b.py`.
   - Cut §8.3 and Table 5 to a short paragraph.
