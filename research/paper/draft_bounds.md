# New Certified Bounds for Autocorrelation Problems

> **Correction (20 Dec 2026, after a literature check):** our certified values are **not** best known values. 6.2
> (best 1.5026646134) and 6.6 (best 0.4103779773, Chen and Gu, arXiv 2610.18888) were beaten in October and November
> 2026. 6.3, 6.4 and 6.5 are behind newer values, and 6.50 matches them. The best published 6.4(b) value is 1.4523, not
> 1.4557. Claims of "new records" in this draft must be reframed or the bounds improved. See docs/results.html
> section 1a.
>
> **Update (21 Dec 2026):** C(b) is now C′ ≤ 1.4538013501 (exact), below AlphaEvolve's 1.4557 [1] and the Einstein Arena
> records list's 1.454555, but 1.5 × 10⁻³ above the Arena paper's 1.4523. A matched no-model control came close
> (1.4548561 against 1.45448–1.45483), so this value is credited to structured search plus refinement, not to the language
> model (Section 5.3; docs/results.html §3.2.1).
>
> **Second correction (21 Dec 2026): C(a) and C(b) are further behind.** The Arena paper's Appendix A.5 confirms its
> 1.4523 is our C(b). But max f∗f ≤ max |f∗f|, so every C(a) certificate also bounds C(b), and Tao's
> optimization-constants repository (constants/1d.md, snapshot 19 Dec 2026) lists C(a) certificates down to
> 1.451299567136525 (17 Dec 2026, about 13 million cells; 1.4513064 at 102,400 cells, November). The best known value of
> both is therefore 1.4512996: our C(b) is 2.5 × 10⁻³ behind and our C(a) (1.4666225787) 1.5 × 10⁻² behind. The
> abstract's claim that C(a) improves on every published value no longer holds.
>
> **Update (21 Dec 2026, later): C(b) ≤ 1.4501433047**, by a classical basin hunt plus resolution pushes (Section 5.3).
> **Not a record:** the live Einstein Arena leaderboard for this exact score shows 1.44881 (read 21 Dec), 1.3 × 10⁻³
> lower; our 19 Dec literature snapshot missed it. No open-model credit.
>
> **Update (22 Dec 2026): C(b) ≤ 1.4487828639**, 2.7 × 10⁻⁵ below the live Einstein Arena leaderboard's best (1.44881,
> re-checked 22 Dec), by iterated basin hunting plus resolution pushes (Section 5.3). Below every value we know of;
> classical search, no open-model credit.


*Author: **TODO** (name, affiliation, contact). Draft of 19 Dec 2026, target: Experimental Mathematics. Not for
circulation. Items marked **TODO** must be resolved before submission. Companion paper: "When do open LLMs help
program-search discovery?" (`research/paper/draft_system.md`, cited here as [S]).*

---

## Abstract

We report new certified bounds on several extremal problems from additive combinatorics and discrete geometry. Each
was obtained with a small set of classical numerical tools on a single laptop CPU. To our knowledge, all but the last
improve on every previously published value: the first autocorrelation inequality, C ≤ 1.5027571268; the second autocorrelation
inequality, C ≥ 0.9613352427; the signed autocorrelation inequality with an absolute value, C ≤ 1.4666225787; Erdős's
minimum overlap problem, M ≤ 0.3808728433; the squared max/min distance ratio of 16 points in the plane, 12.8892299077,
and of 14 points in space, 4.1657834746 (this one improves on the catalogue value, but we could not yet compare
it with a later report). For a difference-type autocorrelation constant (the minimum over shifts
t ∈ [0, 1] of ∫f(x)f(x+t)dx) we raise the lower bound from the true value 0.3793 of the previous construction to
0.410346381562. We show that the known upper bound equals exactly 1/(2(1+λ)) = 0.4107674882, with λ = −min sin x / x,
and that no argument using only the properties its proof uses can go below about 0.41069. This leaves a window of
4.2 × 10⁻⁴. Every bound is an exact rational or integer certificate, rounded in the safe direction. The two
autocorrelation certificates were also re-derived from the source papers by a separately written checker. The tools
are L-BFGS on log-sum-exp smoothings, a zero-refill rule for squared parametrisations, continuation in resolution with
gentle restarts, an active-set Gauss-Newton polish, and tabu search in an exact engine. Resolution sweeps give each
construction family's ceiling, so they show which remaining gaps need new structure. We also report C′ ≤ 1.4487828639 for the signed problem without the absolute value, below every value we know of:
the live Einstein Arena leaderboard (1.44881, 22 Dec 2026), the Einstein Arena paper's 1.4523, the best
absolute-variant certificate (1.4512996) and AlphaEvolve's 1.4557. It comes from an iterated basin search at n = 600
followed by resolution pushes (Section 5.3). It was found by a structured search, in which a
language model proposed parametrised families and a classical optimiser refined every height in the loop, followed by a
resolution push. A matched control with random families and no model came within 4 × 10⁻⁴ under the same refinement, so
we credit the value to the search-plus-refinement method rather than to the model.

## 1. Introduction

Many extremal constants in additive combinatorics are defined by an optimisation over functions: the largest C such
that every admissible f satisfies an autoconvolution inequality. Any explicit f gives a one-sided bound, and the best
explicit functions are found numerically. Over the last two years LLM-driven program search has revisited a catalogue
of such problems [1], and several bounds have moved in the fifth or sixth decimal place [1-4]. This paper reports a
one-person programme with the opposite emphasis: a small set of well-understood classical tools, exact certification of
every claim, and an explicit account of where each construction family stops improving.

**Contributions.**
1. **New certified bounds** on six problems (Table 1). All are exact rationals or integer ratios in the safe
   direction. The certificates for Problems A and E were re-derived by a second checker written from the source papers
   alone.
2. **Problem E, both sides.** A lower bound of 0.410346381562, 0.031 above the true value of the previous construction.
   On the upper side we evaluate the known bound exactly (0.4107674882) and give a function class showing that the
   method behind it cannot go below about 0.41069. We also give an argument, not yet reviewed, that the bound is never
   attained.
3. **Ceiling analyses.** For A and E, resolution sweeps give the limit of the current construction family: about
   1.50273 for A and about 0.41037 for E. For E this means that about 76% of the remaining gap needs a different
   construction or a better upper bound, not more optimisation.
4. **A reproducible toolkit and certification protocol** (Sections 3-4), with verifiers that need only the Python
   standard library.
5. **Negative and boundary results:** the structured-search ideas that failed on A, from-scratch runs that did not reach
   the record on D, a match but no improvement on a discrete-geometry problem (G), and no change on an isosceles-free grid
   problem (H).

**How the constructions were found.** The constructions come from the optimisers of Section 3, run directly or inside
a program-search system that we built for a companion study [S]. In that study an open language model either proposes
heuristics or proposes parametrised construction families, which a fixed optimiser then fits. Only one bound in this
paper owes anything to a language model: the signed bound C′ ≤ 1.4579982523 (Section 5.3), whose starting family was
proposed by a 14B open model. That contribution was measured against a no-model control. Every other bound came from the
classical tools alone. Some optimisers were implemented with AI coding assistants (Section 9). None of this affects
validity, because every claim is an exact certificate that anyone can check.

## 2. Problems

We use neutral names and give the problem number in the catalogue [1] for traceability. All functions are step
functions with n (or m per unit length) equal cells, heights a₀…a_{n−1}, and c = a ∗ a.

**Problem A (first autocorrelation inequality; [1, 6.2]).** C_A is the largest constant with
max_{|t|≤1/2} (f∗f)(t) ≥ C_A (∫f)² for every non-negative f on [−1/4, 1/4]. Any f gives C_A ≤ max(f∗f)/(∫f)². For a step
function f∗f is piecewise linear and peaks at a knot, so C_A ≤ R = 2n·max_k c_k / (Σa)² exactly. Lower bound:
1.28 [7].

**Problem B (second autocorrelation inequality; [1, 6.3]).** C_B is the best constant with
‖f∗f‖₂² ≤ C_B ‖f∗f‖₁‖f∗f‖_∞ for non-negative f. Any f gives a lower bound. Since f∗f is piecewise linear with knot values
proportional to 0, c₀, …, c_{2n−2}, 0, we get exactly C_B ≥ (2Σc_k² + Σc_k c_{k+1}) / (3 Σc_k · max c_k).

**Problem C (signed autocorrelation; [1, 6.4]).** For f: [−1/4, 1/4] → ℝ of any sign, (a) max_t |f∗f(t)| ≥ C (∫f)² and
(b) max_t f∗f(t) ≥ C′ (∫f)². Both maxima sit at knots, so C ≤ 2n max|c_k|/(Σa)² and C′ ≤ 2n max c_k/(Σa)². Reading (b)
is the one computed by the code released with the best published value [1]. **TODO:** confirm which reading each
published value in Table 1 refers to.

**Problem D (Erdős's minimum overlap problem [10]; [1, 6.5]).** The upper bound is witnessed by f: [−1, 1] → [0, 1] with
∫f = 1 and the overlap sup_x ∫f(t)(1−f(x+t))dt. With heights p on n cells, f = p·n/(2Σp), which is admissible iff
n·max p ≤ 2Σp. With q_j = 2s − n p_j and s = Σp, the overlap is a knot maximum, M = max_k Σ_i p_i q_{i+k} / (2s²).

**Problem E (minimum-over-shifts autocorrelation, a difference-bases constant; [1, 6.6]).** C_E is the smallest constant
with min_{0≤t≤1} ∫f(x)f(x+t)dx ≤ C_E ‖f‖₁² for all f ∈ L¹(ℝ). Any f gives C_E ≥ min_t g(t)/‖f‖₁², where g = f ⋆ f̃. For
f = Σ aᵢ 1[i/m, (i+1)/m), g is piecewise linear with knots at multiples of 1/m, so g(k/m) = (1/m)Σᵢ aᵢa_{i+k}. Barnard and
Steinerberger [6, Thm. 2] proved 0.37 ≤ C_E ≤ 0.411.

**Problem F (max/min distance ratio; [1, 6.50]).** For n points in ℝ^d, minimise the squared ratio
R = max_{i<j}|xᵢ−xⱼ|² / min_{i<j}|xᵢ−xⱼ|². Any configuration gives C(d,n)² ≤ R. We treat (d, n) = (2, 16) and (3, 14).

**Problem G (no five on a sphere or plane; [1, 6.60]).** Find the largest S ⊂ [n]³ with no five points on a common sphere
or plane. **Problem H (isosceles-free grid; [1, 6.59]).** Find the largest subset of the 100 × 100 grid with no isosceles
triangle.

## 3. Methods

### 3.1 Smoothed-objective L-BFGS with continuation (A-F)

All the continuous problems are minimax or maximin over finitely many knot values, and one recipe covers them.

- **Smoothing.** We replace the max (or min) over knots by a log-sum-exp soft maximum (−(1/β) log Σ exp(−β r_k) for a
  minimum) and raise β geometrically, typically from 30-3 × 10⁴ up to 10⁶-10⁹. Because the soft maximum bounds the
  maximum from above, the smoothed objective always bounds the true one from the safe side. Gradients come from FFT
  correlations.
- **Parametrisation.** For non-negative heights (A, B, E) we use a = x². For C, the heights themselves are the variables
  (any sign). For D we use f = sigmoid(z − τ), with τ solved so that ∫f = 1 exactly, so f ∈ [0, 1] holds by
  construction. For F we use point coordinates, with the objective lse_β(log D_ij) + lse_β(−log D_ij), which is
  scale-free.
- **Zero refill.** Under a = x² a zero height has zero gradient and can never come back. Refilling zeros before
  optimising was the single most effective step on A: refilling to about 2% of the mean height moved 1.51154 to 1.50739 in
  about a second. It was worth about 0.004 at n = 800.
- **Restart cycles.** Refill, apply a small multiplicative or additive kick, re-optimise from a lower β, and keep the
  result only if it improves.
- **Continuation in resolution.** Repeating every height doubles n (or multiplies m) without changing the score. The
  finer function then optimises further.
- **Gentle restarts at high resolution.** At large n a 2% refill loosens a good construction: on A, doubling the
  n = 42,208 construction this way gave 1.502997, above its parent. A 0.2% refill keeps the structure and goes below. On
  E, polishing a repeated copy at high β stalls. What works there is to resample, restart from a blunt smoothing
  (β ≈ 30) with zeros refilled, and then sharpen. On B, restarts from β ≥ 10⁶ after a refill lose, while restarts from
  β = 3 × 10⁴ still gain.
- **Multi-start at low resolution.** For C and D from scratch, many random starts at n = 25-50 followed by upsampling beat
  direct optimisation at n = 400, which stalls near 1.467 for C(b).
- **Active-set polish (F).** After annealing in β, the pairs within 10⁻⁶ of the maximum (or minimum) distance are made
  exactly equal by minimum-norm Gauss-Newton steps. A polish step is kept only if the exact ratio improves.

### 3.2 Tabu search in an exact engine (G)

A fixed engine keeps exact counts of degenerate (cospherical or coplanar) 5-subsets and exposes moves, and a short
policy chooses the moves. The policy is conflict-driven tabu search at size best + 1, with a min-blocking constructor and
6-10-point rebuilds when it is stuck.

### 3.3 Structured families (used once, for C(b))

A construction family is a short parametrised program (for example a piecewise-linear profile with free knots, endpoint
terms and a symmetry). A fixed, deterministic optimiser fits its parameters: multi-start L-BFGS on a log-sum-exp
smoothing with continuation, then a Nelder-Mead polish on the exact score for at most 12 parameters. The resulting
heights then serve as a start for the method of Section 3.1. How the family for C(b) was proposed and evaluated against a
control is the subject of [S]. Here we report only the certified outcome.

### 3.4 Starting points

**From scratch** means random or constant starts with no published construction. **Refined** means the run started from
the best previously published construction, read as data from its authors' release. We never executed any third-party
code. Table 1 marks the start of every result. A refinement is a weaker claim than a from-scratch result, and we say
which is which.

## 4. Certification protocol

**Exact scoring.** Every construction is stored as integers or as floats. Floats are converted to their exact dyadic
rationals, so every bound is an exact rational computed in Python integer arithmetic. For A, B and C the autoconvolution
is computed by Kronecker substitution (pack the integers into one big integer, square it, unpack), and is checked
against the direct sum at every lag or at the maximising and sampled lags. For A with 24-bit heights every entry is below
max(q)·Σq < 2⁶³, so an int64 convolution is also exact. For E we do two computations. The first uses the knot formula.
The second makes no structural assumption: it computes g from the exact overlap of every pair of steps, at the minimising
knot and between knots. The two must agree. For D and F the scorers are exact integer or rational computations of the
formulas in Section 2. For G every 5-subset is tested for a vanishing integer determinant of the lifted points.

**Safe rounding.** We round upper bounds up and lower bounds down. Our first quoted decimals had been rounded the unsafe
way (1.5027841281 for an exact value just above it, and 0.409854295237 for one just below it). A separate check caught
this, and the verifiers now round safely by construction.

**Independent re-derivation (A and E).** A second checker was written from the source papers [1, 5, 6] alone, with no
access to our code. It was written by a separately instructed AI agent, not by a person (Section 8). For A it computes
the autoconvolution exactly in two ways (big-integer Kronecker squaring and a limb-split int64 convolution). It then
evaluates f∗f numerically on a five-times-finer grid and by direct integration at 261 values of t, including off-knot
points. For E it uses the knot formula exactly, and checks it by direct integration on a dense t-grid (400,401 values at
m = 10,000) and by a fine-grid correlation (dx = h/16). On the published controls it reproduces the paper values. The
Matolcsi-Vinuesa function (n = 208) gives 1.509720150746 [5]. The Barnard-Steinerberger function, rebuilt from their
formula, gives 0.37789 at m = 400 and 0.37934-0.37949 at larger m. The plain arcsine gives 0.3218. The second checker
found no ambiguity in either definition. Problems B, C, D and F have been checked so far only by our in-house verifiers,
each of which uses two exact computations (**TODO**: independent re-derivation for B, C, D, F).

## 5. Results

**Table 1. Summary of certified bounds.** "Best previously published" is the smallest (largest, for lower bounds) value we
found in the literature up to the cut-off dates in Section 8. All of our values are exact and safely rounded.

| Problem | [1] no. | bound | best previously published | this work (certified) | start | second checker | wall-clock (one core) |
|---|---|---|---|---|---|---|---|
| A first autocorrelation | 6.2 | C ≤ | 1.50286 [3] | **1.5027571268** | refined [1] | yes | ≈ 3 h chain |
| B second autocorrelation | 6.3 | C ≥ | 0.9610211 [1] | **0.9613352427** | refined [1] | TODO | ≈ 19 min |
| C(a) signed, absolute value | 6.4 | C ≤ | 1.4688 [1]; 1.451299567 (constants/1d.md, Dec 2026) | 1.4666225787 | scratch | TODO | ≈ 10 min |
| C(b) signed, no absolute value | 6.4 | C′ ≤ | 1.4557 [1]; 1.454555 and 1.4523 (Einstein Arena, arXiv 2606.10402); 1.451299567 (via C(a)); 1.44881 (live Einstein Arena leaderboard, 22 Dec 2026); this work **1.4487828639** (iterated basin hunt, n = 1200; see 5.3); 1.45810 before LLM search [TODO ref] | 1.4538013501 (structured search + in-loop refinement, then n = 4800; earlier 1.4579982523) | scratch | TODO | 90 min search (Kaggle 2×T4) + 37 min push |
| D Erdős minimum overlap | 6.5 | M ≤ | 0.38087532322 [3] | **0.3808728433** | refined [3] | TODO | 9 min |
| E min-over-shifts autocorrelation | 6.6 | C ≥ | ≈ 0.3793 (stated 0.37) [6] | **0.410346381562** | scratch | yes | TODO |
| F(2,16) distance ratio² | 6.50 | ≤ | 12.889266112 [1] | **12.8892299077** | scratch | TODO | 4 min |
| F(3,14) distance ratio² | 6.50 | ≤ | 4.165849767 [1]; later value [13] TODO | 4.1657834746 | scratch | TODO | 4 min |
| G no five on sphere/plane, n = 12 | 6.60 | size | 33 [1] | 33 (equal) | scratch | exact check | 1 h |
| H isosceles-free 100 × 100 | 6.59 | size | 164 [1] | 164 (no change) | — | exact check | — |

The margins are 1.03 × 10⁻⁴ (A, against the printed 1.50286; 1.06 × 10⁻⁴ against the exact value 1.5028628983 of that
released construction), 3.1 × 10⁻⁴ (B), 2.2 × 10⁻³ (C(a)), 2.5 × 10⁻⁶ (D), 0.031 (E), 3.6 × 10⁻⁵ (F(2,16)) and
6.6 × 10⁻⁵ (F(3,14)) (our arithmetic). The F(3,14) comparison is with [1] only: a later improvement [13] is reported, but
we do not have its value (**TODO**).

### 5.1 Problem A

**Table 2. Problem A: published constructions, each re-scored exactly by our verifier and rounded up.**

| construction | n | C_A ≤ | reference |
|---|---|---|---|
| Schinzel-Schmidt closed form | — | π/2 | [8] |
| LP iteration | 208 | 1.5097201508 | [5] |
| program search | 600 | 1.5052939685 | [2] |
| program search (V2) | 1319 | 1.5031635547 | [1] |
| program search with 8B model, refining the previous row | 1319 | 1.5031324360 | [4] |
| test-time RL, from scratch | 30,000 | 1.5028628983 | [3] |
| this work, from scratch | 25,600 | 1.5061953 | |
| this work, refined | 42,208 | 1.5027841282 | |
| this work, refined | 84,416 | 1.5027682281 | |
| **this work, refined** | **168,832** | **1.5027571268** | |

The record is the exact fraction 177937471606225894528 / 118407338379326150449, with the maximum at knot k = 61,674.
The second checker gives the same fraction, and its FFT and direct-integration evaluations give 1.502757126726.

**Continuation curve (Figure 1, to be generated).** Starting from the n = 1319 construction of [1], read as data: 1319
(1.503159) → 2638 (1.502998) → 5276 (1.502882) → 10,552 (1.502825) → 21,104 (1.502801) → 42,208 (1.5027862, then
1.5027841 after sharpening β to 10⁸) → 84,416 (1.5027682, 50 min) → 168,832 (1.5027571, 90 min). The last two gains are
1.59 × 10⁻⁵ and 1.11 × 10⁻⁵, a ratio of about 0.7 per doubling. A geometric extrapolation puts this basin's limit near
1.50273. *Figure 1: log₂ n against the certified bound and against the gap to the extrapolated limit, on a log scale.*

**One macro-basin (Figure 2, to be generated).** Under reflection, the constructions of [2], [3] and ours share one
large-scale shape on a 40-bin profile: an alternating comb of period about 0.05 on [0, 0.37], a near-empty stretch, a
2.5× bump near 0.57, a long gap on [0.80, 0.95], and a large end spike (about 47× the mean height in ours, 112× in [3]).
They share about 50 zero runs, and each autoconvolution is within 0.1% of its maximum over about 35% of its support. Three
independent searches thus converged to the same basin. *Figure 2: overlaid 40-bin normalised profiles of the three
constructions.*

**What did not help.** None of the following went below the basin at n ≤ 120,000 (best 1.5027908): crossovers,
interpolations and warps between the three constructions, spike rescaling, zero-pattern transplants, and refining [3]'s
construction. A prox-linear minimax step and the LP of [5] on the top-K near-tight rows gained only 1.5 × 10⁻⁸ at
n = 5276. Adam, Demyanov polish, iterated local search and a structured CMA-ES were all weaker than high-β L-BFGS. From
scratch, the same optimiser plateaus near 1.5062 (certified 1.5061953 at n = 25,600). That beats [5] but not the program
search results: here the starting basin matters more than the optimiser. Early from-scratch baselines on one core
reached 1.51504 (Adam, 60 s), then 1.51044 (with minimax polish and iterated local search) and 1.50645 (quasi-Newton
with zero refill).

### 5.2 Problem E

**Table 3. Problem E lower bounds.**

| bound | construction | reference |
|---|---|---|
| 0.37 stated, ≈ 0.3793 actual ((π/4)/1.439²) | stretched arcsine minus a quarter-arcsine bump on [−1/4, 1/4] | [6] |
| 0.395713540571 | m = 100, first construction, from scratch | this work |
| 0.410238427767 | m = 1600 | this work |
| 0.410326885099 | m = 5000 | this work |
| **0.410346381562** | **m = 10,000, 10,130 steps; minimum at t = 7076/10000** | **this work** |

Both checkers give the same exact fraction for the record (Appendix A), and direct integration at 400,401 values of t
agrees. The gain over the true value of the previous construction is 0.0310. It closes 98.7% of the gap between 0.3793
and the upper bound 0.4107674882 (our arithmetic). A note on the previous value: [1] summarises the construction of [6] as
"an arcsine distribution with some epsilon modifications". The plain arcsine is worth only 1/π ≈ 0.318 on this problem,
and the value 0.3793 needs the subtracted central bump in [6]. We use exactly the definition of [6, Thm. 2]. [1]
reports no valid improvement on this problem by LLM-driven search: its attempt exploited coarse numerical integration.
Our scorer refuses that exploit, so a spiky function that scores 1.65 under coarse sampling of t scores exactly 0.

**Resolution sweep (Table 4; Figure 3, to be generated).**

| steps per unit m | 50 | 100 | 200 | 400 | 800 | 1600 | 3200 | 5000 | 10,000 |
|---|---|---|---|---|---|---|---|---|---|
| certified bound | 0.406294 | 0.408331 | 0.409344 | 0.409854 | 0.410110 | 0.410238 | 0.410304 | 0.410327 | 0.410346 |

Each doubling gains about half as much as the previous one, so the error falls like 1/m, consistent with features one
cell wide. Extrapolation gives about 0.41037 as this basin's limit. The m = 10,000 value matches the gain of about
2 × 10⁻⁵ that the 1/m fit predicted for raising the resolution cap. *Figure 3: certified bound against 1/m, with the
linear fit and its intercept.* Supports of length 1.2 to 2.0 converge to the same function. It uses about 1.01-1.03 units
of support and has two single-cell atoms exactly 1 apart (*Figure 4: the m = 10,000 construction*). Of the remaining gap
to 0.4107675, about 24% is resolution, and about 76% needs a structurally different construction or a lower upper
bound. A program-search run using only its seed program (no language model), started from the m = 1600 construction,
independently certified 0.4103039113 in seven generations.

**Upper bound.** The argument of [6, Thm. 2] gives exactly 1/(2(1+λ)) with λ = −min_x sin(x)/x = 0.2172336282…, that is,
0.4107674882. Their 0.411 is a rounding up. We certify this constant in rational arithmetic with an explicit Taylor tail
bound. **Limit of the method.** That proof uses only symmetry, non-negativity, g ≥ min on [0, 1], and a non-negative
Fourier transform. We give an explicit function class with all these properties that reaches about 0.41069, so no
strengthening that uses only these properties can go below it. Going lower needs to use that g = f ⋆ f̃ with f ≥ 0.
**Strictness (unreviewed).** We also give an argument that the bound is never attained, so C_E < 0.4107674882. If it
were attained, the extremiser would need a single atom of mass √(λ/(1+λ)) = 0.42245. A bathtub estimate, certified in
interval arithmetic, caps the available Fourier mass at 0.42076. Compactness extends the argument to near-maximisers, but
without an explicit gap. The argument was produced with AI assistance and has **not been reviewed by an expert**. We state
it as a proposition pending review. Nothing else depends on it. Separately, [1] attributes a Hardy-Littlewood
rearrangement to the proof of this upper bound. That rearrangement belongs to [6, Thm. 1], not Theorem 2.

### 5.3 Problem C

**C(a), absolute value, from scratch.** Eight random starts at n = 50 (6 s each) were run; the best (R_a = R_b = 1.4775)
was upsampled ×8 to 1.467937, ×2 to 1.467105, and ×2 to 1.4666226 at n = 1600. That is certified as
C ≤ 1.4666225787, which is 2.2 × 10⁻³ below the value of [1]. It is far behind the certificates of 2026: 1.4513064
(102,400 cells, November) and 1.451299567136525 (about 13 million cells, 17 Dec; Tao's constants/1d.md). The same
construction gives C′ ≤ 1.4666225787.

**C(b), no absolute value.** The classical recipe alone, from scratch, reached a certified C′ ≤ 1.4628787267 (n = 800),
and 1.459868 (float score) in a further 20-minute run. Neither beats 1.45810. A structured family proposed by a 14B open
model [S] was fitted by the fixed optimiser of Section 3.3 to 1.481875 and then polished by the method of Section 3.1
(resolution doubled to n = 1200, 400 restart cycles). This certifies **C′ ≤ 1.4579982523**. Under the same polish, the
best construction from the matched no-model control gave 1.460327 (float). The value beats 1.45810, the best bound from
before LLM-based search [**TODO** ref], but it is still 0.0023 above the best published 1.4557 [1]. We therefore report
it as an improvement on the classical bound and not as a record. It also comes from one seed per arm (**TODO**: multiple
polish seeds, and the second-seed and iteration runs in progress, see [S]).

**C(b), 21 Dec: below AlphaEvolve's value.** Qwen3-32B-AWQ (Kaggle, 2×T4) ran the structured search of Section 3.3 for
90 minutes on each of three seeds. In each generation, the best child's family was refined over all 1200 free heights by
the optimiser of Section 3.1 (hybrid-aware promotion), and the refined value drove selection. The best constructions
certify C′ ≤ 1.4544814498, 1.4548339595 and 1.4547688294 at n = 1200. Doubling the resolution (n = 2400, 1000 restart
cycles, about 37 min on one core) gives 1.4539483452, 1.4543688295 and 1.4542614559; seed 11 at n = 4800 gives
1.4538060728, and **C′ ≤ 1.4538013501** from an edge-singular start (below). The best value is
1.9 × 10⁻³ below 1.4557 [1], 7.5 × 10⁻⁴ below 1.454555 (Arena records list), 1.5 × 10⁻³ above 1.4523 (Arena paper,
Appendix A.5: the same score) and 2.5 × 10⁻³ above 1.451299567 (the best C(a) certificate, which also bounds C(b)),
so it is not a record. We do not credit it to the model. A control with random families from a fixed grammar and no
model, under the same seed program, refinement, grading and wall-clock time, reached 1.4548561150, inside the model
seeds' range. Before refinement, the model's families were clearly better: in two of three seeds, 18 and 19 of them beat
the seed by more than the noise floor, against 0 of 136 for the control. Refinement over every free height turns any
reasonable start into one of many different local optima near 1.4545. The control ran about twice as many generations
(34 against 15–18; no model latency, a faster CPU), so at matched numbers of refinements the model is ahead in 3 of 3 pairs, but narrowly (2.5 × 10⁻³, 3.7 × 10⁻⁴ and 2.2 × 10⁻⁵), and after the same n = 2400 push all three model seeds are below the control's
1.4544561086 (by 0.9 × 10⁻⁴ to 5.1 × 10⁻⁴); with one control seed we treat this as suggestive only. Resolution adds about 5 × 10⁻⁴ per doubling and is slowing. Endpoint-singular terms
d^(−α) added as sub-grid structure did not lower the value alone; after a joint re-fit at n = 4800 they gained
4.7 × 10⁻⁶ over plain doubling. Closing the remaining 1.5 × 10⁻³ therefore needs a different search, not a finer grid.

**C(b), 21 Dec, later: a basin search to 1.4501433 (not a record).** A strategy drawn at random by a no-model control
of the search-program study [S] (explore at half resolution; splice and reverse segments; re-polish from very low
sharpness, β_min = 30; Metropolis acceptance; a population of two) escaped a converged optimum at n = 600 (1.4529597).
A search over that strategy's starts, seeds and constants (103 runs, about 11.6 CPU-hours, run by an AI coding agent)
found three distinct basin families at n = 600 near 1.4509-1.4510 from random 48-knot piecewise-linear starts.
Doubling the resolution twice with the method of Section 3.1 gives, for the best family, 1.4509104122 (n = 600),
1.4504238146 (n = 1200) and **C′ ≤ 1.4501433047** (n = 2400); the other two families reach 1.4501542776 and
1.4502419711 at n = 2400. Each value is certified by two independent exact checkers (big-integer Kronecker
substitution, and an NTT over primes below 2³¹ with a CRT bound). It is below the best C(a) certificate
(1.451299567, about 13 million cells) but 1.3 × 10⁻³ above the live Einstein Arena leaderboard (1.44881, read 21 Dec
2026), which our 19 Dec literature snapshot missed; so it is not a record. The gains per doubling halve, so these
basins level off near 1.4499-1.4500: better basins, not resolution, are needed. The search is classical (no
open-model credit), and a rerun of the first strategy reached the same basin but not the same value bit for bit.

**C(b), 22 Dec: below the live record.** Two changes found deeper basins. First, more budget on the configuration
that worked: one of 20 completed runs from random 48-knot starts at 4M units (b2_900004) reached 1.4495640646 at n = 600, and
1.4491011951 and **1.4487895753** at n = 1200 and 2400. Second, iterated deepening: re-hunting from inside that basin
with the same coarse-restart strategy (explore at n/2, reverse and mirror segments, re-polish from β = 30) found a
deeper sub-basin, deep600_1000005: 1.4492713496 at n = 600 and **C′ ≤ 1.4487828639** at n = 1200. Both are below
the live Einstein Arena leaderboard's best, 1.44881 (re-checked 22 Dec 2026; five decimals shown, so the margins are
at least 2.2 × 10⁻⁵ and 1.5 × 10⁻⁵), and below every other value we know of. Each value was certified by both exact
checkers with identical rationals and recomputed with the leaderboard's own formula. The first hunt's two largest
families turned out to be mirror images (R_b is reflection-invariant), so these basins all belong to one family. No
leaderboard construction was read. Pushes to n = 2400-9600 are running (float values near 1.44850 at n = 2400).

### 5.4 Problems B, D, F

**B (second autocorrelation), refined.** We started from the published 50,000-step construction of [1] (0.9610211),
cropped to its 31,745-step support. Doubling with a gentle 0.2% refill gave 0.9610341 (n = 63,490). Doubling again with
refill restarts from β = 3 × 10⁴ gave 0.9611894, and 480 s more gave 0.9613352 at n = 126,980, certified
C_B ≥ 0.9613352427. That is 3.1 × 10⁻⁴ above [1] and also above the 0.95918 of [3]. Each restart was still gaining about
2 × 10⁻⁵ when it was stopped, so this bound is not converged (a lead).

**D (minimum overlap), refined.** Starting from the 600-step function released by [3] (exactly 0.38087532322), 540 s of
continuation to n = 2400 certified M ≤ 0.3808728433. The exact fraction is in Appendix A. It is 2.5 × 10⁻⁶ below [3],
5.1 × 10⁻⁵ below the value in [1] (0.380924) and 5.4 × 10⁻⁵ below Haugland's classical 0.3809268534 [9]. From scratch,
480 s (40 random starts at n = 25, continuation to n = 1600) gave 0.3811245, which beats none of these. This is a
refinement of the previous best function, not a new one.

**F (distance ratios), from scratch.** In 240 s, multi-start annealing (1,768 starts for d = 2 and 1,641 for d = 3) with
the active-set polish certified 12.8892299077 for (2, 16) and 4.1657834746 for (3, 14). These are 3.6 × 10⁻⁵ and
6.6 × 10⁻⁵ below the values in [1]. The (2, 16) configuration is probably the same as the published one, converged
further. **TODO:** compare with the published coordinates, and obtain the later (3, 14) value of [13].

### 5.5 Problems G and H (no improvement)

**G, n = 12.** A tabu policy in the exact engine found 33 points from scratch in one hour (120 s promotion runs), equal to
the published record [1]. Across seeds, single-hour runs reached 32, 32, 33 and, in a later 2-hour control, 33 again. At
n = 11, three seeds all reached 30, against the record of 31. The records are rigid: an exhaustive check shows that +1 at
n = 12 needs at least 6 removals and 7 additions, so local moves from a record cannot improve it. **H.** Our exact integer
scorer confirms the published 164-point set (and the 112-point set on the 64 × 64 grid). The set is four-fold symmetric
and no single cell can be added to it. A tabu search for 165 points got down to 3 violating triples, not 0.

## 6. Compute

Everything ran on one Apple-silicon laptop CPU, with no GPU. Problem A: about 40 minutes for the chain to n = 42,208, then
50 and 90 minutes for the last two doublings, on one core (**TODO**: reconcile the 40-minute figure with per-step logs).
B: about 19 minutes. C(a): about 14 minutes for both readings. D: 9 minutes (refined) and 8 minutes (scratch). F: 4 minutes
per instance. E: a few CPU-minutes for the first construction (**TODO**: wall-clock for m = 1600, 5000 and 10,000). G: one
hour with 8 workers. Published LLM-driven results on the same problems used data-centre accelerators or paid model APIs
[1-4]. We do not claim a like-for-like comparison of cost.

## 7. Discussion: what the ceilings say

The gains on A, B, D and F are refinements in the fifth or sixth decimal, and they come from a stronger local optimiser
and finer resolution, not from a new mathematical idea. The value of these results is that they are certified, that they
are reproducible on a laptop, and that the ceilings are explicit. On A, three independent searches found one basin, and
continuation predicts its limit near 1.50273. A substantially better bound needs a construction outside it. On E the
picture is sharper. The basin limit is about 0.41037, the best possible upper bound by the existing method is about
0.41069, and the true constant lies in [0.410346, 0.410768]. Closing the window needs either new structure (beyond two
atoms one unit apart on top of a smooth profile) or an upper-bound argument that uses f ≥ 0 in physical space. The
unreviewed strictness argument is a first step in the second direction. On B the restarts had not converged. On C(b) the
classical recipe stalls above 1.4599, and a better family structure, not a better optimiser, was what moved it (Section
5.3; [S]).

## 8. Threats to validity

- **Literature cut-off.** We could not search literature after January 2026 for A and after November 2025 for E, nor
  later updates to the problem repository associated with [1] or to the releases of [3, 4]. **TODO:** search for work
  citing [6] and [5], and for "autocorrelation inequality", "Sidon", "minimum overlap" and "distance ratio" after these
  dates. Also check the repository's record tables and [13].
- **Checker independence.** Only A and E have a second checker. That checker was written by a separate AI agent given
  only the source papers, not by a person, and it runs on the same machine. Both checkers use the same knot reduction,
  which each justifies. B, C, D and F rely on our in-house verifiers, each with two internal exact computations.
- **Unreviewed proof.** The strictness argument for E was produced with AI assistance and is unreviewed (**TODO**:
  expert review). The certified upper bound 0.4107674882 does not depend on it.
- **Refinements.** A, B and D start from the best previously published constructions. TTT-style from-scratch results [3]
  are harder to obtain. Our from-scratch runs on A and D do not reach the previous records.
- **Single machine, few seeds.** Most records come from one run each. The C(b) comparison uses one seed per arm.
- **Problem readings.** For C, published values may refer to different readings (Section 2, **TODO**).

## 9. AI-assistance disclosure

AI coding agents (a closed frontier model) were used to implement most of the software, including some optimiser
designs. For example, the zero-refill L-BFGS for A was first written by such an agent, and the second checker was
written by a separately instructed agent from the source papers. The strictness argument for E was drafted with an AI
agent. The starting family for C(b) was proposed by an open 14B model inside the system of [S]. Every claimed bound is an
exact certificate that can be verified with the standard-library scripts below. The human author designed the
programme, chose the problems and the controls, checked the results, and is responsible for every claim in this paper.

## 10. Reproducibility

```
python scripts/eval/verify_6_2.py  data/constructions/6.2_record_n168832_int.json
python research/verification/p62.py data/constructions/6.2_record_n168832_int.json record
python scripts/eval/verify_6_3.py  data/constructions/6.3_medha_lbfgs_n126980_int.json
python scripts/eval/verify_6_4.py  data/constructions/6.4a_medha_lbfgs_n1600_int.json
python scripts/eval/verify_6_4.py  data/constructions/6.4b_medha_llm_hybrid_n1200.json
python scripts/eval/verify_6_4.py  data/constructions/6.4b_medha_llm32b_s11_n4800_edge.json   # C(b) <= 1.4538013501
python scripts/eval/verify_6_5.py  data/constructions/6.5_medha_n2400_from_ttt.json
python scripts/eval/verify_6_6.py  data/constructions/6.6_medha_lbfgs_m10000.json
python research/verification/p66.py data/constructions/6.6_medha_lbfgs_m10000.json
python scripts/eval/verify_6_50.py data/constructions/6.50_medha_scratch.json
python scripts/eval/verify_6_50.py data/constructions/6.50d3n14_medha_scratch.json
python research/verification/bs_control.py      # Barnard-Steinerberger control
python scripts/analysis/arcsine_6_6.py          # plain arcsine = 1/pi
```

The optimisers are `scripts/eval/lbfgs_6_{2,3,4,6}.py`, `opt_6_5.py` and `opt_6_50.py`, and each construction file
records its command line. Third-party constructions were read as data and never executed. **TODO:** the exact flags of
the A step at n = 42,208 (β to 10⁸) and of the E resample-restart steps; a CLI verifier for G; a tagged release with a
DOI.

## 11. Related work

Classical work on A includes the LP iteration of Matolcsi and Vinuesa [5], the closed form of Schinzel and Schmidt [8]
and the lower bound of Cloninger and Steinerberger [7]. On E, Barnard and Steinerberger [6]. On D, Haugland [9] after
Erdős [10]. LLM-driven program search began with FunSearch [11]. AlphaEvolve [2] and its mathematical follow-up [1]
catalogued and attacked the problems studied here. Later work refined their constructions with smaller open models [4] or
used test-time reinforcement learning [3]. PatternBoost [12] combined local search with transformers on discrete problems
like G. Our results complement these: with a strong classical toolkit and exact certification, several bounds move
further, and resolution sweeps show where improvement needs new structure.

## References

**TODO:** verify every entry and complete authors, venues and years.

[1] B. Georgiev, J. Gómez-Serrano, T. Tao, A. Z. Wagner. Mathematical exploration and discovery at scale. arXiv:2511.02864, 2025.
[2] A. Novikov et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. Google DeepMind, 2025.
[3] TTT-Discover (test-time training for discovery), 2026. **TODO** full entry.
[4] ThetaEvolve, 2025. **TODO** full entry.
[5] M. Matolcsi, C. Vinuesa. Improved bounds on the supremum of autoconvolutions. J. Math. Anal. Appl. 372 (2010).
[6] R. C. Barnard, S. Steinerberger. Three convolution inequalities on the real line with connections to additive combinatorics. arXiv:1903.08731.
[7] A. Cloninger, S. Steinerberger. On suprema of autoconvolutions with an application to Sidon sets. Proc. AMS (2017).
[8] A. Schinzel, W. M. Schmidt. **TODO** (2002).
[9] J. K. Haugland. The minimum overlap problem revisited. arXiv:1609.08000, 2016.
[10] P. Erdős. **TODO** (minimum overlap problem, 1955).
[11] B. Romera-Paredes et al. Mathematical discoveries from program search with large language models. Nature 625 (2024).
[12] F. Charton, J. S. Ellenberg, A. Z. Wagner, G. Williamson. PatternBoost: constructions in mathematics with a little help from AI. 2024.
[13] T. Berthold (FICO), improved max/min distance ratio configurations, June 2025. **TODO** full entry and value.

## Appendix A. Exact certificates

- A, n = 168,832: C_A ≤ 177937471606225894528 / 118407338379326150449 ≈ 1.502757126726 (rounded up 1.5027571268).
- A, n = 84,416: C_A ≤ 42021609166412792656 / 27962801171302385025 ≈ 1.502768228011.
- E, m = 10,000 (t = 7076/10000): C_E ≥ 88600224346416040844852369943162408838231183068560333844338291664486400 /
  215915695440057158531148252607790234960064728564741678448099991145808121 ≈ 0.410346381562 (rounded down).
- E, m = 5000 (t = 3389/5000): C_E ≥ 578286715188383605597284988169229623198795511091973495574981866090953933187973120000 /
  1409331769835741839552111326709130957190198296835117186115737285111973014591012265009 ≈ 0.410326885099.
- D, n = 2400: M ≤ 276268208542601040364681943 / 725355491768777504823705600 ≈ 0.3808728433 (rounded up).
- F(2,16): R ≤ 856636261870755120398300449026228224 / 66461399789245782831795481001511077 ≈ 12.8892299077.
- F(3,14): R ≤ 1384319004697497518790692925212325440 / 332306998946228906118717942946314897 ≈ 4.1657834746.
- C(b), n = 1200 (best): C′ ≤ 522673715747449886445074114027907658285056 / 360767461288361596641699781742987680437481
  ≈ 1.4487828639 (rounded up; `verify_6_4.py data/constructions/6.4b_medha_basin_deep600_1000005_n1200.json`).
- C(b), n = 2400: C′ ≤ 11696195346996053242896705715879733624832000 / 8065544494260646803925326370598843616648407
  ≈ 1.4501433047 (rounded up; `verify_6_4.py data/constructions/6.4b_medha_basin_r0071_n2400.json`).
- C(b), n = 4800 (earlier, structured search): C′ ≤ 13066843264656965215637192266976990623641600 / 8988052778937344104493528155725702820835761
  ≈ 1.4538013501 (`verify_6_4.py data/constructions/6.4b_medha_llm32b_s11_n4800_edge.json`).
- B, C(a): **TODO** paste the exact fractions printed by `verify_6_3.py` / `verify_6_4.py`.

## Appendix B. Open TODOs

1. Literature check after the cut-offs (A, E, all others), including [13] and the problem-repository tables.
2. Independent re-derivation for B, C, D, F.
3. Expert review of the strictness argument for E.
4. References for 1.45810 (C(b)) and for the readings of C; complete the bibliography.
5. C(b): multiple polish seeds; second-seed and iteration runs (`results/struct3`, `results/struct4`, in progress).
6. Exact fractions for B, C(a), C(b) in Appendix A.
7. Wall-clock for E (m = 1600, 5000, 10,000); reconcile the A chain time.
8. Missing optimiser flags; a CLI verifier for G; a DOI release; archive the `results/` logs.
9. Figures 1-4.
10. Compare F(2,16) with the published coordinates.

*Provenance (remove before submission): A, `docs/RESULTS_6_2.md`; E, `docs/RESULTS_6_6.md` and
`research/verification/upper_bound_6_6/`; B, C, D, F, the docstrings of `scripts/eval/lbfgs_6_3.py`, `lbfgs_6_4.py`,
`opt_6_5.py`, `opt_6_50.py` and the construction files' metadata; C(b) hybrid, `docs/results.html` and
`results/struct2/`; G and H, `docs/results.html` and `research/DISCOVERY_PLAN.md`.*

## Appendix: full experiment log

Every experiment, test and negative result, with outputs and commits, is listed in `research/EXPERIMENTS.md` (to be included as supplementary material).
