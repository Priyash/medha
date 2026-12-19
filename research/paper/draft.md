> **Superseded (19 Dec 2026)** by two papers: `research/paper/draft_bounds.md` (certified bounds) and
> `research/paper/draft_system.md` (when open LLMs help). Kept unchanged below for its source tags.

# Strong classical baselines on AlphaEvolve's autocorrelation and grid problems: certified new bounds from a laptop

*Draft, 18 Dec 2026. Not for circulation. Every number carries a source tag (key below). Items marked **TODO** must be
resolved before submission. "Our arithmetic" marks a number computed here from tagged numbers.*

**Source keys.** [R62] `docs/RESULTS_6_2.md`; [R66] `docs/RESULTS_6_6.md`; [HTML] `docs/results.html`;
[PLAN] `research/DISCOVERY_PLAN.md`; [DIR] `research/DIRECTION_REVIEW.md`; [D-AE] `research/digests/alphaevolve.md`;
[D-TTT] `research/digests/ttt_discover.md`; [D-MATH] `research/digests/math_discovery_at_scale.md`;
[UB] `research/verification/upper_bound_6_6/` (`writeup.txt`, `strict/writeup.txt`); [V] `research/verification/`
(`p62.py`, `p66.py`, `bs_control.py`); [SCR] docstrings of `scripts/eval/{verify_6_2,verify_6_6,lbfgs_6_2,lbfgs_6_6,proposal_study}.py`;
[C660] `data/constructions/6.60_medha_n12_size33_scratch.json`; [CERT] `results/certify/*.log`; [P62] `results/push62/`;
[P660] `results/push660/*.log`; [PS] `results/proposal_study/summary.json`; [S14] `results/small14/L14_s1/report.json`;
[git:hash] a commit message. Files under `results/` are untracked run output (**TODO**: archive them with the release).

---

## Abstract

AlphaEvolve and its successors report new bounds on problems from Georgiev, Gómez-Serrano, Tao and Wagner's catalogue
using large language models (LLMs) at data-centre scale. We report what classical optimisation achieves on three of those
problems on one laptop (Apple-silicon CPU, no GPU). For the first autocorrelation inequality (Problem 6.2) we certify
C ≤ 1.5027682281, below AlphaEvolve V2's construction (1.5031635547 re-scored) and TTT-Discover's released construction
(1.5028628983) [R62]. For the minimum-over-shifts autocorrelation inequality (Problem 6.6), where AlphaEvolve had no
valid value and the best published construction is worth about 0.3793, we certify C ≥ 0.410326885099 [R66]. On
Problem 6.60 (no five points of [12]³ on a sphere or plane) a tabu search finds 33 points from scratch in an hour,
equal to AlphaEvolve's record [HTML, C660]. The tools are L-BFGS on smoothed objectives with zero-height refill and
continuation in resolution, and tabu search in a fixed exact engine. Every bound is an exact rational or integer
certificate, rounded in the safe direction, and re-derived by an independent checker. We also report a negative
result: an open-model (Qwen3 4B/8B/14B) program-evolution loop contributed nothing to these bounds, and we give the
measured causes. Comparisons of LLM discovery systems should report baselines of this kind.

## 1. Introduction

LLM-driven program search (FunSearch, AlphaEvolve, ThetaEvolve, TTT-Discover) has produced improved constructions on
many extremal problems. The mathematics follow-up to AlphaEvolve (arXiv 2511.02864) reports AlphaEvolve's outcome
problem by problem across a large catalogue [D-MATH]. Two questions are usually left open: how much of a gain comes from the LLM rather
than from the search scaffold and its numerical optimiser, and what a strong classical baseline achieves at a tiny
fraction of the compute. AlphaEvolve's own authors note that some of its wins "could likely also have been matched" by
traditional methods [D-MATH, L51-53].

We set out to build an open-model discovery loop on free and cheap GPUs [PLAN]. The records in this paper did not come
from that loop. They came from the optimisers we wrote as baselines and seed programs, some designed with AI coding
agents (a closed frontier model, outside the open-model system) [SCR: `lbfgs_6_2.py` "written by a parallel optimiser
agent"; HTML]. We report them as what they are: classical-optimisation results, certified exactly.

Contributions:
1. **Problem 6.2:** C₆.₂ ≤ 1.5027682281, a certified upper bound below every published construction we could re-score [R62].
2. **Problem 6.6:** C₆.₆ ≥ 0.410326885099, up from about 0.3793; the window is now 0.410327 ≤ C₆.₆ ≤ 0.4107674882 [R66].
   We also report an unreviewed proof that the upper bound is strict.
3. **Problem 6.60, n = 12:** 33 points from scratch in one hour on a laptop, equal to the record [HTML].
4. **A certification protocol:** exact rational arithmetic, safe-direction rounding, and a second checker written
   without access to our code [R62, R66, V].
5. **A negative result with diagnosis:** why a small-open-model loop added nothing, measured in a controlled study [HTML, PS, S14].

## 2. Problems

**Problem 6.2 (first autocorrelation inequality).** C₆.₂ is the largest constant such that, for every non-negative f
supported on [−1/4, 1/4], max_{|t|≤1/2} (f∗f)(t) ≥ C₆.₂ (∫f)². Any f certifies C₆.₂ ≤ R(f) = max(f∗f)/(∫f)². For a step
function with heights a₀…a_{n−1} on n equal cells, f∗f is piecewise linear with its maximum at a knot, so
R(a) = 2n·max_k (a∗a)_k / (Σa)² exactly [R62]. The best lower bound is 1.28 (Cloninger-Steinerberger) [R62]. Prior upper
bounds: π/2 (Schinzel-Schmidt 2002), 1.50972 (Matolcsi-Vinuesa 2010, n = 208), 1.50530 (AlphaEvolve, May 2025, n = 600),
1.50317 (AlphaEvolve V2, Dec 2025, n = 1319), 1.50314 (ThetaEvolve, refining V2), 1.50286 (TTT-Discover, Jan 2026,
n = 30,000, from scratch) [R62, D-TTT].

**Problem 6.6 (minimum over shifts).** C₆.₆ is the smallest constant with min_{0≤t≤1} ∫f(x)f(x+t)dx ≤ C₆.₆‖f‖₁² for all
f ∈ L¹(ℝ). Any f certifies C₆.₆ ≥ min_t g(t)/‖f‖₁², g = f ⋆ f̃ [R66]. Barnard and Steinerberger (arXiv:1903.08731,
Theorem 2) proved 0.37 ≤ C₆.₆ ≤ 0.411 [R66]. Their construction is not the plain arcsine: it is a stretched arcsine minus
a quarter-arcsine bump on [−1/4, 1/4], worth (π/4)/1.439² ≈ 0.3793. The AlphaEvolve paper's summary ("an arcsine
distribution with some epsilon modifications") omits the bump; the plain arcsine is worth only 1/π [R66;
`scripts/analysis/arcsine_6_6.py`]. AlphaEvolve's only attempt (direct mode) exploited numerical integration to reach
"impossibly high scores", and its repository lists the problem as "worse than record" [R66, D-MATH L893-895]. The
authors never ran their search mode on it [D-MATH L897-898].

**Problem 6.60 (no five on a sphere or plane).** Find the largest S ⊂ [n]³ with no five points on a common sphere or
plane. AlphaEvolve set the first bounds at n = 11 (31) and n = 12 (33) [D-MATH L3488-3489]. Scores are integers, checked
exactly over all 5-subsets.

## 3. Methods

### 3.1 Smoothed-objective L-BFGS for 6.2 and 6.6

The continuous problems are minimax (6.2) and maximin (6.6) over the autocorrelation. We use one recipe for both [SCR]:
- **Parametrisation** a = x², keeping heights non-negative, with an analytic FFT gradient.
- **Smoothing.** 6.2: a log-sum-exp of the normalised autoconvolution; 6.6: a soft minimum −(1/β)log Σ_k exp(−β r_k)
  over the knot values. β is raised geometrically (6.2: 3·10⁴ → 10⁶, then 10⁸ in a final polish) [R62].
- **L-BFGS** with memory 30 and backtracking [SCR].
- **Zero refill.** Under a = x² a zero height has zero gradient and never returns. Refilling zeros before optimising was
  the step that mattered: about 2% of the mean height took 1.51154 to 1.50739 in about a second, and was worth 0.004 at
  n = 800 [SCR, R62].
- **Restart cycles:** refill, a small multiplicative kick (0.3-2%), re-optimise from a lower β, keep if better [SCR, R62].
- **Continuation in resolution.** Repeating every height doubles n (or multiplies m) without changing R; the finer
  function then optimises further [SCR].
- **Gentle refill on restart at high resolution.** Doubling the n = 42,208 record with a 2% refill loosened its
  structure (1.502997, above the record); a 0.2% refill kept the structure and went below it [R62]. For 6.6, polishing a
  repeated copy at high β stalls; resampling to m = 5000 and restarting from a blunt smoothing (β ≈ 30) with zeros
  refilled, then sharpening, worked [R66].

Ideas we tested that did not help beyond high-β L-BFGS: a prox-linear minimax step and the Matolcsi-Vinuesa LP on the
top-K tight rows (TTT-Discover's near-tight-constraint idea) gained only 1.5×10⁻⁸ at n = 5276; Adam, Demyanov polish,
iterated local search and a structured CMA-ES were all weaker [R62].

**Starting points.** For 6.2 the record chain starts from AlphaEvolve V2's published n = 1319 construction, read as data
(none of its code was run) [R62]. From scratch the same optimiser plateaus near 1.5062 (certified 1.5061953 at
n = 25,600) [R62]. For 6.6 the chain starts from scratch (a flat start, continuation from m = 50) [R66].

### 3.2 Tabu search in a fixed exact engine for 6.60

A fixed engine maintains exact counts of degenerate (cospherical or coplanar) 5-subsets and exposes moves; a short policy
chooses them. The same engine runs in every experimental arm, and policies that tamper with it are rejected before
evaluation [PLAN, session 4]. The seed policy is conflict-driven tabu search at size best+1 with a min-blocking
constructor and 6-10-point rebuilds when stuck; it reaches 32 at n = 12 and 30 at n = 11 from scratch in about 40 s
[git:f6d1df4, HTML]. A first, feasible-only policy froze at its first maximal set, with 98% of proposals no-ops [HTML].

### 3.3 The discovery loop (for Section 6)

An AlphaEvolve-style loop: PUCT parent selection over an archive with islands, an LLM proposes a full rewrite or
SEARCH/REPLACE edits to a seed program, static checks and near-duplicate rejection, sandboxed time-budgeted evaluation
with exact scorers, and promotion runs for record attempts [PLAN]. Each arm has a seed-only control: the same loop with
every child replaced by the seed program and a fresh random seed [PLAN, session 2].

## 4. Certification

**Exact scoring.** For 6.2 the heights are stored as non-negative integers (24-bit for the record), so R is an exact
rational in Python integers; every convolution entry is below max(q)·Σq < 2⁶³, so an int64 convolution is also exact
[R62, SCR]. For 6.6, each float height is converted to its exact dyadic rational. g is piecewise linear with knots at
multiples of 1/m, so its minimum on [0, 1] is at a knot k/m with g(k/m) = (1/m)Σᵢ aᵢa_{i+k}. A second computation, with
no structural assumption, evaluates g from the exact overlap of every pair of steps at the minimising knot and between
knots; both must agree [SCR: `verify_6_6.py`]. For 6.60 every 5-subset is checked for a vanishing integer determinant of
the lifted points [C660; `medha/discovery/problems/no_five_sphere.py`].

**Safe rounding.** An upper bound is rounded up and a lower bound down. Our first quoted decimals were rounded the unsafe
way (1.5027841281 is below its exact value; 0.409854295237 above). The referee caught this; the verifiers now round
safely by construction [R62, R66].

**Independent re-derivation.** A separate AI agent (a Claude subagent, not a person), given only the source papers and no access to this repository's code, re-derived both inequalities
from the source papers and wrote its own checkers [R62, V]. For 6.2 it computes the autoconvolution exactly by two
methods (big-integer Kronecker squaring and a limb-split int64 convolution), then numerically by FFT on a 5× finer grid
and by direct integration at 261 values of t including off-knot points [V: `p62.py`]. For 6.6 it uses the knot formula
exactly and checks it by direct integration on a dense t-grid and a fine-grid correlation (dx = h/16) [V: `p66.py`].
Controls reproduce published values: Matolcsi-Vinuesa n = 208 gives 1.509720150746; Barnard-Steinerberger's construction,
rebuilt from their formula, gives 0.37789 at m = 400 and 0.37934-0.37949 at larger m; the plain arcsine gives 0.3218
[R62, R66, V: `bs_control.py`]. No ambiguity was found in either definition [R62].
**TODO:** state precisely who or what the referee was (a person, or a separately instructed AI agent session), since the
independence claim depends on it.

## 5. Results

### 5.1 Problem 6.2

**Table 1. Problem 6.2 upper bounds, every construction re-scored exactly by `verify_6_2.py` and rounded up [R62].**

| construction | n | C₆.₂ ≤ |
|---|---|---|
| Matolcsi-Vinuesa (2010) | 208 | 1.5097201508 |
| AlphaEvolve v1 | 600 | 1.5052939685 |
| AlphaEvolve v2 | 1319 | 1.5031635547 |
| ThetaEvolve 8B, refining AlphaEvolve v2 | 1319 | 1.5031324360 |
| ThetaEvolve 8B, from its own initial program | 200 | 1.5068026728 |
| TTT-Discover (gpt-oss-120b, from scratch) | 30,000 | 1.5028628983 |
| this work, from scratch | 25,600 | 1.5061953 |
| this work, refining AlphaEvolve v2 | 42,208 | 1.5027841282 |
| **this work, refining AlphaEvolve v2** | **84,416** | **1.5027682281** |

The record is the exact fraction 42021609166412792656 / 27962801171302385025, with the maximum at knot k = 93,340; the
referee's checker gives the same fraction, and its FFT and direct integration give 1.502768228011 [R62]. It is 3.95×10⁻⁴
below AlphaEvolve V2's construction, 9.5×10⁻⁵ below TTT-Discover's released construction, and 1.59×10⁻⁵ below our
n = 42,208 construction [R62]; it is 9.2×10⁻⁵ below TTT-Discover's printed 1.50286 (our arithmetic).

The resolution chain from AlphaEvolve V2's construction was 1319 (1.503159) → 2638 (1.502998) → 5276 (1.502882) →
10,552 (1.502825) → 21,104 (1.502801) → 42,208 (1.5027862, then 1.5027841 after sharpening β to 10⁸) → 84,416
(1.5027682) [R62]. The last step took 50 minutes on one core [R62].

**Structure.** After reflection, AlphaEvolve v1's, TTT-Discover's and our records share one large-scale shape on a
40-bin profile: an alternating comb of period about 0.05 on [0, 0.37], a near-empty stretch, a 2.5× bump near 0.57, a
long gap on [0.80, 0.95], and a large end spike (about 47× the mean height in ours, 112× in TTT-Discover's). They share
about 50 zero runs, and each autoconvolution is within 0.1% of its maximum over about 35% of its support [R62]. Three
different systems converged on the same macro-basin. Crossovers, interpolations, warps, spike rescaling, zero-pattern
transplants and refining TTT-Discover's construction at up to n = 120k all failed to go lower at the time (best
1.5027908) [R62]. Our 16 Dec reading that 1.5027841 was the bottom of the basin was wrong; a gentle restart at higher
resolution still pays [R62].

> **TODO (6.2, n = 168,832):** a further doubling with the same gentle restart is running ([P62] `n168832.log`). Its
> float objective was at 1.502757 after 5,000 s; this is **not certified and must not be cited**. Replace this box with
> the certified value (both checkers) or delete it.

### 5.2 Problem 6.6

**Table 2. Problem 6.6 lower bounds (certified unless noted).**

| bound | source |
|---|---|
| 0.37 stated; ≈ 0.3793 actual (0.37878 under our scorer at 400 steps/unit) | Barnard-Steinerberger [R66] |
| no valid value | AlphaEvolve (direct mode cheated) [R66, D-MATH] |
| 0.395713540571 (m = 100) | this work, first construction [R66] |
| 0.410238427767 (m = 1600) | this work [R66] |
| **0.410326885099 (m = 5000)** | **this work, both checkers [R66, CERT]** |
| 0.410346381563 (m = 10,000) | **TODO: pending second checker** (see box) |

The m = 5000 construction has 5065 steps of width 1/5000 (support length 1.013); the minimum is at t = 3389/5000 and the
bound is the exact fraction in Appendix A. The referee's checker gives the same fraction, and direct integration at
200,401 values of t and a fine-grid correlation agree [R66, CERT `c5000_referee.log`]. The gain over the previous
construction's true value is 0.0310 (our arithmetic: 0.410327 − 0.3793), closing about 98.6% of the gap between 0.3793
and the upper bound 0.4107674882 (our arithmetic). The discovery loop running the seed program alone (no model), warm-
started from the m = 1600 construction, independently certified 0.4103039113 in 7 generations [R66].

**Table 3. Resolution sweep for 6.6, certified bounds [R66].**

| steps per unit m | 50 | 100 | 200 | 400 | 800 | 1600 | 5000 |
|---|---|---|---|---|---|---|---|
| bound | 0.406294 | 0.408331 | 0.409344 | 0.409854 | 0.410110 | 0.410238 | 0.410327 |

Each doubling gains about half as much as the previous one, so the error falls as about 1/m; extrapolation gives about
0.41037 for this basin [R66]. Of the remaining gap to 0.4107675, about 24% is resolution and 76% needs a different
construction or a lower upper bound [R66]. Supports from 1.2 to 2.0 converge to the same function, which uses about
1.01-1.03 units of support, with two single-cell atoms exactly 1 apart [R66].

> **TODO (6.6, m = 10,000):** the referee's checker gives the exact fraction
> 88600224346416040844852369943162408838231183068560333844338291664486400 /
> 215915695440057158531148252607790234960064728564741678448099991145808121 ≈ 0.410346381563 at t = 7076/10000, with
> direct integration at 400,401 values of t agreeing [CERT `m10000_referee.log`]. `verify_6_6.py` had not finished
> (`m10000_verify.log` empty). When it confirms, promote this to the headline (round down: C₆.₆ ≥ 0.410346381563) and
> copy the construction from `results/push66/m10000.json` into `data/constructions/`. The scorer cap was raised to
> 20,000 steps per unit for this [git:664ddf7].

**Upper bound.** Barnard and Steinerberger's argument gives exactly 1/(2(1+λ)) with λ = −min sin(x)/x = 0.2172336282, i.e.
0.4107674882; their 0.411 is a rounding up. We certify this constant in rational arithmetic with an explicit Taylor
tail bound [R66, UB]. An explicit function class shows that any strengthening using only the properties their proof uses
(symmetry, non-negativity, g ≥ m on [0, 1], non-negative Fourier transform) cannot go below about 0.41069 [R66, UB]. A
further argument, produced by an AI agent and **not yet reviewed by an expert**, shows the bound is never attained, so
C₆.₆ < 0.4107674882 strictly: attainment would force a single atom of mass √(λ/(1+λ)) = 0.42245, and a bathtub bound,
certified in interval arithmetic, caps the available Fourier mass at 0.42076; compactness extends this to near-maximisers
without an explicit gap [R66, UB `strict/writeup.txt`]. We state it as a conjecture-grade claim pending review. We also
note that the AlphaEvolve paper attributes a Hardy-Littlewood rearrangement to this bound's proof; it is used for
Barnard-Steinerberger's Theorem 1, not Theorem 2 [R66].

### 5.3 Problem 6.60

**Table 4. Problem 6.60, n = 12 and n = 11, from scratch, one Mac.**

| arm | n = 12 | n = 11 | source |
|---|---|---|---|
| AlphaEvolve (record) | 33 | 31 | [D-MATH] |
| seed policy only (tabu), promotion 120 s, 1 hour | **33** (certified) | — | [HTML, C660] |
| seed policy only, 3 seeds | 32, 32, 33 | 30, 30, 30 | [P660] |
| Qwen3-8B 4-bit writing policies, same hour | 32 | — | [HTML] |
| Qwen3-14B 4-bit with fixes, 25-minute pilot | 32 | — | [S14] |

33 equals but does not beat the record. The records are rigid: an exhaustive check shows that +1 at n = 12 needs at
least 6 removals and 7 additions, so local moves from a record cannot improve it [PLAN, amendment 2]. Problem 6.59
(isosceles-free 100×100 grid) stays at AlphaEvolve's 164; our exact scorer confirms it and a tabu search for 165 reached
3 violating triples, not 0 [R66].

### 5.4 Compute

**Table 5. Compute, as reported.**

| system | compute reported | source |
|---|---|---|
| AlphaEvolve | "thousands of LLM samples"; evaluations of up to ~100 compute-hours per candidate; no per-problem samples, times, tokens or dollars | [D-AE L90, L425-426] |
| AlphaEvolve maths | 6.2 beaten "with the cheapest model for a few USD"; 2-20 CPU threads; isosceles grid "a few days" | [D-MATH L312-314, L278-288, L3454-3455] |
| ThetaEvolve | 33-51k programs on 8×A100 | [DIR, citing its Table 2] |
| TTT-Discover | gpt-oss-120b, 50 steps × 512 rollouts; about $500 per run; ≈0.49B tokens per run (digest's arithmetic) | [D-TTT L285-298] |
| this work, 6.2 | one CPU core: about 40 min for the chain to n = 42,208 plus 50 min for n = 84,416; no GPU, no LLM | [R62] |
| this work, 6.6 | CPU only, no LLM; first construction in a few CPU-minutes | [R66] |
| this work, 6.60 | one hour on a Mac CPU, no LLM | [HTML] |

**TODO:** record wall-clock for the 6.6 m = 1600 and m = 5000 runs (not in the docs), and reconcile the 6.2 "about 40
minutes" statement in [R62] with the per-step times, before quoting a total.

## 6. The open-model loop: a negative result and its causes

**What happened.** Session 1 (Qwen3-4B, Kaggle 2×T4, 54 generations, 11.5 GPU-hours) reached only 1.56361 on 6.2 from
scratch [R62]. The seed-only control from scratch (8 CPU workers, 200 min, 1,672 programs, all valid) reached a certified
1.5147583526 and was flat after about 20 generations [PLAN, HTML]. On 6.60, Qwen3-8B writing policies for an hour reached
32 against the seed-only 33; 29% of its programs were valid, and 21 of 48 repeated an earlier program [HTML]. No record in
this paper is credited to an open model [HTML].

**A controlled proposal study** [SCR `proposal_study.py`; PS]. Same parent (the 6.60 seed policy), same prompt context,
one factor changed per arm; valid candidates are run at n = 12 from scratch for 30 s on fixed seeds (seed policy mean 31.5
on those seeds).

**Table 6. Qwen3-8B 4-bit proposal study (final summary, [PS]).**

| arm | n | valid | near-duplicates | mean size of valid |
|---|---|---|---|---|
| A full rewrite, T = 0.7 | 12 | 58% | 33% | 31.57 |
| B SEARCH/REPLACE edits | 12 | 50% | 42% | 31.5 |
| C temperature 1.0 | 12 | 58% | 25% | 31.79 |
| D thinking on (4,096 tokens) | 8 | 38% | 38% | 31.33 (2 truncated) |
| E minimal prompt, no examples | 12 | 92% | 0% | 23.5 |

**TODO:** [HTML] shows an earlier ~50-sample snapshot (A 55/36, B 45/45, C 60/30, D 38/38, E 80/0, E mean 27.5). Use one
snapshot consistently and commit the samples file.

The model copies the example programs it is shown (every near-copy was an exact copy of one) and nudges a constant; its
stated idea often does not match its code; the same prompt returns nearly the same answer; thinking mode costs 140-220 s
per answer without adding substance; without examples it stops copying but writes worse code [HTML]. No proposal beat
the seed [HTML].

**Qwen3-14B with fixes** [S14; PLAN amendment 3]. With idea summaries instead of copyable code, a different search
direction per child, rewriting one named function at a time, safe engine helpers and prose guidance (`--small-model`,
[git:c5c9262]), a 25-minute pilot made 16 proposals: 11 valid (69%), 0 near-duplicates among the 13 with code, best 32 at
n = 12 [S14]. One child graded 1.95 above the seed's grade (260.72; noise floor 1.0) on the benchmark seeds [S14]; on
fresh seeds it tied the seed. **TODO:** the fresh-seed re-evaluation is not in the repository; commit it. The registered
2-hour 14B-vs-control pair [PLAN amendment 3] has not reported.

**Table 7. Measured causes of failure and the fixes [HTML; git commits as tagged].**

| cause | evidence | fix |
|---|---|---|
| fitness ties, no learning signal | in the 6.2 control, 95% of 1,672 children tied their start exactly; PUCT expanded the newest generation 98.7% of the time | grade each program as a search method on a fixed benchmark with fixed seeds (6.6: a good program grades 0.4041 vs 0.2822 for a useless one) [git:ba1209e] |
| strawman seed (6.60) | the first policy froze at its first maximal set; 98% no-op proposals | strong tabu seed and control [git:f6d1df4] |
| truncation | the 6.6 seed is about 3,200 tokens and full rewrites were cut at 2,048; small-model edits were 99.7-100% copies | short policy blocks (~600 tokens), edits only, near-duplicate rejection, objective in the prompt [git:fb69fbc] |
| grading saturation | every control child within 0.02 of the seed on small cases | harder benchmark: n = 10, 11, 12 × 3 seeds, 6 s [git:6e78153] |
| timing-dependent grading | grades use wall-clock budgets with a speed tie-break; seed grade sd 0.6 | noise floor 1.0; wins must exceed it [git:6e78153, ba1209e] |
| throughput | Qwen3-8B 4-bit on a Mac makes about 70-100 proposals an hour | large-model serving; paid arm planned [HTML] |
| silent failures | a Mac MLX server thread died and 2,195 empty answers went unnoticed | stop after 40 failed calls in a row [git:79801ae] |

**Lessons.** (1) Report a seed-only control at equal compute; without it, a loop that wraps a strong optimiser looks
like discovery. (2) The basin matters more than the optimiser: the same L-BFGS plateaus at 1.5062 from scratch and
passes the record from AlphaEvolve's construction [R62]. (3) Small models in this regime copy context; give them ideas,
not code. (4) A selection signal needs grading of programs, not of the single construction they return. An external
review estimated a 2-20% chance of an LLM-credited record [HTML]; our own estimate for the 6.60 track was about 12% [DIR].

## 7. Limitations and threats to validity

- **Novelty is unchecked after the cut-off.** No search from this machine covered literature after January 2026 (6.2)
  or after November 2025 (6.6), or later updates to the AlphaEvolve problem repository [R62, R66, HTML]. **TODO:** search
  arXiv for papers citing arXiv:1903.08731 and for "autocorrelation inequality"/"Sidon" after Jan 2026; check the
  repository's record tables and TTT-Discover's releases.
- **The strict upper-bound proof is unreviewed** and machine-produced; the certified upper bound 0.4107674882 does not
  depend on it [R66, UB]. **TODO:** expert review.
- **The 6.2 result is a refinement**, as ThetaEvolve's was; TTT-Discover's record came from scratch, which is harder. The
  gain is a stronger local optimiser and finer resolution, not a new idea, and it is in the fifth decimal [R62].
- **Single-machine, single-seed runs.** Our records come from one run each on one laptop; we report no variance. The
  6.60 seed-only runs reached 33 in one of three seeds [P660].
- **Checker independence.** Both checkers implement the same knot reduction (justified in each) and run on the same
  machine; the second was written without our code [V]. See the referee TODO in Section 4.
- **AI involvement outside the open-model system.** Some optimisers and analyses were designed by AI coding agents using
  a closed frontier model [SCR, HTML]. The claims are about the certified constructions, not about who wrote the code.
- **Untracked artefacts.** Several supporting logs live in git-ignored `results/` [CERT, P62, PS, S14].

## 8. Reproducibility

Certificates (standard library suffices; numpy for speed):

```
python scripts/eval/verify_6_2.py data/constructions/6.2_record_n84416_int.json
python research/verification/p62.py data/constructions/6.2_record_n84416_int.json record
python scripts/eval/verify_6_6.py data/constructions/6.6_medha_lbfgs_m5000.json
python research/verification/p66.py data/constructions/6.6_medha_lbfgs_m5000.json
python research/verification/bs_control.py                       # Barnard-Steinerberger control
python scripts/analysis/arcsine_6_6.py                           # the plain-arcsine discrepancy
python -m pytest -q tests/test_discovery.py tests/test_discovery_problems.py
```

For 6.60, `degenerate_quintuples(points)` in `medha/discovery/problems/no_five_sphere.py` returns 0 for the points in
`data/constructions/6.60_medha_n12_size33_scratch.json`. **TODO:** add a one-line CLI verifier for 6.60.

Optimisers (6.2 chain from AlphaEvolve V2's n = 1319 construction; flags from [R62]):

```
python scripts/eval/lbfgs_6_2.py --init <AlphaEvolve n=1319> --n 5276 --seconds 600 --polish 30 --fill 0 \
    --kick 0.005 --cycles 1000 --iters 1000 --bmin 3e4 --seed 2 --out r5276.json
python scripts/eval/lbfgs_6_2.py --init r5276.json --n 21104 --seconds 900 --polish 30 --fill 0 \
    --kick 0.005 --cycles 1000 --iters 1000 --bmin 3e4 --seed 0 --out r21104.json
python scripts/eval/lbfgs_6_2.py --init <n=42208 record> --n 84416 --bmin 300 --fill 0.002 --cycles 400 \
    --kick 0.003 --cbeta 3000 --out r84416.json
python scripts/eval/lbfgs_6_6.py --m 50 --support 1.6 --seconds 120 --seed 0 --out r50.json
python scripts/eval/lbfgs_6_6.py --init data/constructions/6.6_medha_m100.json --m 200 --seconds 600 --out r200.json
```

**TODO:** the exact flags for the 42,208 step (β to 10⁸) and the 6.6 m = 1600 → 5000 resample-and-restart are not in
the docs; the latter used `results/investigate/p66/` scripts. Record them, and tag a release with a DOI.

Files: constructions `data/constructions/6.2_record_n{21104,42208,84416}_int.json`, `6.2_medha_lbfgs_n25600_int.json`,
`6.2_matolcsi_vinuesa_n208.json`, `6.6_medha_lbfgs_m{100,400,800,1600,5000}.json`, `6.6_medha_m100.json`,
`6.60_medha_n12_size33_scratch.json`; third-party constructions (AlphaEvolve repository, ThetaEvolve, TTT-Discover) were
read as data and never executed [R62, HTML]. Registrations and amendments, written before each run: [PLAN].

## 9. Related work

**FunSearch** evolved 10-20-line functions with small models over millions of samples [D-AE L60-62, D-MATH]. Ellenberg
et al.'s re-implementation found model cost and effectiveness weakly correlated in its setting [DIR]. **AlphaEvolve**
evolves whole programs with Gemini, using thousands of samples and long evaluations, and reports no per-problem compute
[D-AE]. Its mathematics follow-up reports results problem by problem, notes that cheating is common (6.6), that the cheapest
model was most cost-effective on 6.2, and that 6.6 was never run in search mode [D-MATH]. **ThetaEvolve** (open 8B
model) improved AlphaEvolve V2's 6.2 construction by refining it, with 33-51k programs on 8×A100 [R62, DIR].
**TTT-Discover** trains gpt-oss-120b at test time with an entropic objective and PUCT reuse; it set 1.50286 on 6.2 from
scratch with a prompt describing the Matolcsi-Vinuesa LP, at about $500 per run; its Qwen3-8B run reached 1.50525
[D-TTT]. Classical work on 6.2 includes Matolcsi-Vinuesa's LP iteration [R62]; on 6.6, Barnard-Steinerberger [R66]. For
6.60, PatternBoost (Charton et al.) set earlier records with local search and is the natural strong control [DIR].
**TODO:** add full bibliographic entries; the FunSearch Nature paper and PatternBoost are not yet digested [DIR].

## 10. Conclusion

On three AlphaEvolve showcase problems, standard numerical optimisation and tabu search on one laptop, with exact
certificates, matched or passed the best published LLM-driven results: a new upper bound on C₆.₂, a 0.031 jump in the
lower bound on C₆.₆ that leaves a window of 4.4×10⁻⁴ (our arithmetic), and the 6.60 record at n = 12 reproduced from
scratch in an hour. The open-model loop we built did not contribute, and we measured why. Claims that an LLM discovered
a construction should be tested against a seed-only control at equal compute and against strong classical baselines.

---

## Appendix A. Exact certificates

- 6.2, n = 84,416: C₆.₂ ≤ 42021609166412792656 / 27962801171302385025 ≈ 1.502768228011 (rounded up: 1.5027682281) [R62].
- 6.2, n = 42,208: C₆.₂ ≤ 5292610860892323536000 / 3521870348350306081921 = 1.502784128146… [R62].
- 6.6, m = 5000 (t = 3389/5000): C₆.₆ ≥
  578286715188383605597284988169229623198795511091973495574981866090953933187973120000 /
  1409331769835741839552111326709130957190198296835117186115737285111973014591012265009 ≈ 0.410326885099 [R66, CERT].
- 6.6, m = 1600 (t = 1068/1600): 19027802012581002492873533340493444814613651064950625854288301451273410969600 /
  46382300449353867836462620123232384860239124149381009761617824686726492507667 ≈ 0.410238427767 [R66].

## Appendix B. Open TODOs

1. 6.2 n = 168,832: certify with both checkers or drop (Section 5.1).
2. 6.6 m = 10,000: finish `verify_6_6.py`; promote; commit the construction (Section 5.2).
3. Literature check after Jan 2026 (6.2) and Nov 2025 (6.6), and the AlphaEvolve repository tables (Section 7).
4. Expert review of the strict-inequality proof (Section 5.2).
5. Identify the referee (human or agent) (Section 4).
6. 14B fresh-seed re-evaluation file; registered 2-hour 14B pair result (Section 6).
7. Reconcile the proposal-study snapshots (Section 6).
8. Compute accounting for 6.6 runs and the 6.2 total (Section 5.4).
9. Missing optimiser flags (42,208 polish; 6.6 resample-restart); 6.60 CLI verifier; DOI release (Section 8).
10. Bibliography; figures (6.6 resolution sweep with 1/m extrapolation; 6.2 macro-basin profile).
