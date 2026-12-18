# A new lower bound for Problem 6.6: C ≥ 0.410346381562

*Medha, 16 December 2026. The construction and every number below are reproducible from this repository.*

## The problem

Let C₆.₆ be the smallest constant such that, for every f ∈ L¹(ℝ),

    min over 0 ≤ t ≤ 1 of ∫ f(x) f(x+t) dx  ≤  C₆.₆ · ‖f‖₁².

Any f certifies the lower bound C₆.₆ ≥ min_t g(t) / ‖f‖₁², where g(t) = ∫ f(x) f(x+t) dx. The problem comes from
additive combinatorics (difference bases). It is Problem 6.6 in Georgiev, Gómez-Serrano, Tao and Wagner, "Mathematical
exploration and discovery at scale" (2025), and Problem 6 of the AlphaEvolve problem repository.

## Result

| bound | source |
|---|---|
| 0.37 ≤ C₆.₆ ≤ 0.411 | Barnard and Steinerberger, "Three convolution inequalities on the real line with connections to additive combinatorics" (arXiv:1903.08731, Theorem 2) |
| ≈ 0.3793 | the true value of their construction: (π/4)/1.439². It is the stretched arcsine minus a quarter arcsine bump on [−1/4, 1/4]. Our scorer gives 0.37878 at 400 steps per unit |
| AlphaEvolve: no improvement | the direct-mode attempt exploited numerical integration ("impossibly high scores"); the repository lists Problem 6 as "worse than record" |
| **C₆.₆ ≥ 0.410326885099** | **this work (18 Dec 2026)**: 5065 steps of width 1/5000, continued from the m = 1600 construction |
| C₆.₆ ≥ 0.410238427767 | this work (16 Dec 2026): 3200 steps of width 1/1600, from scratch (scripts/eval/lbfgs_6_6.py) |

The gain is 0.0309 over the true value of the previous construction (0.0402 over the stated 0.37). It closes
98% of the gap between the previous lower bound and the upper bound 0.411.

## Certificate (current best)

`data/constructions/6.6_medha_lbfgs_m1600.json`: 3200 non-negative heights, steps of width 1/1600, from L-BFGS on a smoothed minimum
with zero-refill and continuation in m (`scripts/eval/lbfgs_6_6.py`, the method that set the 6.2 record). The bound is
attained at t = 1068/1600 and is the exact rational

    a rational with a 77-digit denominator

Check: `python scripts/eval/verify_6_6.py data/constructions/6.6_medha_lbfgs_m1600.json`

## Certificate of the first construction

The construction is `data/constructions/6.6_medha_m100.json`: 160 non-negative heights, f = Σ aᵢ·1[i/100, (i+1)/100),
support length 1.6. The bound is the exact rational

    538617360832808742339080769832433288400 / 1361129467683752920522035276318759279889 = 0.395713540571…

attained at t = 93/100. Check it with the Python standard library alone:

    python scripts/eval/verify_6_6.py data/constructions/6.6_medha_m100.json

Two exact computations agree:
1. g is a sum of triangle functions (one per pair of steps), so it is piecewise linear with knots at multiples of 1/100.
   The minimum over [0, 1] is therefore at a knot, where g(k/100) = (1/100) Σᵢ aᵢ a_{i+k}.
2. With no structural assumption, g(t) is computed from the exact overlap length of every pair of steps, at the
   minimising knot and at points between knots. It equals (1) at the knot and is higher between knots.

The problem's scorer (`medha/discovery/problems/min_autocorrelation.py`) is exact. Its tests include the cheat the paper
describes: a spiky function that scores an impossible 1.65 when t is sampled coarsely scores exactly 0 here. Any score
above the proven 0.411 is refused.

## How it was found

The paper's suggested setup, never run by its authors, was used: bounded step functions with fixed step sizes.
`scripts/eval/search_6_6.py` ran an optimiser on the exact objective:
- m = 50 steps per unit, from a flat start: 0.3895 in minutes;
- refined at m = 100: 0.39571 (the result);
- at m = 150: 0.3943, which needs more time.

A flat start at m = 100 stalled at 0.342, so coarse-to-fine continuation mattered, as it did for Problem 6.2. Total
compute was a few CPU-minutes on a Mac, with no GPU and no language model.

## Independent verification (16 Dec 2026)

A separate AI agent (a Claude subagent, not a person), given only the source papers and no access to this repository's code, re-derived the inequality from the source papers. Its own
checkers are kept in `research/verification/`.
- Problem 6.2: from the AlphaEvolve paper and Matolcsi-Vinuesa.
- Problem 6.6: from the AlphaEvolve paper and Barnard-Steinerberger.

Findings:
- **Both certificates CONFIRMED.**
  - Problem 6.2: the exact fraction 5292610860892323536000 / 3521870348350306081921, maximum at k = 46984. Two exact
    methods agree (big-integer Kronecker squaring, and limb-split int64 convolution). f*f on a t-grid five times finer
    than the knots, and direct integration at 261 points between knots, give 1.502784128147.
  - Problem 6.6: exact, with the minimum at t = 335/400. Direct integration at 16,401 values of t (including points
    between knots), and a plain sum on an x-grid 16 times finer, agree.
  - **The m = 1600 headline, re-checked 18 Dec 2026** with the referee's checker (`research/verification/p66.py`): exact
    bound 19027802012581002492873533340493444814613651064950625854288301451273410969600 /
    46382300449353867836462620123232384860239124149381009761617824686726492507667 ≈ 0.410238427767 at t = 1068/1600;
    direct integration at 64,401 values of t and a fine-grid correlation (dx = h/16) agree. CONFIRMED.
- **Controls reproduced:**
  - Matolcsi-Vinuesa n = 208: 1.509720150746.
  - Barnard-Steinerberger's construction, built from their formula: 0.37789 at m = 400, 0.37934-0.37949 at larger m.
    The plain arcsine gives 0.3218.
- **A rounding error, corrected.** The decimals first quoted were rounded the unsafe way: 1.5027841281 is below the exact
  value, and 0.409854295237 is above it. An upper bound must be rounded up and a lower bound down. They are now
  C₆.₂ ≤ 1.5027841282 and C₆.₆ ≥ 0.409854295236, and the verifiers round the safe way by construction.
- No ambiguity was found in either definition.

## Resolution, the way it climbed (scripts/eval/lbfgs_6_6.py, continuation by repeating every step)

| steps per unit | 50 | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|
| best bound (certified) | 0.406294 | 0.408331 | 0.409344 | 0.409854 | 0.410110 | **0.410238** |

Each doubling gains about half as much as the one before: 0.0020, 0.0010, 0.0005, 0.0003. That points to a limit near
0.4104, just below the proven upper bound 0.411. Supports from 1.2 to 2.0 converge to the same function: the optimum
uses about 1.01-1.03 units of support (two single-cell atoms exactly 1 apart), padded with zeros (corrected 18 Dec 2026; an earlier version said about 1.2).

## The upper bound, examined (16 Dec 2026, an agent's analysis; research/verification/upper_bound_6_6/)

- **The upper bound is exactly 1/(2(1+λ)) = 0.4107674882, with λ = −min sin(x)/x = 0.2172336.** Barnard and
  Steinerberger's own argument gives this; their 0.411 is a rounding up. It is certified exactly: rational arithmetic,
  a Taylor series for sin with an explicit tail bound, rounded up.
- **The constant is pinned to 0.41011 ≤ C₆.₆ ≤ 0.41077**, a window of 0.00066.
- **A negative result: their method cannot go lower.** Consider all g that are symmetric, non-negative, at least m on
  [0, 1], have a non-negative Fourier transform, and have ∫g = 1. These are exactly the properties the proof uses. An
  explicit such g, a trapezoid plus a narrow Laplace kernel, attains 0.41069. So no multi-frequency, rearrangement or LP
  dual-certificate strengthening of that argument can beat 0.41077. Lowering the bound needs a genuinely different
  argument that uses g = f*f̃ with f ≥ 0 (non-convex).
- **A strict inequality, C₆.₆ < 0.4107674882 (a second agent's proof, needs expert review).** No function attains the
  upper bound. The proof uses f ≥ 0 in physical space, which the LP-type relaxations ignore:
  - if the bound were attained, the deficit identity would force a single atom of mass √(λ/(1+λ)) = 0.42245;
  - a bathtub bound then caps the needed Fourier mass at 0.42076 < 0.42245, a contradiction;
  - the numerical step is certified in interval arithmetic;
  - compactness (Prokhorov) extends the contradiction to near-maximisers, so the inequality is strict but gives no
    explicit improvement.

  A quantitative version needs an inverse theorem: h-mass near lag 0 must come from a single cluster of f. That is
  open. Files: research/verification/upper_bound_6_6/strict/.
- **A second error in the AlphaEvolve paper's summary:** the Hardy-Littlewood rearrangement it describes is used for
  Barnard and Steinerberger's Theorem 1, not in the proof of this bound (Theorem 2).
- **Evidence, not proof, that C₆.₆ is very close to 0.41077.** The exact deficit identity
  ∫g − 2m(1+λ) = |f̂(ξ₀)|² + ∫h(1 − cos 2πξ₀t) has its second term shrinking with resolution: 5.7e-3, 2.1e-3 and 1.5e-3
  at 1/100, 1/400 and 1/800. Our 1/800 function already has the extremal shape: a mass at lag 0, and g flat at m on
  [0.2, 1].

## Scope

- **Literature after the AlphaEvolve paper (Nov 2025) and its repository has not been checked from here.** Search arXiv
  for later work on this inequality (Barnard-Steinerberger's three convolution inequalities, difference bases) before
  announcing it.
- **The discrepancy, resolved (16 Dec), from Barnard and Steinerberger's paper (research/paper/):**
  - Their definition is exactly ours: Theorem 2, min over 0 ≤ t ≤ 1, ‖f‖²_{L¹}, upper bound 0.411.
  - Their 0.37 construction is not the plain arcsine. It is the arcsine stretched by ε minus a quarter arcsine bump on
    [−1/4, 1/4] ("removing some L¹-mass in the middle"), with ∫f(x)f(x+t)dx ≥ π/4 for all t and ‖f‖₁ = 1.439.
  - The AlphaEvolve paper's summary ("an arcsine distribution with some epsilon modifications") omits the bump. The
    plain arcsine is worth only 1/π, which our analysis found (scripts/analysis/arcsine_6_6.py).
  - Their construction reproduces at 0.37878 under our exact scorer, and a test pins both values.
- The jump is large by the standards of these problems. That is plausible because the problem had not been searched in
  this way: its authors called numerical work "difficult", and AlphaEvolve's only attempt failed to a cheat. Still, the
  claim should be checked independently.

## Problem 6.59 in the same run (no new result)

The largest isosceles-free subset of the 100×100 grid stays at **164** (AlphaEvolve). The published 164-point set is
confirmed by our exact integer scorer, and so is the 112-point set on the 64×64 grid. It is exactly four-fold symmetric,
and no single cell can be added to it. Tabu search for 165 points reached 3 violating triples, not 0.

## 18 Dec 2026: C ≥ 0.410326885099 (m = 5000), certified twice

- **Construction:** `data/constructions/6.6_medha_lbfgs_m5000.json`, 5065 steps of width 1/5000 (support length 1.013).
  It was obtained by continuing the m = 1600 construction to m = 5000: resample, restart from a blunt smoothing
  (beta ≈ 30) with zero heights refilled, then sharpen. Polishing a repeated copy at high beta stalls.
- **Exact check (`scripts/eval/verify_6_6.py`):** C ≥ 0.410326885099, minimum at t = 3389/5000. Direct overlap
  integration agrees at the knot and is higher between knots.
- **The referee's checker (`research/verification/p66.py`):** the same exact fraction,
  578286715188383605597284988169229623198795511091973495574981866090953933187973120000 /
  1409331769835741839552111326709130957190198296835117186115737285111973014591012265009. Direct integration at 200,401
  values of t and a fine-grid correlation agree. CONFIRMED.
- **The discovery loop on its own:** started from the m = 1600 record with the seed program only (no model) and the
  promotion stage. It reached a certified 0.4103039113 in 7 generations (`results/discovery/6.6-control-warm-s1/`).
  So the discovery system with its seed beat the previous record as well. The m = 5000 value is the stronger of the
  two. Neither involved a language model.
- **Ceiling of this approach** (`results/investigate/p66/`):
  - The error falls as 1/m, and extrapolation gives about 0.41037 for this basin.
  - Of the gap to our upper bound 0.4107675 (unreviewed), about 24% is resolution: +4e-5 more needs the problem's
    5000 steps-per-unit cap raised. The other 76% needs a different construction or a lower upper bound.

## 18 Dec 2026, later: C ≥ 0.410346381562 (m = 10,000), certified twice

`data/constructions/6.6_medha_lbfgs_m10000.json` (10,130 steps of width 1/10000), continued from m = 5000 after the
problem's resolution cap was raised to 20,000. verify_6_6.py: C ≥ 0.410346381562, minimum at t = 7076/10000, with a
72-digit denominator. The referee's checker (written by a separate AI agent) gives the same exact fraction,
88600224346416040844852369943162408838231183068560333844338291664486400 /
215915695440057158531148252607790234960064728564741678448099991145808121. This matches the ceiling analysis's
prediction for raising the cap (+2e-5); the remaining limit for this basin is about 0.41037.

