# A lower bound for Problem 6.6: C ≥ 0.395713540571 (comparison with the literature on hold)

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
| 0.37 ≤ C₆.₆ ≤ 0.411 | Barnard and Steinerberger, "Three convolution inequalities on the real line with connections to additive combinatorics" (an arcsine density with epsilon modifications; the upper bound by a Fourier argument) |
| AlphaEvolve: no improvement | the paper reports its direct-mode attempt exploited numerical integration ("impossibly high scores"); the repository lists Problem 6 as "worse than record" |
| **C₆.₆ ≥ 0.395713540571** | **this work (16 Dec 2026)**: a 160-step function of step width 1/100 |

The gain is 0.0257, which closes 63% of the gap between the previous lower bound and the upper bound 0.411.

## Certificate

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

## Scope

- **Literature after the AlphaEvolve paper (Nov 2025) and its repository has not been checked from here.** Search arXiv
  for later work on this inequality (Barnard-Steinerberger's three convolution inequalities, difference bases) before
  announcing it.
- **The discrepancy, checked (16 Dec): the comparison with 0.37 is on hold.** Under the problem as the paper states it,
  the arcsine density cannot give 0.37:
  - with support exactly [-1/2, 1/2], the overlap at t = 1 vanishes and the bound is 0;
  - stretched by one step (support 1.005 or 1.0025), the exact step scorer gives 0.3245 or 0.3226; stretched further,
    0.3170 (1.02) and 0.3035 (1.1);
  - a high-accuracy integral of the continuous arcsine (singularities removed by substitution, Gauss-Legendre) gives
    ratios falling monotonically to 1/π = 0.31831 as t → 1. The best stretch over all support lengths in [1, 2] is 0.31863.

  So the paper's summary of Barnard and Steinerberger (an arcsine with epsilon modifications giving 0.37) is
  inconsistent with its own statement of the problem. Either their theorem uses a different normalisation or range of
  t, or the 0.37 comes from another construction.

  Our bound C ≥ 0.3957135 is valid for the inequality exactly as the AlphaEvolve paper states it. Whether it improves
  on 0.37, and whether 0.411 is the matching upper bound, depends on Barnard and Steinerberger's exact theorem, which
  must be read before any claim. Script: scripts/analysis/arcsine_6_6.py.
- The jump is large by the standards of these problems. That is plausible because the problem had not been searched in
  this way: its authors called numerical work "difficult", and AlphaEvolve's only attempt failed to a cheat. Still, the
  claim should be checked independently.

## Problem 6.59 in the same run (no new result)

The largest isosceles-free subset of the 100×100 grid stays at **164** (AlphaEvolve). The published 164-point set is
confirmed by our exact integer scorer, and so is the 112-point set on the 64×64 grid. It is exactly four-fold symmetric,
and no single cell can be added to it. Tabu search for 165 points reached 3 violating triples, not 0.
