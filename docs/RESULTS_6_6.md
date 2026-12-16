# A new lower bound for Problem 6.6: C ≥ 0.395713540571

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
- **A discrepancy to resolve.** The arcsine density exactly as the paper states it scores only about 1/π ≈ 0.32 under
  this definition, so the published 0.37 depends on the "epsilon modifications" the paper does not spell out. Confirm
  the definition against Barnard and Steinerberger's paper, especially the range 0 ≤ t ≤ 1 and the L¹ normalisation,
  before comparing bounds.
- The jump is large by the standards of these problems. That is plausible because the problem had not been searched in
  this way: its authors called numerical work "difficult", and AlphaEvolve's only attempt failed to a cheat. Still, the
  claim should be checked independently.

## Problem 6.59 in the same run (no new result)

The largest isosceles-free subset of the 100×100 grid stays at **164** (AlphaEvolve). The published 164-point set is
confirmed by our exact integer scorer, and so is the 112-point set on the 64×64 grid. It is exactly four-fold symmetric,
and no single cell can be added to it. Tabu search for 165 points reached 3 violating triples, not 0.
