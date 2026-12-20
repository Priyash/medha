# Targets in Tao's optimization-constants repository (scan of 20 Dec 2026)

Source: the local copy of teorth/optimizationproblems in `data/constructions/optimizationproblems/` (third-party data,
read only). I read all 149 `constants/*.md` pages (headings, bound tables, last rows, dates, contributors), the README
table and `progress.md` (counts of logged bound changes per constant and side). I made no runs. The values below are
the page values as of the copy. Asterisked values (*) are unreplayed claims.

## How the field looks

- Most constants with a computable certificate are now polished to 1e-8 or better by a small number of very active
  contributors (Tir2026-*, NW2026-*, Pin2026*, Kaw2026-*, Du2026-*). Typical examples are 1a-1d, 4a, 4b, 9a, 13a, 13b,
  22c, 49a, 89a-d, 93a, 97a and 98a, each with 10 to 50 entries, many from November and December 2026. These are not soft.
- Many others are proofs, not constructions (exponents in analytic number theory, the KLS constant, Marton's
  conjecture, and so on), or they are solved (2a, 3d, 11a/b, 19a, 20a, 32a, 34a, 35a, 44a, 48a, 54a, 67a, 69a, 73a, 92a).
- The soft spots are the **construction side of a constant whose other side gets all the attention**. A clear example
  is Korenblum: ten lower-bound certificates in 2026, but the upper bound is an example from 2008. Another soft spot is
  a construction bound that no one has revisited since the AI-assisted rush began (Komlós lower bound, 2023).
- Our record so far covers 1a (= our 6.2), 1b (6.5), 1c (6.6, Barnard-Steinerberger) and 1d (6.4). The ring-loading
  scorer for 95a already exists as our problem 6.61 (`medha/discovery/problems/ring_loading.py`, exact,
  meet-in-the-middle, m <= 26). 6.42 is 3d, which is now solved (= 2).

Softness criteria: (a) the bound comes from an explicit computable construction; (b) few or old improvements on that
side; (c) the exact scorer is simple; (d) there is a real gap between the bounds; (e) it fits L-BFGS/continuation,
tabu search, or sketch-and-fit.

## Ranked top 10

| # | Id | Name | Side | Current value (source, date) | Other side | Activity on this side | Construction type | Scorer effort | Why promising |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 68a | Korenblum's constant | upper | 0.6778994 (C. Wang, Integral Equations Operator Theory 61, 2008; "numerical") | 0.527551* (Tir2026-68a-v2); 0.4263 without an asterisk | 1 non-trivial entry since 2008; 0 progress-log entries on the upper side (the lower side has 9 entries, all 2026) | explicit pair of analytic functions (f, g) on the disc: \|f\| <= \|g\| on the annulus c < \|z\| < 1 but \|\|f\|\|_Bergman > \|\|g\|\|; this gives kappa < c | 1-2 days (exact, see plan) | The only explicit-construction bound in the repository that is both old and untouched during the 2026 rush. The gap is 0.15. The problem is low-dimensional and family-shaped, so it suits sketch-and-fit well. The 2008 value may never have been exactly certified. |
| 2 | 24a | Komlós discrepancy constant | lower | 1 + sqrt(2) = 2.41421 (Kunisky, SIAM J. Discrete Math. 37(2), 2023) | 6.8386 (6.838323*) | 2 rows; no change since 2023 (the upper side has 8 log entries) | finite real matrix with unit-norm columns; disc = min over signs x of \|\|Ax\|\|_inf | < 1 day: enumerate 2^n signs (n <= ~24), exact rationals; compare (t-1)^2 > 2 | Pure construction with a trivial exact scorer and no polishing crowd. The max-min structure fits "assignment + convex program" (see plan). The page only speculates that 1 + sqrt(2) is sharp. |
| 3 | 95a | Schrijver-Seymour-Winkler ring loading | lower | 9/8 (Maks23, AlphaEvolve repo issue 12, 8 Oct 2026, m = 14, entries in (1/16)Z) | 19999/16000 verified; 24405/19604 = 1.2449* | 5 rows, 3 of them in Oct 2026; 9/8 was found independently three times at m = 12-15 | finite instance (u_i, v_i), i <= m | **done** (our 6.61 scorer, exact, m <= 26) | The scorer and a seed pipeline already exist. Rivals capped m at about 15 (AlphaEvolve's verifier at 18); ours reaches 26. Repeated rediscovery of 9/8 at small m suggests a small-m plateau, not the true value. Gap 0.12. |
| 4 | 10c | Spencer discrepancy constant | lower | 5/sqrt(8) = 1.767767 (H2026, 8x8 {-1,0,1} Hamming-code matrix) | 2.8925 (2.698619*) | 6 rows, all 2026; impossibility is proved for n <= 12 (real entries) and for n = 13 (ternary entries) | n x n matrix with entries in [-1, 1] | < 1 day (same engine as 24a; 2^n enumeration) | The page states that real-entry matrices at n = 13, and real or ternary ones at n >= 14, are open. Real entries remove the parity and covering-code obstruction, which is exactly what an LP-based search exploits. Thresholds: t_13 = 6.374, t_14 = 6.614, t_16 = 7.071. This side is crowded, though. |
| 5 | 26a | Bohnenblust-Hille constant on the Boolean cube | lower | 2 (ADGP2025, address functions, limit d -> infinity) | infinity | 1 row; fixed-degree notes Kos2026 and Kaw2026 (18 Dec 2026) show that {0, +-1}-valued f cannot beat 2 | degree-d real polynomial on {+-1}^n; ratio (sum \|c_S\|^p)^(1/p) / max\|f\|, p = 2d/(d+1) | 1 day: 2^n enumeration for the sup, rigorous interval arithmetic for the p-norm | One function with ratio > 2 at any fixed d is a new record. The value set must be non-ternary, which suits continuous optimisation. The page says a construction above 100 would be "genuinely interesting". The universality conjecture (for the multilinear 26b) suggests 2 might be sharp. |
| 6 | 3c | 4-slope Kakeya sum-difference constant | upper | 7/4 (Katz-Tao 1999) | 1.674894211 (12 entries, 2026) | 0 entries since 1999 | **proof**: a weighted entropy inequality H(X-Y) <= a H(X) + b H(Y) + c H(X+Y) + d H(X+2Y), certified by an exact LP over Shannon/copy-lemma inequalities | 3-5 days (entropy LP with linear-dependency constraints, exact rational dual) | The same route just moved 3a (Tir2026-3a-v2) and 3b (Eriksson, 12 Dec 2026). It is untouched for 3c, and the certificate is a finite rational vector. This is not a construction, so the fit is weaker. |
| 7 | 5b | Sidon subsets of (4,5)-sets (Erdős #757) | upper | 5/9 (EPD26 + OPL26, Nov 2026, Lean) | 7/13 verified; 29/53* | 4 rows; active in Nov-Dec 2026 | a single finite (4,5)-set A with h(A)/\|A\| < 5/9 is already a new upper bound | 2-3 days (the (4,5) check is O(n^4); the exact maximum Sidon subset needs an ILP/B&B with an exhaustive certificate) | It suits tabu search, and the self-similar 5/9 family suggests sketch-and-fit families. The window is narrow: [29/53, 5/9) if 29/53* holds, so you need roughly n >= 40. |
| 8 | 37a | Degree-sensitivity exponent | lower | log_3 6 = 1.63093 (Kushilevitz function, HKP2011) | 2 | 0 entries since 2011 | Boolean function f; exponent log s(f) / log deg(f) | hours (Möbius transform for the degree, brute force for the sensitivity, n <= ~20) | The scorer is trivial and the bound is a single explicit function. But this is the famous "Kushilevitz barrier": low probability, high payoff, and a natural LLM-family target (compositions, symmetric and affine-structured functions). |
| 9 | 27b | Maximum chromatic number of biplanar graphs | lower | 9 (Sulanke, via Gardner 1980) | 12 | 0 entries | a 10-chromatic graph whose edges split into two planar graphs | 2 days (two planarity tests, plus SAT UNSAT for 9-colouring with a DRAT proof) | The certificate is old, simple and exact. But Ringel's earth-moon problem has been searched with SAT for years, so the probability is low. |
| 10 | 102a | Packing density of regular tetrahedra | lower | 4000/4671 = 0.856348 (Chen-Engel-Glotzer, 2010) | 1 - 2.6e-25 | 0 entries since 2010 | periodic packing (lattice + a few tetrahedra per cell) | 3+ days (exact rational separating-axis overlap checks over the periodic cell) | It is an explicit construction and 16 years old, but the 2010 race (Torquato-Jiao, Kallus-Elser-Gravel, Chen et al.) explored it hard. It suits L-BFGS with continuation over the cell parameters. Low probability. |

Considered and set aside (each is crowded, a proof, or conjectured sharp with heavy prior search): 98a (25 entries,
step-density-like but very active), 49a, 9a, 4a, 4b, 3a/3e lower, 89a-d (Ramsey multiplicity step graphons, very
active), 93a and 97a (Fourier witnesses, polished), 13a/13b (convex covers, active), 22a-c, 41b lower (Romik's ODE
shape, believed locally optimal), 99a (7/20 is now claimed on both sides), 20b lower (simplex, conjectured extremal),
29a, 36a, 40a, 102b-d (lattice packings conjectured optimal), 70a (needs positioning theory, not a finite certificate)
and 94a lower (an adversary tree).

## Three recommended first targets

The common thread: 24a, 10c and 95a are all **max over constructions of min over 2^n sign patterns of max over linear
forms**. One engine covers all three: exact enumeration as the scorer, plus "assignment + convex program" with
cutting planes as the optimiser. Korenblum is the single best target with a different structure.

### Target 1: 68a Korenblum's constant, upper bound (goal: c < 0.6778994)

- **Certificate.** A pair of polynomials f, g with rational (or Gaussian-rational) coefficients and a rational c. Then
  kappa < c, provided (i) \|f(z)\| <= \|g(z)\| on c <= \|z\| <= 1 and (ii) \|\|f\|\|^2 > \|\|g\|\|^2, where
  \|\|sum a_n z^n\|\|^2 = sum \|a_n\|^2/(n+1). If the hypothesis holds on A(c, 1), it holds on every smaller annulus
  A(kappa', 1) with kappa' >= c, and the conclusion fails, so kappa < c.
- **Exact scorer (reduces to one-dimensional checks).** Require g to have no zeros in the closed annulus. Then
  h = f/g is analytic there, and by the maximum principle (i) is equivalent to \|f\| <= \|g\| on the two circles
  \|z\| = c and \|z\| = 1. Check it as follows:
  - Zeros of g: an exact Schur-Cohn/Jury count of the zeros of g(cz) and g(z) inside the unit disc, done in Fractions.
    Equal counts and no zeros on either circle mean no zeros in the annulus.
  - The two circle inequalities: \|g\|^2 - \|f\|^2 on each circle is a real trigonometric polynomial with rational
    coefficients (r = c rational). Substitute t = tan(theta/2) and certify non-negativity by a Sturm sequence. Ask for a
    small positive margin so that the test is strict.
  - (ii) is an exact rational sum.
  Everything is rational, with no floating point in the certificate.
- **Seed and sanity check.** f = 1, g = z/c works exactly when c > 1/sqrt(2) = 0.7071 (zero at 0 inside \|z\| < c;
  \|\|g\|\|^2 = 1/(2c^2)). Zeros of g must lie in \|z\| < c: if g has no zeros in the disc, the maximum principle gives
  \|\|f\|\| <= \|\|g\|\|. Reproduce Hayman (kappa < 0.68) and Wang 2008 (0.6778994) next; retrieve the construction
  from Wang's paper, DOI 10.1007/s00020-008-1587-4.
- **Classical optimiser.** Bisection or continuation in c. At fixed c, maximise \|\|f\|\|^2 - \|\|g\|\|^2 over the
  coefficients with L-BFGS, with a smooth penalty on min(\|g\|^2 - \|f\|^2) sampled densely on the two circles. Keep
  the zeros of g inside radius c through the parametrisation g = lambda * prod (z - alpha_k), \|alpha_k\| < c. Then
  rationalise, shrink f by (1 - 1e-9) and certify.
- **Sketch-and-fit families for the LLM.** Possible families:
  - g = z^k p(z) with f = q(z^k) (rotational symmetry);
  - g a product of zero clusters on rings of radius rho < c, with f matching g's modulus profile on \|z\| = 1;
  - f, g of the form P(z) and P(z) - eps*Q(z);
  - two-parameter Blaschke-like families.
  Each family has 3-15 parameters, which is the regime where sketch-and-fit beat pure optimisation on 6.4(b).

### Target 2: 24a Komlós constant, lower bound (goal: disc > 1 + sqrt(2))

- **Certificate.** A rational m x n matrix A with sum_i a_ij^2 <= 1 for every column, checked exactly. Then
  disc(A) = min_x \|\|Ax\|\|_inf, computed exactly by enumerating the 2^(n-1) sign vectors up to a global sign, with
  integer arithmetic after clearing denominators. A rational t <= disc(A) beats the record iff t > 1 and
  (t - 1)^2 > 2. Shape is free: pad with zero rows or zero columns to make A square. Scorer: a few hours, sharing code
  with ring_loading.py (chunked numpy, and meet-in-the-middle over columns if n > 24).
- **Seed.** Kunisky's 1 + sqrt(2) matrix ("The discrepancy of unsatisfiable matrices...", SIAM J. Discrete Math. 37
  (2023) 586-603), reproduced exactly first. Also the normalised 10c certificates as weak baselines (5/sqrt(8) after
  column normalisation).
- **Optimiser (assignment + SOCP, cutting planes).** Each sign vector x is assigned a witness (row i, sign s). Given
  the assignments, maximising t subject to s * a_i . x >= t and column norms <= 1 is a convex SOCP. Alternate between
  the steps below, with tabu moves on the assignment and random restarts:
  1. solve the SOCP on the current active set of x;
  2. enumerate all x exactly to find the violators and add them;
  3. reassign each x to its best witness at the current A.
  Continuation in n (add a column or a row, warm-start).
- **Sketch-and-fit families.** Kronecker products of a small seed with Hadamard blocks; circulant or group-structured
  rows (cyclic, F_2^k-affine, like the 10c Hamming certificate); matrices with a few distinct column profiles (columns
  equal to e_i, (e_i + e_j)/sqrt(2), and so on, with multiplicities). Each family has few parameters and exact
  normalisation.

### Target 3: 95a ring loading, lower bound (goal: alpha > 9/8)

- **Scorer.** It exists: `medha/discovery/problems/ring_loading.py` (exact int64, meet-in-the-middle, m <= 26,
  rounds down). Add k = m only if the page's "every k" reading requires it; the docstring notes that it can only raise
  alpha.
- **Seeds.** The 9/8 instance (m = 14, entries in (1/16)Z, AlphaEvolve repo issue 12), Yadav's 47/42 (m = 15, issue
  11), Nguyen's m = 15 9/8 instance, and AlphaEvolve's published instance already in
  `data/constructions/6.61_alphaevolve_published.json`.
- **Optimiser.** The same assignment + LP engine. For each of the 2^m choices z, pick a witness (k, sign) with
  sign * (2P_k(z) - S(z)) >= alpha. This is linear in (u, v) once z is fixed, so at fixed assignments it is an LP in
  (u, v, alpha) with u_i, v_i >= 0 and u_i + v_i <= 1. Use cutting planes over the z set, plus tabu on the assignments,
  and continuation in m from 14 to 26 by inserting items, especially at m = 19-26, beyond every published search.
- **Sketch-and-fit families.** Instances on a grid of 1/2^k; palindromic or antisymmetric sequences; recursive
  "substitution" instances built from the 9/8 block (concatenate scaled copies, which is how 11/10 -> 47/42 -> 9/8
  looks structured); tight items u_i + v_i = 1 with one free parameter each.
- **Bonus.** 10c (Spencer, real entries at n = 13-16) is the same engine with box constraints \|a_ij\| <= 1 instead of
  column norms, and the 2^n scorer is identical. Run it as soon as the engine works.

## Caveats

- All "current values" are from the local copy, which is a snapshot. Re-check the live page and the open pull requests
  before claiming anything; the repository moves daily, with up to about 20 logged changes per day in December 2026.
- I did not read the sources (Wang 2008, Kunisky 2023, the 9/8 issue). The plans assume their constructions can be
  retrieved and reproduced exactly as step zero.
