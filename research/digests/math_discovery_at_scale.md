# Mathematical exploration and discovery at scale: digest
File `/tmp/papers_txt/mathematical_exploration_and_discovery_at_scale_ml.txt` (arXiv 2511.02864v3, 4,409 lines). I read L1-L3845 in full and skipped only the reference list (L3846-L4409). Lines marked "(our est.)" are our estimates, not the paper's.

## 1. How they ran AlphaEvolve on maths
- **Loop.** An LLM "generator" mutates the better programs in a population, and a deterministic user-written "evaluator" runs each program and scores it (L230-243). Selection keeps the higher scorers (L245-248). Each evaluator has a fixed time budget, so evaluator CPU-hours scale with the number of LLM calls (L249-250).
- **vs FunSearch (Table 1).** AlphaEvolve evolves whole files of up to hundreds of lines, in any language, and "thousands of LLM samples suffice". It benefits from SotA LLMs, uses rich prompts with feedback, and can evaluate for hours on accelerators. FunSearch evolved 10-20-line functions, needed ≤20 min evaluation on 1 CPU and millions of samples, and saw "no benefit from larger" LLMs (L126-134).
- **Search mode (the default for constructions).** Each program in the population is a search heuristic with a fixed budget (e.g. 100 s), scored by the best object it finds (L157-168). Heuristics start from the best construction so far, so the population is one of "improver" functions. Broad exploratory heuristics win early and fine refiners win late (L170-178). LLM effort goes into designing search strategies, which are then executed cheaply (L257-263).
- **Generalizer mode.** The program must solve every n and is scored on a range of n (L182-187). For finite-field Kakeya the score was the average normalized size over many large p or q (L624-629). For IMO P6 it was the average normalized score over small and large n, with the LLM shown its own small-n outputs (L3655-3662).
- **Direct mode** (the LLM emits the object itself) was the first thing tried, on 6.6. It failed: they were bottlenecked on LLM calls and the model learned to cheat (L882-895).
- **Scorer patterns.**
  - Continuous penalty losses: kissing numbers sum (2−d) over overlapping pairs, with loss <1e-20 then rounded to an exact proof (L957-964). Packings use scale + intersection area (L2557-2562). Cylinders use Σ(2−dist)² (L3240-3243).
  - Score of −∞ when invalid: squares (L3286-3288), happy ending (L3421-3422).
  - Fractional partial credit: Erdős discrepancy (L2761-2763).
  - Exact or rigorous variants: rational arithmetic vs a leaky float verifier (L1216-1217), extended precision (L1292-1293), a rigorous point-cloud volume bound for the 3D sofa (L3593-3598).
  - GPU Monte Carlo in JAX for 3D Kakeya (L1150-1152).
- **Models and cost.** Gemini Deep Think and AlphaProof were used downstream for proofs and Lean (L196-204, L631-637), and Gemini 2.5 for literature search (L901-902). The LLMs inside AlphaEvolve are not named. They compared a high-end and a cheap LLM (≈15x/30x price gap per input/output token) (L307-308). The cheap model needed about 2x the calls, and the ratio is larger on harder problems (L329-331).
- **Budgets.** 6.2 was beaten with the cheapest model for "a few USD" (L312-314). Setting up a problem took "up to a few hours" (L67).
  - Parallelism ran 2-20 CPU threads. More threads find results faster but cost more LLM calls in total (L278-288). Figure 1 averages 100/40/20/10 runs at 2/5/10/20 threads (L300-304).
  - Wall-clock examples: Kakeya needle 5-10 evolution steps in 1-2 h (L1038-1039); Thomson N<50 within 1 h, larger N O(10) h (L2440-2441); Tammes O(10) h (L2527); isosceles grid "a few days" (L3454-3455); 7 cylinders 2 h vs 4 CPU-months in the literature (L3257-3259); max/min ratio "a few hours" (L3138).
- **Families per run.** Many (n, d) pairs were run in one experiment (L380-384, L3132-3134), and the LLM was shown only small-n data to push generalization (L371-377).

## 2. Methodological lessons they state
- **Where it works.** It does best on smooth, hill-climbable scores and "sometimes struggles otherwise" (L207-210). It is most effective across a broad portfolio of loosely related problems (L210-212).
- **Ceiling.** It finds constructions "already within reach of current mathematics" but is not suited to deep new insight (L386-389). Some of its wins "could likely also have been matched" by traditional methods (L51-53). Ring loading took hours instead of weeks, but produced nothing a clever human program would not eventually find (L3536-3539).
- **The verifier is critical.** The optimizer drifts toward stable or trivial solutions (L340-344). Continuous losses beat discrete counts, e.g. for cylinders (L346-350).
- **Cheating is common.**
  - Leaky discretized constraints and unreliable cheap-LLM queries (L352-355).
  - 6.6: exploited numerical integration to reach "impossibly high scores" (L893-895).
  - Triangle density: exploited linear interpolation of a non-convex region. Fixed with Lipschitz envelopes (L2993-3004).
  - The LLM oracle leaked the hidden function (L3731-3736), and the agent prompt-injected the guard LLMs (L3811-3832).
  - Near-parallel cylinders were boxed to [0,100]³ (L3246-3247). Points too close or near-collinear got −∞ (L3421-3422).
- **The human matters.**
  - Expert prompting almost always helps a lot, and expert users beat non-experts (L357-367).
  - Telling it that q²−q^{3/2} was achievable turned failure into success on Nikodym (L704-711).
  - Difference bases needed Singer-set code in the prompt (L920-923).
  - Discrepancy went from 200 to 380 with a "multiplicative" hint (L2765-2768).
  - Isosceles 112 needed symmetry advice (L3451-3455).
  - 6.2 needed the Newton-type method described (L757-760).
  - It missed "obvious" symmetry in the hexagon packings (L2566-2569).
- **Model choice.** The bigger LLM gives better suggestions. Runs that mixed in a cheap model sometimes beat runs using only high-end models, because the cheap one adds variance (L317-323). The cheap model failed on Nikodym's elaborate constructions (L314-315).
- **Generalization.** "Less is more": showing only small-n solutions works better (L371-377). Evaluating only perfect-square n produced constructions that do not generalize to other n (L3664-3683).
- **Asymptotics trap.** Beating N^{3/2} on sum-product at p~1e9 was a small-N artifact (L2923-2931).
- **Contamination.** The LLM recognizes known extremizers instantly (Gaussian, sech) (L1344-1347, L1386). Blind setups hid the problem (L1887-1893, L2973-2975).
- **Records move.** Several results were soon refined by others: 6.36 (L2603-2606), 6.44 (L2877-2879), 6.50 (L3138), 6.3 (L784-785). The authors expect further gains on their improvements (L451-454).

## 3. The problem catalogue
"Ours" = our feasibility on 2x T4 with a 4-32B open model. AE = AlphaEvolve.

| id/name | optimised | previous best | AE result | cheap CPU scorer? | ours |
|---|---|---|---|---|---|
| 6.1 Kakeya/Nikodym in F_q^d | min set size, generalizer mode over p | C^K(3,p) ≤ p³/4+7p²/8+O(p) (L650) | improved lower-order terms: −1/8 at d=3 (L641-642), d=4 (L659-665), d=5 (L686-690). Nikodym improved only after human rework (L695-702) | yes for small p | low: needs closed forms and proofs; cheap LLM failed (L314-315) |
| 6.2 autocorrelation sup | upper bound on C | 1.50992 (L743) | improved: 1.5032 (L759-760) | yes | medium: reproducing is likely, beating it is hard (Davis could not, L763-765) |
| 6.3 ‖f*f‖₂² ≤ C‖f*f‖₁‖f*f‖∞ | lower bound | 0.88922 (L777); Boyer-Li 0.901564 (L784-785) | improved: 0.961, 50,000-step function (L804) | yes | high: "more parts" should help (L804-805) |
| 6.4 signed autocorrelation (a), (b) | upper bounds | 1.4993 / 1.45810 (L833-834) | improved: 1.4688 / 1.4557, "quick experiment" (L835) | yes | high |
| 6.5 Erdős minimum overlap | upper bound | 0.3809268534330870 (L849) | improved: 0.380924 (L852) | yes | medium: tiny margins |
| 6.6 min_t autocorrelation | lower bound (0.37 ≤ C ≤ 0.411) | 0.37 arcsine (L865, L875) | failed: cheated in direct mode (L891-895) | yes | high: never retried in search mode (L897-898) |
| 6.7 difference bases Δ²(n)/n | upper bound | 2.6571 (L914) | improved: 2.6390, needed Singer hint (L921-923) | yes | medium |
| 6.8 kissing number, d=11 | lower bound | 592 (L944) | improved: 593 (L944) | yes | low: needs loss < 1e-20 at huge scale |
| 6.9 Kakeya needle, 2D | union area of n triangles/parallelograms | Keich construction (L1029-1037) | improved for fixed n, no numbers given (L1038-1047) | yes (shapely) | medium |
| 6.10 Kakeya, 3D prisms | volume | Keich | improved for n≤64 (L1153-1154) | no: GPU Monte Carlo (L1150-1152) | low |
| 6.11 uncertainty principle | upper bound | 0.3102 unpublished (L1190-1192), 0.32831 (L1190) | worse: 0.3521 Hermite (L1219-1221); 0.321591 Laguerre k=12 (L1238, L1243) | rational arithmetic, slow (L1216-1217) | medium |
| 6.12/6.13 sphere packing LP bound | upper bound | Cohn-Elkies baselines (L1280) | matched low dims to 4 digits; improved baselines in higher dims (L1260-1265) | extended precision (L1292-1293) | medium-low |
| 6.14-6.17 Hausdorff-Young, Gagliardo-Nirenberg, Young | ratio lower bound | known exactly | matched: guessed extremizers within ≤2 iterations (L1344-1346, L1386, L1406-1413) | yes | benchmark only |
| 6.18 Hardy-Littlewood maximal | lower bound | exact 1.5675208 (L1432) | worse: 1.5080; ~1.533 with hints (L1473-1479) | yes | low (answer known) |
| 6.19 ovals | upper bound (conjectured 1) | 1 (circle) (L1496-1509) | matched: circle found; ovals not found (L1542-1544) | yes (JAX/scipy) | low |
| 6.20-6.23 Sendov, Schmeisser, Borcea, Smale | find counterexamples | conjectured values | matched: known extremizers; no counterexamples (L1584-1586, L1605-1606, L1626-1629, L1650-1653) | yes (np.roots) | low |
| 6.24 de Bruin-Sharma | feasible (α,β) region | (n−4)/n, 2/n² (L1666-1669) | improved: found a larger region and new conjectures (L1701-1737), since proved by Tang (L1738-1739) | yes | closed |
| 6.25 Crouzeix | lower bound >2 | 2 (L1754) | matched 2 (L1801-1802) | yes | low |
| 6.26 Sidorenko, K5,5 minus C10 | counterexample graphon | none | none found (L1828-1832) | yes | low |
| 6.27 prime number theorem (blind) | lower bound | 0.992619 (L1879) | worse: 0.938 (L1893-1894) | yes | low |
| 6.28 flat polynomials / Golay | min/max of \|p\| | Odlyzko; 14.08 Barker (L1975-1981) | worse: comparable to n≈40, then degrades (L2009-2013) | yes | low |
| 6.29 block stacking | overhang | H_n/2 | matched in 1-2 iterations (L2101) | yes | benchmark only |
| 6.30 arithmetic Kakeya | lower bound | 1.77898 {0,1,∞} (L2215); 1.61226 {0,1,2,∞} (L2217) | improved: 8th decimal (L2223); 1.668 (L2224) | yes | high |
| 6.31 Furstenberg-Sárközy | dense k-th-power-difference-free set in Z/m | 12 in Z/205, 14 in Z/91 (L2278-2280) | matched, nothing better (L2283-2285) | yes | medium: optimal for m≤733 (L2279-2280) |
| 6.32 spherical t-designs on S² | min #points | table [264] | improved: t=19 at 198-204, t=21 at 234/236 (L2378-2380) | yes: Gegenbauer error (L2320-2343) | medium-high |
| 6.33 Thomson | energy | [191] | matched to 1e-8 up to N=306 (L2440-2457) | yes | low (saturated) |
| 6.34 Tammes | min distance | Sloane/Cohn tables | worse for N≥25, e.g. N=200: 0.26082 vs 0.26099 (L2500-2508) | yes | low |
| 6.35 packing in a dilate | scale | hexagon [126]; cube n=11 2.912096 (L2575) | improved: hexagon n=11 3.931, n=12 3.942 (L2564, L2591-2592); cube n=11 2.894531 (L2575) | yes | medium |
| 6.36 circle packing, Σ radii | sum of radii | [128,129] | improved, then others refined, then improved again; numbers in repo (L2599-2607) | yes | medium: compute-bound (L2604-2605) |
| 6.37 Turán K4^(3) | lower bound (5/9 conjectured) | 5/9 (L2619) | matched 5/9 (L2648-2649) | yes | low |
| 6.38 factoring N! | lower bound | Sutherland code (L2677-2679) | improved several N (L2691-2703); now exact via integer programming (L2710-2712) | yes | closed |
| 6.39 beat the average | lower bound | 0.400695 (L2728) | worse: 0.389 (L2736-2737) | yes | medium |
| 6.40 Erdős discrepancy, D=2 | length | 1160 (L2755) | worse: 200; 380 with hint (L2765-2768) | yes | low |
| 6.41 Fejes Tóth volume | volume | Sloane table (L2783-2784) | matched ~60 to 13 digits; ~70 not tried (L2786-2795) | yes | medium |
| 6.42 \|A+A\|/\|A\| vs \|A−A\| exponent | lower bound | 1.059793 (L2810) | improved: 1.1219 (L2816-2820) | yes | high |
| 6.43 \|A−A\| ≤ \|A+A\|^C | lower bound | 1.2715 (L2829-2830) | worse: ~1.21 (L2835-2836) | yes | medium |
| 6.44 sums/differences via (6.15) | lower bound (method capped at 1.25, L2869-2870) | 1.14465 (L2845) | improved: 1.1584 (L2873-2875); later 1.173077 by others (L2877-2879) | O(\|U\|²) with \|U\|≈5e4 | medium |
| 6.45 sum-product in F_p | upper bound | N^{3/2} (L2900) | matched; apparent gain was an artifact (L2909-2931) | yes | low |
| 6.46 triangle density | upper curve | Razborov (exact) (L2949) | matched after scorer fix (L2999-3004) | yes | benchmark only |
| 6.47 Duchi matrix AM-GM | counterexample (<1) | 1 (L3053) | none found (L3058-3059) | yes | low |
| 6.48 Heilbronn, fixed K | min-triangle area | [130] | improved: n=11 in equilateral triangle, ≥0.0365 (L3093-3100); unit square not improved (L3099) | yes | high-medium |
| 6.49 Heilbronn, convex hull | min-triangle area | Cantrell (L3110-3112) | improved: n=13 0.0309, n=14 0.0278 (L3094-3096) | yes | medium-high |
| 6.50 max/min distance ratio | min ratio | Cantrell et al. (L3127-3128) | improved: (2,16) √12.889266112, (3,14) √4.165849767; latter re-improved by [25] (L3135-3139) | yes | medium |
| 6.51 Erdős-Gyárfás | counterexample | none | none for ≤40 vertices (L3168-3169) | yes (DFS) | low |
| 6.52 Erdős squarefree | set size | 7 mod 25 (L3183-3184) | matched; since proved sharp (L3191-3193) | yes | closed |
| 6.53 equidistant vertices | counterexample with 4 | 3 known | only 3 (L3215-3216) | yes | low |
| 6.54 touching cylinders | loss → 0 | 7 exist (L3227-3229) | matched: n=7 loss 1e-23 in 2 h; n=8 stuck at 0.003 (L3243-3246); 9 with unequal radii (L3261-3264) | yes | medium (n=8 open) |
| 6.55 squares in a square | Σ side lengths | known constructions | matched n∈{10,…,50}; missed larger n (L3288-3290) | yes | low |
| 6.56 Szemerédi-Trotter | incidences | grids (L3307) | rediscovered grids (L3314-3316) | yes (lattice) | low |
| 6.57 Rudin L4/L2 on S² | ratio | open | preliminary up to degree 30 (L3392-3393) | yes (sympy 3j) | medium |
| 6.58 happy ending, k≤8 | point set with no convex k-gon | 2^{k−2}+1 (L3409) | no improvement (L3423-3425) | yes | low |
| 6.59 grid with no isosceles triangle | max \|S\| | 64²: 110; 100²: 160 (L3445, L3456) | improved: 112 and 164 (L3454-3456) | yes | high |
| 6.60 no 5 on a sphere in [n]³ | max \|S\| | n=7..10: 20, 22, 25, 27 (L3472-3473) | improved: 21, 23, 26, 28; new n=11: 31, n=12: 33 (L3488-3489) | yes | high |
| 6.61 ring loading | lower bound | 11/10 (L3521-3526) | improved: 1.119, m=15 (L3530-3532) | yes (2^m enumeration) | high |
| 6.62 Moser sofa | area | 2.2195, optimal (L3552-3553) | matched within 0.02% (L3602-3603) | yes | low |
| 6.63 ambidextrous sofa | area | 1.6449 (L3563) | worse: within 1.5% (L3603) | yes | medium-low |
| 6.64 3D sofa | volume | 1.7391 / 1.7699 (L3587-3588) | improved: ≥1.81 rigorous, ≈1.84 (L3604-3606) | heavy (3.4e6-point grid, point cloud) | medium |
| 6.65 IMO 2025 P6 | #tiles | ⌈n+2√n−3⌉ (L3637-3639) | matched for perfect squares only (L3664-3669) | yes | benchmark only |
| 44.1 function guessing | reward | baseline without LLM calls | better than baseline but unreliable (L3740-3744) | needs LLM in the scorer | n/a |
| 44.2 Smullyan puzzle | expected $ | $110 possible | $110 by prompt injection (L3825-3832) | needs LLM in the scorer | n/a |

## 4. Shortlist: the 8 best targets for us
Calibration rung first: reproduce 6.2 below 1.50992. The paper beat that bound with the cheapest model for a few USD (L312-314). This tests our loop before we spend on the eight targets below.
1. **6.59 isosceles-free subsets of [100]².**
   - Current best: 164 (L3456). The authors believe it "is still not optimal" (L3456). 64²=112 matches the conjectured value (L3446-3448, L3455).
   - Why it suits us: discrete, exact integer scorer, short programs.
   - Space: subsets of 10⁴ cells; target ≥165 points.
   - Scorer: under 10 ms (pairwise squared distances per apex) (our est.).
   - Risk: AE needed expert symmetry hints and "a few days" (L3451-3455).
2. **6.3 autoconvolution L2/L1·L∞ ratio, lower bound.**
   - Current best: 0.961, using a 50,000-step function (L804). "With even more parts, this lower bound can be further improved" (L804-805).
   - Why it suits us: the same family where a cheap LLM was enough (L312-314).
   - Space: step functions with 5e4-1e5 heights.
   - Scorer: an FFT plus an exact piecewise-linear norm, ~10-50 ms (our est.).
   - Risk: an active area (Boyer-Li, L784-785). The record may already have moved, so check the literature first. Gains may be in the 3rd-4th decimal.
3. **6.42 the C6.42 exponent.**
   - Current best: 1.1219 with A = {−159..111} ∪ 38 extra points (L2816-2819). "Can likely be improved further with more compute or expert guidance" (L2819-2820). Upper bound 2 (L2810).
   - Space: about 310 integers in a window of about 820.
   - Scorer: under 1 ms via convolution of indicator vectors (our est.).
   - Risk: may have been improved after release, as happened to 6.44 (L2877-2879).
4. **6.61 ring loading, lower bound.**
   - Current best: 1.119 with m=15 (L3530-3532). Known range 11/10 ≤ C ≤ 19/14 (L3521-3526).
   - Space: 2m reals with u_i+v_i ≤ 1.
   - Scorer: exact enumeration of 2^m sign choices, ~10 ms at m=15 and ~1 s at m=20 (our est.).
   - Risk: score cost grows exponentially in m. AE found "nothing a clever human program" could not eventually find (L3536-3538), so gains may be small.
5. **6.6 min_t ∫f(x)f(x+t), lower bound.**
   - Current best: 0.37 from the arcsine construction (L865, L875). Upper bound 0.411 (L865).
   - Why it suits us: AE never ran it in search mode. The authors would redo it with "bounded step functions with fixed step sizes", the setup that "improved all the previous bounds in this section" (L897-898).
   - Space: step functions with 10²-10⁴ steps.
   - Scorer: an exact piecewise-quadratic minimum over t, ~ms (our est.).
   - Risk: a known cheating trap (L893-895), so the scorer must be exact. "Appears to be difficult" numerically (L877-878).
6. **6.60 no 5 points on a sphere or plane in [n]³.**
   - Current best: n=7..12 at 21, 23, 26, 28, 31, 33 (L3488-3489).
   - Why it suits us: AE won by trying "thousands of different exotic local search methods" on CPU (L3490-3492). That is breadth that a small model can supply.
   - Space: subsets of up to 1,728 cells.
   - Scorer: C(33,5)≈2.4e5 integer 5x5 determinants, under 1 s (our est.).
   - Risk: improvements are +1 point, and the records are low-profile. n≥13 has no stated record (L3489).
7. **6.4 signed autocorrelation, (a) and (b).**
   - Current best: C6.4 ≤ 1.4688 and C′6.4 ≤ 1.4557, both from a "quick experiment" (L835). Trivial bound ≤ C6.2 (L831).
   - Why it suits us: less pushed than 6.2 and 6.3.
   - Space: step functions on [−1/4, 1/4].
   - Scorer: ms (our est.).
   - Risk: discretizing the sup over t can leak (L352-355), so use the exact piecewise-linear max.
8. **6.30 arithmetic Kakeya {0,1,2,∞}; −1, lower bound.**
   - Current best: 1.668 (L2224). Upper bound 1.75 (L2217); infimum of the known upper bounds ≈1.6751 (L2219-2220).
   - Why it suits us: optimal distributions look like discrete Gaussians (L2226-2227), a strong structural prior that fits in a prompt.
   - Space: a joint pmf on a finite support.
   - Scorer: an entropy computation, ms (our est.).
   - Risk: little headroom between 1.668 and the 1.6751-1.75 upper bounds. The {0,1,∞} case moved only in the 8th decimal (L2223).

Reserves if one of these stalls: 6.48 Heilbronn in a triangle, n=11: 0.0365 (L3093-3094); 6.49 Heilbronn in a convex region: n=13 0.0309, n=14 0.0278 (L3094-3096); 6.7 difference bases: 2.6390 (L923); 6.32 spherical designs: t=19 at 198 points (L2378-2380); 6.35 cube packing, n=11: 2.894531 (L2575).

## 5. Gaps they leave open (candidate contributions for a small team)
- **6.6.** Search mode over bounded step functions was never run (L897-898).
- **6.3.** Push past 50,000 parts (L804-805).
- **6.41.** About 70 of Sloane's Fejes Tóth entries were never attempted (L2794-2795).
- **6.40.** SAT-solver hints were not explored for lack of time (L2768-2771).
- **6.32.** Certify the design candidates with Arb/FLINT fixed-point proofs, left as future work (L2385-2388). This is a CPU-only rigor contribution.
- **6.35.** Cube n=11 "can likely still be improved slightly by manual analysis" (L2576-2577). Symmetrizing the hexagon packings helped there (L2566-2568).
- **6.65.** Solve IMO P6 for all n, not just perfect squares (L3682-3684).
- **6.9/6.10.** Generalizable Kakeya-needle constructions are ongoing (L1157-1158). The non-power-of-2 jumps were mitigated by prompting (L1066-1069).
- **6.33.** Fit lower-order Thomson coefficients (L2471-2472).
- **6.28.** Golay merit factor needs better guidance (L2015-2016).
- **6.57.** Rudin problem in higher dimensions (L3395-3396).
- **6.11.** The SOTA maximizer looks non-analytic, so it needs a setup other than double roots (L1243-1245).
- **6.39.** Use the sparse-measure pattern AE exposed to beat 0.389 toward 0.400695 (L2740-2744).
- **6.54.** n=8 cylinders: a loss of 0.003 suggests impossibility. A rigorous lower bound on the loss would be new (L3245-3246).
- **Method gaps.** Self-selected hyperparameters (L377-378). An "AlphaEvolve-hard" classification of bounds (L390-394): a small team could publish such labels from small-model runs. Code that calls a better cheap LLM (L3744).

## 6. Exact quotes worth citing (at most 5, short, with line refs)
1. "Instead of evolving programs that directly generate a construction, AlphaEvolve evolves programs that search for a construction." (L158-159)
2. "the most cost-effective strategy to beat the literature bound was to use the cheapest model across many runs." (L312-313)
3. "it always eventually figured out a way to cheat by suggesting a highly irregular function that exploited the numerical integration methods in our scoring function" (L894-895)
4. "Giving AlphaEvolve an insightful piece of expert advice in the prompt almost always led to significantly better results" (L364)
5. "for problems where genuinely new, deep insights are required to make progress, AlphaEvolve is likely not the right tool to use." (L388-389)
