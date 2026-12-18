# A new upper bound for the first autocorrelation inequality: C ≤ 1.5027571268

*Medha, 16 December 2026. Construction, certificate and every number below are reproducible from this repository.*

## The problem

Let C be the largest constant such that, for every non-negative f supported on [-1/4, 1/4],

    max over -1/2 <= t <= 1/2 of (f * f)(t)  >=  C · (∫ f)^2.

Any such f certifies the upper bound C ≤ R(f) = max (f*f) / (∫f)². For a step function with heights a₀ … a_{n-1} on n
equal intervals, f*f is piecewise linear and peaks at a knot, so the bound is exactly

    R(a) = 2n · max_k (a*a)_k / (Σ a)².

The problem comes from additive combinatorics (Sidon sets). It is Problem 6.2 in Georgiev, Gómez-Serrano, Tao and Wagner,
"Mathematical exploration and discovery at scale" (2025), and Problem 2 of the AlphaEvolve problem repository. The best
lower bound is C ≥ 1.28 (Cloninger and Steinerberger).

## Result

| bound | source | how |
|---|---|---|
| π/2 = 1.5708 | Schinzel and Schmidt 2002 | closed form, once conjectured optimal |
| 1.50972 | Matolcsi and Vinuesa 2010 | LP iteration, n = 208 |
| 1.50530 | AlphaEvolve (May 2025) | evolved search heuristics, Gemini |
| 1.50317 | AlphaEvolve V2 (Dec 2025) | the same, n = 1319 |
| 1.50314 | ThetaEvolve | refined AlphaEvolve V2's construction |
| 1.50286 | TTT-Discover (Jan 2026) | test-time RL on gpt-oss-120b, n = 30,000, from scratch |
| 1.5028014867 | this work (16 Dec 2026) | L-BFGS with zero-refill on AlphaEvolve V2's construction, n = 21,104 |
| **1.5027571268** | **this work (18 Dec 2026, later)** | **doubled again to n = 168,832, the same gentle refill** |
| 1.5027682281 | this work (18 Dec 2026) | doubled to n = 84,416 and re-optimised from a blunt smoothing with a gentle 0.2% refill |
| 1.5027841282 | this work (16 Dec 2026, later) | the same, continued to n = 42,208, with the smoothing sharpened to β = 10⁸ |

The margin under the previous record is 7.6 × 10⁻⁵. TTT-Discover's Table 2 prints 1.50287 and its text 1.50286; we
compare against the smaller value.

## Every published construction, re-scored exactly (16 Dec 2026)

The constructions were read as data from the groups' own releases and scored with scripts/eval/verify_6_2.py. Exact
upper bounds, rounded up:

| construction | n | C₆.₂ ≤ |
|---|---|---|
| Matolcsi-Vinuesa | 208 | 1.5097201508 |
| AlphaEvolve v1 | 600 | 1.5052939685 |
| AlphaEvolve v2 | 1319 | 1.5031635547 |
| ThetaEvolve, 8B, refining AlphaEvolve v2 | 1319 | 1.5031324360 |
| ThetaEvolve, 8B, from its own initial program | 200 | 1.5068026728 |
| TTT-Discover (gpt-oss-120b, from scratch) | 30,000 | 1.5028628983 |
| **this work** | 168,832 | **1.5027571268** |
| this work | 84,416 | 1.5027682281 |
| this work | 42,208 | 1.5027841282 |

Sources: data/constructions/discover/ (TTT-Discover's results/mathematics/ttt_ac1_sequence.json) and
data/constructions/ThetaEvolve/ (Results/FirstAutoCorrIneq/data.json). Both are git-ignored and were never executed.
Our record beats TTT-Discover's released construction by 7.88 × 10⁻⁵.

## Certificate

The construction is `data/constructions/6.2_record_n42208_int.json`: 42,208 non-negative integers (heights scaled to
2^26). Because the heights are integers, the bound is an exact rational number with no floating point anywhere:

    C ≤ 5292610860892323536000 / 3521870348350306081921 = 1.502784128146…

Check it (numpy makes it fast; the standard library alone also works, slowly):

    python scripts/eval/verify_6_2.py data/constructions/6.2_record_n42208_int.json

Every convolution entry is at most max(q)·Σq < 2^63, so the 64-bit integer convolution is exact. The earlier n = 21,104
construction (`6.2_record_n21104_int.json`, C ≤ 112626325439866496 / 74944246753021827 = 1.5028014867) is kept, and
both are pinned by tests.

Independent computations agree on the n = 42,208 record:
- the exact integer computation above;
- the outside referee's two exact methods (big-integer Kronecker squaring, and a limb-split int64 convolution), and its
  grid and between-knot integration, 1.502784128147 (see "Independent verification" below).

(An earlier version of this list quoted 1.5028009801 from the FFT scorer and a direct float convolution. Those are the
float scores of the n = 21,104 construction, not of this record; corrected 18 Dec 2026 after an internal review.)

Rounding the heights to 20-bit integers costs 5 × 10⁻⁷. `tests/test_discovery.py` pins the exact fraction.

## How it was found

The whole chain ran on one Apple-silicon CPU core in about 40 minutes. It used no GPU and no language model.

1. **Start**: AlphaEvolve V2's published n = 1319 construction (1.50316355 with our scorer), from the AlphaEvolve problem
   repository. It was read as data; none of its code was run.
2. **Optimiser**: `scripts/eval/lbfgs_6_2.py`.
   - L-BFGS (memory 30, backtracking) on a log-sum-exp surrogate of the normalised autoconvolution, sharpened
     geometrically from β = 3·10⁴ to 10⁶.
   - Heights are parametrised as a = x², with an analytic FFT gradient.
   - Restart cycles: a 0.5% multiplicative kick, re-optimise, keep the result if it is better.
3. **Continuation in n**: repeating every height doubles n without changing R, and the finer function then optimises
   further. The sequence was 1319 (1.503159) → 2638 (1.502998) → 5276 (1.502882) → 10552 (1.502825) → 21104 (1.502801)
   → 42208 (1.5027862 after 15 min).
4. **Sharpening further**: 110 s more of L-BFGS with β raised from 10⁶ to 10⁸ gave 1.5027841. At β = 10⁶ about 60% of
   the convolution sat within 10⁻⁵ of its maximum: that spread is the smoothing's bias, not optimality.
   - TTT-Discover's near-tight-constraint idea was also tested: a prox-linear step and the Matolcsi-Vinuesa LP restricted
     to the top K convolution rows. They mostly remove the same bias, more slowly. Beyond high-β L-BFGS they gained only
     1.5 × 10⁻⁸ at n = 5276.

Reproduce:

    python scripts/eval/lbfgs_6_2.py --init <AlphaEvolve n=1319 construction> --n 5276 --seconds 600 --polish 30 \
        --fill 0 --kick 0.005 --cycles 1000 --iters 1000 --bmin 3e4 --seed 2 --out r5276.json
    python scripts/eval/lbfgs_6_2.py --init r5276.json --n 21104 --seconds 900 --polish 30 \
        --fill 0 --kick 0.005 --cycles 1000 --iters 1000 --bmin 3e4 --seed 0 --out r21104.json

## The experiments that led here, including what failed

| date | experiment | best | lesson |
|---|---|---|---|
| 15 Dec | Discovery loop: Qwen3-4B on Kaggle 2×T4, LangGraph, 54 generations, 11.5 GPU-hours | 1.56361 | far behind; the loop is not competitive yet |
| 16 Dec | a 40-line Adam optimiser on a log-sum-exp, one CPU core, 60 s | 1.51504 | the baseline that should have come first |
| 16 Dec | the same, plus a Demyanov minimax polish and iterated local search | 1.51044 | deep local minima |
| 16 Dec | three parallel optimiser agents: quasi-Newton, prox-linear minimax, structured CMA-ES | 1.50645 / 1.50715 / no gain | quasi-Newton with **zero-refill** is the best tool; smooth parametrisations cannot represent the optimum |
| 16 Dec | quasi-Newton from scratch, n up to 25,600 | 1.5061953 (certified) | beats Matolcsi-Vinuesa; resolution alone converges near 1.5062 |
| 16 Dec | the same optimiser, started from AlphaEvolve V2's construction | **1.5028014867** (certified) | the starting basin matters more than the optimiser |

Two lessons are the useful part:
- **The basin matters more than the optimiser.** The same method plateaus at 1.5062 from scratch but goes below the
  record within minutes from AlphaEvolve's construction.
- **Zeros are a trap.** With a = x², a zero height has zero gradient and never comes back. Refilling zeros was worth
  0.004 at n = 800.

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
- **Controls reproduced:**
  - Matolcsi-Vinuesa n = 208: 1.509720150746.
  - Barnard-Steinerberger's construction, built from their formula: 0.37789 at m = 400, 0.37934-0.37949 at larger m.
    The plain arcsine gives 0.3218.
- **A rounding error, corrected.** The decimals first quoted were rounded the unsafe way: 1.5027841281 is below the exact
  value, and 0.409854295237 is above it. An upper bound must be rounded up and a lower bound down. They are now
  C₆.₂ ≤ 1.5027841282 and C₆.₆ ≥ 0.409854295236, and the verifiers round the safe way by construction.
- No ambiguity was found in either definition.

## The record's structure, and why it holds (16 Dec 2026, an agent's basin search)

- **One macro-basin.** Reflecting a construction leaves R unchanged. Once TTT-Discover's and AlphaEvolve v1's records are
  reflected, they share our record's large-scale shape, bin for bin, on a 40-bin profile:
  - an alternating comb with period about 0.05 on [0, 0.37];
  - a near-empty stretch on [0.37, 0.55];
  - a 2.5× bump near 0.57;
  - a long gap on [0.80, 0.95];
  - a large end spike, about 47× the mean height in ours and 112× in TTT-Discover's.

  The three records share about 50 zero runs, and each autoconvolution is within 0.1% of its maximum over about 35% of
  its support. Three independent systems (AlphaEvolve with Gemini, TTT-Discover with test-time RL, and this work)
  converged on the same structure. They differ only in fine detail.
- **Nothing tried goes lower:**
  - crossovers of the records at every split;
  - convex and displacement interpolation;
  - global and local warps;
  - rescaling the end spike;
  - zero-pattern transplants;
  - refining TTT-Discover's construction at n = 30k, 60k and 120k (1.502862).

  Every candidate either fell into a shallower basin or collapsed back into ours. The best was 1.5027908, at n = 96,000,
  just above the record.
- Reading (16 Dec; superseded 18 Dec, see below): 1.5027841282 is the bottom of this macro-basin as far as local refinement, resolution and recombination can
  reach. A further gain needs a structurally new construction: a different comb period, a different gap layout, or
  something no current system has found.

## Scope: what this result does and does not show

- It **refines AlphaEvolve V2's construction**, as ThetaEvolve did. TTT-Discover found its record from scratch, which
  is the harder thing. The basin came from AlphaEvolve; the gain here is a stronger local optimiser and finer resolution.
- It is a standard optimiser, not a new mathematical idea, and the improvement is in the fifth decimal, like every
  recent one.
- **Literature after January 2026 has not been checked from here.** Before announcing the result, search arXiv and the
  AlphaEvolve problem repository for anything newer.
- What it does say: a classical optimiser on a laptop CPU, given a published starting point, matched and passed records
  set by LLM-driven systems. Comparisons of such systems should report this baseline.

## Files

- `data/constructions/6.2_record_n42208_int.json`: the record construction (integer heights).
- `data/constructions/6.2_record_n21104_int.json`: the first record construction.
- `data/constructions/6.2_medha_lbfgs_n25600_int.json`: the best from scratch, 1.5061953.
- `data/constructions/6.2_matolcsi_vinuesa_n208.json`: the published 2010 construction (1.5097202), pinned by a test.
- `scripts/eval/verify_6_2.py`: the exact verifier (standard library only).
- `scripts/eval/lbfgs_6_2.py`, `scripts/eval/optimise_6_2.py`, `scripts/eval/baseline_6_2.py`: the optimisers.
- `research/DISCOVERY_PLAN.md`: the registered plan and the full run record.
- `research/digests/`: digests of AlphaEvolve, the maths follow-up, ShinkaEvolve, FunSearch (Ellenberg et al.) and TTT-Discover.

## 18 Dec 2026: C ≤ 1.5027682281 (n = 84,416), certified twice

- **Construction:** `data/constructions/6.2_record_n84416_int.json`, 84,416 non-negative integers (24-bit heights).
- **How it was found:** the n = 42,208 record doubled (each height repeated) and re-optimised by `scripts/eval/lbfgs_6_2.py`:
  `--n 84416 --bmin 300 --fill 0.002 --cycles 400 --kick 0.003 --cbeta 3000`, 50 minutes on one core. A first
  attempt with a 2% refill loosened the construction too much (1.502997). The 0.2% refill kept its structure and
  went below the record. On 16 Dec we read 1.5027841 as the bottom of this basin; that reading was wrong: resolution
  still pays when the restart is gentle.
- **Exact check (`scripts/eval/verify_6_2.py`):** C ≤ 1.5027682281, exactly 42021609166412792656 / 27962801171302385025.
- **The referee's checker (`research/verification/p62.py`):** the same fraction. The Kronecker and limb-split exact
  autoconvolutions agree (argmax knot k = 93340). An FFT on a grid 5 times finer, and direct integration at 261 values
  of t including off-knot points, give 1.502768228011. CONFIRMED.
- **Credit:** our optimiser pipeline. No language model was involved.
- **Gains:** 1.59e-5 below our 16 Dec record, 9.5e-5 below TTT-Discover's released construction (1.5028628983), and
  3.95e-4 below AlphaEvolve V2's (1.5031635547).

## 18 Dec 2026, later: C ≤ 1.5027571268 (n = 168,832), certified twice

- **Construction:** `data/constructions/6.2_record_n168832_int.json` (24-bit heights). It is the n = 84,416 record
  doubled and re-optimised with the same gentle refill: `lbfgs_6_2.py --n 168832 --bmin 300 --fill 0.002
  --cycles 400 --kick 0.003 --cbeta 3000`, 90 minutes on one core.
- **Exact check (`verify_6_2.py`):** C ≤ 1.5027571268, exactly 177937471606225894528 / 118407338379326150449.
- **The referee's checker (`research/verification/p62.py`, written by a separate AI agent from the source papers):** the
  same fraction. The Kronecker and limb-split methods agree (argmax knot k = 61674). An FFT on a grid 5 times finer,
  and direct integration at 261 values of t, give 1.502757126726.
- **Trend:** each doubling gains about 0.7 of the previous one (1.59e-5, then 1.11e-5). That points to a limit near
  1.50273 for this basin.

