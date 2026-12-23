# Pre-registration: 6.4(b) search-program mode (problem 6.4bp)

Written 21 Dec 2026, before any LLM run of 6.4bp. The design, the arms, the metrics and the pass criteria below are fixed;
any later change is recorded here with its date and reason, above the results.

## Why this study

In the structured-family mode (6.4bs) a Qwen3-32B-AWQ run with in-loop refinement certified C′ ≤ 1.4539483452, below
AlphaEvolve's 1.4557 (docs/results.html §3.2.1). A matched random-family control with no model reached the same level
(1.4548561 against 1.45448-1.45483 at n = 1200), so the value is not credited to the model. The model's families were
better before refinement (18 and 19 beat the seed in two seeds, against at most 1 for random families), but refinement
over every free height turns nearly any reasonable start into one of many different local optima near 1.4545. What
separates those optima from the Einstein Arena's 1.4523 (arXiv 2606.10402) and the best known 1.4512996 (an (a)
certificate, which also bounds (b); see Changes) is the search between basins.
So the model now writes that search.

## Questions

- **H1 (credit).** Under a fixed, deterministic compute budget, do search strategies evolved by an open LLM escape
  converged local optima better than (a) the seed strategy, (b) the seed with perturbed constants, and (c) randomly
  assembled strategies?
- **H2 (record).** Does any arm's best strategy, pushed from our certified record base, certify C′ below the best
  known value, 1.44881, the live Einstein Arena leaderboard (amended twice on 21 Dec 2026, see Changes)?

## The problem (frozen at this commit)

- `medha/discovery/problems/signed_search.py` (6.4bp), engine `medha/discovery/seeds/signed_search_engine.py`. The model
  edits only `strategy(eng, rng)`; the engine owns R_b, the optimiser (L-BFGS on a log-sum-exp smoothing with
  continuation, ported from `lbfgs_6_4.py`) and the budget.
- **Budget in units**, not seconds: one objective-and-gradient evaluation of m heights costs m / 600 units; a score
  0.05 m / 600. So the optimiser compute per program is identical on every machine. The wall-clock budget (120 s per
  case) is only a safety cap; the share of time-capped cases is reported for every arm.
- **Cases** (`data/benchmarks/6.4bp_cases.json`, `scripts/eval/make_cases_64bp.py`): converged local optima of R_b at
  n = 600, all of different shapes (48-block profile correlation 0.02-0.47). Graded: hyb14b_s1 (1.4581320), llm32b_s12
  (1.4554198), ctrl_s11 (1.4552197). Held out (never shown to a run): scratch800 (1.4630365), llm32b_s11 (1.4548070).
  120000 units per case, fixed case seeds 6400-6402.
- **Grade** = minus the mean final R_b over the 3 graded cases. **Noise floor** 2e-6 (about 5 sd of the seed strategy's
  grade over seed bases).

### Calibration (21 Dec 2026, Mac, before any LLM run)

| strategy | grade | per-case gain | note |
|---|---|---|---|
| seed (kick-and-repolish, `lbfgs_6_4.py`'s cycles), 150000 units | −1.4588470 (sd 4.3e-7 over 3 bases) | 3.8e-5, 4e-6, 5.5e-6 | the incumbent; 39 polishes a case |
| probe: interval kicks + brief polishes, greedy | no kick ever accepted; gain only from periodic full polishes | | naive hopping does not escape |
| probe: restarts from random 64-knot profiles | gains only on scratch800 (2.2e-3 and 4.4e-4), none on good optima | | why scratch800 is held out |

*Correction (22 Dec 2026): this calibration ran on the case set BEFORE scratch800 was moved to the held-out set (graded cases then: hyb14b_s1, scratch800, llm32b_s12), so its grade is not the frozen cases'. On the frozen graded cases (hyb14b_s1, llm32b_s12, ctrl_s11; mean start 1.4562572) the seed strategy's grade is −1.4562390 (S arm, seed 21). The noise-floor estimate (sd 4.3e-7) came from the earlier set; the frozen set's sd is still to be measured.*

The two probes were written by the assistant (an AI coding agent) for calibration only; they are not seeds and take part
in no arm. Headroom: a better basin at n = 600 is known (1.4548070, held-out case), about 3e-3 below the worst graded case.

## Arms

All arms: `--problem 6.4bp --seed-program problem --fitness graded --selection puct --islands 2 --children 2
--budget-s 120 --generations 100000 --minutes 90`, seeds 21, 22, 23 (amended 22 Dec 2026: seeds 21-25; see Changes).

| arm | where | proposer | extra flags |
|---|---|---|---|
| **L** | Kaggle 2×T4, rung `search-6.4bp-qwen3-32b-awq` | Qwen3-32B-AWQ (vLLM) | `--small-model --proposal-quality --max-tokens 2000` |
| **S** | Mac | `--control` (the seed strategy, rerun) | `--driver plain --workers 2` |
| **M** | Mac | `--mutation-control` (the seed's KICK, CBETA, STAGES, ITERS perturbed) | `--driver plain --workers 2` |
| **R** | Mac | `--family-control random` (`problems/signed_search_control.py`: random moves, polish settings, acceptance, population, refresh, resolution) | `--driver plain --workers 2` |

## Compute matching

Every program gets the same units (3 × 120000), so **equal programs graded = equal optimiser compute**. The primary
comparison truncates each no-model run at the number of programs the L run of the same seed graded in its 90 minutes
(the no-model arms have no model latency and grade more programs in the same time). Equal wall-clock (90 min) is
reported as a secondary comparison.

## Metrics and pass criteria

- **Primary (H1):** the best grade within the matched program count. **Pass:** L's best grade is better than each of S,
  M and R by more than the noise floor (2e-6) in all 3 seed pairs (amended 22 Dec 2026, before any L run: in at least 4 of
  5 seed pairs, seeds 21-25; plus the pre-declared secondary escape-share test; see Changes).
- **Secondary:** the share of children beating their parent's grade by more than the noise floor (L against R,
  one-sided Fisher exact, child level, descriptive); the same at equal wall-clock; time-capped shares.
- **Transfer:** each arm's best strategy (per seed) on the two held-out cases (same units, seeds 6403-6404): reported; L's
  credit claim is stated as "transfers" only if it also beats S, M and R there in 3 of 3 seeds (amended: at least 4 of 5).
- **Record (H2):** each arm's best strategy per seed is pushed by `scripts/eval/push_strategy_64bp.py` from
  `data/constructions/6.4b_medha_llm32b_s11_n2400.json` (1.4539483452), 12 000 000 units, seed 1, on the Mac, and
  certified exactly (`verify_6_4.py`). **Pass:** any certified value < 1.44881 (amended twice; values below 1.4523 and
  1.451299567 are reported as such). A record found by a no-model arm is reported as such, with no credit to the model.

## Not done before the results

- The Einstein Arena construction (1.4523) is not read or used, nor the constructions of the variant-(a) certificates in
  constants/1d.md (only their values, cell counts and titles were read, on 21 Dec 2026).
- No arm's strategy is edited by hand. The cases, the grade, the engine and the budget do not change after the first L
  run starts; if a bug forces a change, every arm is rerun and the change is recorded here.

## Threats to validity

- One model, three seeds. L runs on Kaggle CPUs and the others on the Mac: units make optimiser compute equal, but a
  strategy's own (uncharged) numpy work runs under the same 120 s wall-clock cap on slower CPUs, which handicaps L, if
  anything.
- The graded cases are our own constructions; a strategy that escapes them may not transfer to the n = 2400 record base
  (hence the held-out cases and the push).
- The prompt (problems/signed_search.py) names AlphaEvolve's 1.4557, the Arena's 1.4523 and the best known 1.4512996, and suggests directions
  (move design, targeted moves, acceptance, population, resolution, budget split); it gives no construction.

## Commands

```
# L (Kaggle): gpu-run, rung search-canary-6.4bp-qwen3-32b-awq first, then search-6.4bp-qwen3-32b-awq
# S, M, R (Mac), each seed in 21 22 23:
python scripts/run/run_discovery.py --problem 6.4bp --seed-program problem --control --fitness graded \
    --selection puct --islands 2 --children 2 --budget-s 120 --driver plain --workers 2 --seed 21 \
    --generations 100000 --minutes 90 --out results/search64bp/S-s21
#   (M: --mutation-control, out M-s21; R: --family-control random, out R-s21)
# record push of each arm's best strategy:
python scripts/eval/push_strategy_64bp.py --run results/search64bp/R-s21 --units 12000000 --out results/search64bp/push/R-s21.json
```

## Changes after registration

- **21 Dec 2026 (before any L run; S/M/R seed 21 were running, unaffected): the record threshold.** H2 said "below
  1.4523", the Einstein Arena paper's value. Its Appendix A.5 confirms that 1.4523 is our variant (b) with our score,
  2n max(v∗v) / (Σv)². But max f∗f ≤ max |f∗f| for every f, so every certificate for variant (a) also bounds (b), and
  the best (a) certificate in Tao's optimization-constants repository (constants/1d.md, snapshot 19 Dec 2026) is
  1.451299567136525 ([NW2026-1dC], 17 Dec 2026, about 13 million cells, unrefereed, with a replay script; 1.4513064 at
  102400 cells, Nov 2026). The threshold is therefore 1.451299567136525; values below 1.4523 are reported as "below the
  Arena's value". The H1 design (cases, grade, engine, budget, arms) is unchanged.
- **21 Dec 2026: the prompt's standing line** (problems/signed_search.py prompt_block) now names the best known 1.4512996
  next to 1.4557 and 1.4523. It is part of the LLM arm's prompt only; no L run had started.
- **21 Dec 2026 (exploratory, outside the protocol):** the R arm's seed-21 record track found a construction on the
  graded case llm32b_s12 that certifies C′ ≤ 1.4529596991 at n = 600 (data/constructions/6.4b_medha_search_R_s21_n600.json).
  It is being pushed to n = 1200 and 2400 by lbfgs_6_4.py. This is not the pre-registered push (which starts each arm's
  best strategy from the n = 2400 base) and is reported separately, with no credit to any model.
- **21 Dec 2026 (exploratory, outside the protocol): a basin hunt below the best known value.** A Claude Code sub-agent
  varied that R-arm strategy (scripts/eval/basin_hunt_64b.py, 103 runs, 169 M units) and found basins at n = 600 down
  to 1.4509104122; pushed to n = 2400 the best certifies C′ ≤ 1.4501433047, below the threshold then in force
  (1.451299567) but ABOVE the live leaderboard's 1.44881 (next entry). It is NOT an H2 pass: H2 is defined by pushing each arm's best strategy from the record base. Credit: classical search, no
  model. The pre-registered comparison (H1, H2) is unchanged and still needs the L arm. The hunt and pushes used Mac
  CPU, so the S/M/R arms for seeds 22-23 were deferred.
- **21 Dec 2026, late: the record threshold, second amendment.** The live Einstein Arena leaderboard for this exact
  score ("Third Autocorrelation Inequality (Upper Bound)", |max(convolve(f, f)·dx)| / (Σ f·dx)², read from the user's
  screenshot) shows 1.44881 (HouseOfVibe), 1.44885, 1.44911, 1.44912, 1.45081, five decimals displayed. These are
  below the 19 Dec literature snapshot's 1.451299567, which therefore was not the best known. H2's threshold is now
  1.44881 (a displayed value; a claim must clear it by more than its rounding, 5e-6). Our 1.4501433047 is 1.3e-3 above
  it. The leaderboard's constructions are not read. The prompt's standing line now names 1.44881 (no L run had started).
- **22 Dec 2026 (exploratory, outside the protocol): below the live record.** Iterated basin hunting (scripts/eval/
  basin_hunt2_64b.py) and resolution pushes certify C′ ≤ 1.4487828639 (deep600_1000005, n = 1200) and 1.4487895753
  (b2_900004, n = 2400), both below 1.44881 (leaderboard re-checked 22 Dec). Classical search, no model credit; it is
  NOT an H2 pass (H2 pushes each arm's best strategy from the record base) and does not bear on H1.

- **22 Dec 2026 (before any L run): more power, and a pre-declared secondary metric** (prompted by an adversarial
  review: with n = 3 and a best-of-run rule, a 3/3 pass has probability 1/8 under exchangeability and a fail is
  inconclusive).
  - **Seeds:** every arm (L, S, M, R) runs seeds 21-25 (was 21-23). L: rung `search-6.4bp-qwen3-32b-awq` (seeds 21-23)
    plus rung `search-6.4bp-qwen3-32b-awq-b` (seeds 24-25; a Kaggle session is capped at 12 h). Controls on the Mac.
  - **Primary (H1), amended:** L's best grade within the matched program count is better than each of S, M and R by more
    than the noise floor in **at least 4 of 5** seed pairs. The original 3-of-3 rule on seeds 21-23 is also reported.
  - **Secondary, pre-declared (escape share):** for each graded program, it ESCAPES if on at least one graded case its
    final R_b is below that case's (converged) start value by more than tau = 1e-4 (the seed strategy's in-basin gain
    is at most ~4e-5 per case, so tau marks leaving the basin, not polishing it). Compare the share of escaping programs
    of L against M and against R at the matched program count: per seed, one-sided Fisher exact; pooled over the 5
    seeds, a one-sided Cochran-Mantel-Haenszel test stratified by seed; report the shares with Wilson 95% intervals
    and the pooled odds ratio. S is reported but not tested (it reruns one deterministic program).
  - **Noise floor:** the frozen graded cases' seed-strategy grade sd is re-measured before L runs
    (results/reviewfix/noise_frozen.out); if it differs from 4.3e-7 the floor is set to 5 times the new sd and recorded
    here before L runs.
  - **Disclosed differences between arms:** L uses --driver graph and the small-model / proposal-quality prompt options
    (the 0.995 novelty filter is inactive under graded fitness, loop.py); S/M/R use --driver plain. A driver-equivalence
    check (the same S seed under both drivers) is run before L (results/reviewfix/drv_*); its result is recorded here.

- **22 Dec 2026 (before any L run): the pre-L checks promised above, recorded.**
  - **Noise floor on the frozen graded cases:** seed-strategy grade -1.4562394, sd 3.82e-7 over seed bases 6400/7400/8400
    (results/reviewfix/noise_frozen.out). 5 x sd = 1.9e-6, so the registered floor 2e-6 stands unchanged.
  - **Driver equivalence:** the S arm (seed 21, 2 generations) under --driver plain and --driver graph gives an identical
    fitness sequence (10 programs) and bit-identical best heights; only wall-clock seconds differ
    (results/reviewfix/drv_plain, drv_graph). The driver is not a confound between L and S/M/R.
  - **Counterfactual for the credit chain (exploratory):** the seed strategy with its re-polish sharpness CBETA lowered to
    300 or 30 (one seed base) gains nothing (grade -1.4562572, the converged starts), while CBETA 3000 gives the seed's
    -1.4562390 (results/reviewfix/cbeta*.out). Low re-polish sharpness alone does not escape; the R-arm strategy's escape
    needs its combination of moves (segment reverse / splice, coarse exploration, Metropolis acceptance, population).

- **23 Dec 2026 (after an independent review of the draft; before any L output has been seen; the L canary is the only
  L run started, and the main L rungs had not been launched).**
  - **Disclosure of what the 22 Dec amendment (f62343e) saw:** it was made after the S, M and R seed-21 runs (21 Dec)
    and after the basin hunts that started from the R-s21 strategy, but before any L run. It is stated so in the paper.
  - **Counting fix (a bug, not a change of intent):** analyze_64bp.py counted the island "migrant" copy (a zero-cost
    duplicate of an island's best program, eval_seconds 0) as a child. Migrants are excluded, and so are children
    rejected before grading (no graded case, 0 units), so K counts programs that consumed optimiser units and equal K is
    equal optimiser compute. Corrected control escapes: S 0/736, M 1/736, R 55/748 (R per seed 12/144, 16/152, 9/152,
    5/148, 13/152).
  - **Hardware:** grading is deterministic in units, but Kaggle cases can hit the wall-clock cap (time_capped) where the
    Mac does not. Every L program is re-graded on the Mac with the same code, cases and seeds. If any L child has a
    time-capped case on Kaggle, the Mac grades replace the Kaggle grades for all L programs in H1 and the secondary;
    both are reported either way.
  - **Selection on fixed seeds (robustness, secondary):** each arm's best program per seed is re-graded on three fresh
    strategy-RNG seed bases fixed here (9400, 10400, 11400), not used before. Reported: whether L's fresh-seed grade
    is still below all three controls' fresh-seed grades in >= 4 of 5 seeds. H1 as registered stays the primary.
  - **Secondary, run level:** the per-seed Fisher and pooled CMH tests treat children as independent although they share
    lineages; they become descriptive. The secondary test is a one-sided sign test over the 5 seeds of "L's escape share
    is higher than the control's", alpha 0.05, Holm-corrected over the two comparisons (L vs M, L vs R).
  - The primary H1 (L below S, M and R by more than 2e-6 in >= 4 of 5 seeds at matched K) is unchanged.

- **23 Dec 2026, correction to the amendment above (before any L output):** with 5 seeds the smallest one-sided
  sign-test p is 1/32 = 0.031, above Holm's first threshold 0.025, so the run-level secondary as written could never
  reject. Corrected: the secondary is ONE pre-specified comparison, L vs R (the random-strategy arm, the only control
  with a non-trivial escape share; M escapes 1/736 and is reported, not tested), one-sided sign test over the 5 seeds at
  alpha 0.05, i.e. it passes only if L's escape share is higher than R's in all 5 seeds (p = 1/32). No multiplicity
  correction is needed for a single test. Everything else in the amendment above stands.

- **23 Dec 2026, after the L canary (search-canary-6.4bp-qwen3-32b-awq, 2 generations, 4 children) and before the
  main L runs:** the canary's only use is technical, and we record all of it. All 4 children parsed, passed the frame
  checks and ran; grades -1.4562572, -1.4562378, -1.4562374, -1.4562547 (the seed -1.4562390); no escape (largest case
  gain 3.9e-5). But Kaggle hit the per-case wall-clock cap (0.9 x 120 s = 108 s) in 7 of 12 child cases, which then got
  82-89% of their 120,000 units; the seed's cases took 91-101 s there (about 25-36 s on the Mac). The cap is a safety
  cap, the units are the registered budget, no S/M/R case hit the cap, and a strategy cannot read the clock, so the cap
  is raised to 0.9 x 480 = 432 s per case (problems/signed_search.py DEFAULT_BUDGET_S) for every arm; no control
  result changes. The Mac re-grade of L programs (above) stays. Fewer L children fit in the 90 min per seed; K matching
  (L's unit-consuming child count) handles that.

## Results

(not yet run)
