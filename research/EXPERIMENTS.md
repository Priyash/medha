# Experiment log: every experiment and test, with outcomes (16-20 Dec 2026)

> **Correction (20 Dec 2026, after a literature check):** our certified values are **not** best known values. 6.2
> (best 1.5026646134) and 6.6 (best 0.4103779773, Chen and Gu, arXiv 2610.18888) were beaten in October and November
> 2026. 6.3, 6.4 and 6.5 are behind newer values, and 6.50 matches them. The best published 6.4(b) value is 1.4523, not
> 1.4557 (and, 21 Dec: every 6.4(a) certificate also bounds 6.4(b), so the best known value of both is the (a)
> certificate 1.451299567136525 of Tao's constants/1d.md, 17 Dec 2026). Claims of "new records" in this draft must be reframed or the bounds improved. See docs/results.html
> section 1a.


Each row lists what was tried, where its outputs are (`results/`, archived with the release), its outcome, and a commit.
Negative and null results are included on purpose.

## A. Certified records (classical optimisation inside the discovery loop; no LLM unless stated)

| Problem | Experiment | Outcome (certified, exact) | Commit |
|---|---|---|---|
| 6.2 first autocorrelation | L-BFGS with continuation: 42,208, then 84,416 (gentle 0.2% refill; a 2% refill failed at 1.502997), then 168,832 | C ≤ 1.5027841282, then 1.5027682281, then **1.5027571268** (two independent checkers) | 7cfc0bc, 83d6df3 |
| 6.6 lower bound | continuation to m = 1600, 5000 and 10,000; resolution cap raised to 20,000 | C ≥ 0.410238, then 0.410327, then **0.410346381562** (two checkers); ceiling about 0.41037 | aefe548, 75fea5d |
| 6.6 | the discovery loop with the seed program and promotion only | 0.410303911342 (beat the then-record) | aefe548 |
| 6.3 second autocorrelation | refined from AlphaEvolve's construction | **0.9613352427** | 3862009 |
| 6.4(a) signed | from scratch, 8 minutes | **1.4666225787** | 3862009 |
| 6.4(b) signed | from scratch | 1.4628787, then 1.459868 (does not beat 1.4557) | 3862009 |
| 6.5 Erdős overlap | from TTT-Discover's construction / from scratch | **0.3808728433** / 0.381025 (does not beat the record) | 3862009 |
| 6.50 distance ratios (2D n=16, 3D n=14) | from scratch | **12.8892299077**, **4.1657834746** | 3862009 |
| 6.59 isosceles-free grid | tabu search over symmetric orbits | 164 (equals the record) | — |
| 6.60 no five on a sphere (n=12) | strong tabu seed, from scratch | **33** (equals the record); n = 11: 30 vs 31 | 1ed9a25 |
| 6.61, 6.42 | implemented with exact scorers | not pushed | 51cde87 |

## B. The LLM discovery loop on local search (negative results and diagnosis)

| Experiment | Outcome | Commit |
|---|---|---|
| Session 1 (Qwen3-4B on 6.2, 11 h) | 1.5636; a 40-line baseline reaches 1.515 | earlier |
| 6.2 seed-only control (200 min) | 95% of children tied their start; PUCT expanded the newest generation 98.7% of the time | earlier |
| MLX pilot and thinking pilot (Qwen3-8B) | full rewrites truncated (the seed is about 3,200 tokens); the server crashed under 4 long requests | 79801ae |
| 6.60 pilot, 8B, graded fitness | 29% valid; 21 of 48 children repeated an earlier program; the seed-only control reached 33 | 1ed9a25 |
| Controlled proposal study (8B, 5 arms, 56 samples) | copies of the example programs; thinking costs time without adding substance; none beat the seed | 3614780 |
| 14B pilot with the small-model fixes | 69% valid, 0% copies; the in-run +1.95 was a timing artefact (+0.37 on fresh seeds) | 5c740c3 |
| Registered 14B pair on 6.60 (deterministic grading) | +0.05 against a noise floor of 1.2; no gain | 4d03897 |
| Headroom on 6.60 | the best retuning +1.0 ± 0.35; no structural method beats the seed | 601be57 |
| Failure decomposition | ideation 0/10; implementation 5/5 (all discarded by the text-duplicate filter); selection fine | 601be57 |

## C. Structured families ("Sketch and Fit"): the positive result

| Experiment | Outcome | Commit |
|---|---|---|
| 6.4(b) pilot (simple family) | the LLM beat its seed by +0.0087 (noise floor 0.004); the control 0 | 3dbc55f |
| 6.4(b) seeds 1-3 (rich family, 90 min each) | LLM 19/96, 9/92 and 17/108 improving children; control 0/1,280 | becc0fa, 36b8343, e9cebfd |
| Random-family ablation (no LLM) | 0/260 improving children | 3ccf7f4 |
| Hybrid: classical optimiser from each arm's best | LLM 1.4579983, 1.4569358 and 1.4576437; control 1.4603270 (all certified) | 5ffa256, 36b8343, e9cebfd |
| Iteration: corrections on top of the 1.45694 construction | LLM 0/116, control 0/360: a plateau | (this log) |
| Resolution push on the best hybrid (n = 2400, 60 min) | **C′ ≤ 1.4565956537** (certified); converging at this resolution; 0.0009 from 1.4557 | (this commit) |
| Qwen3-32B-AWQ, rich_ideas + in-loop refinement (Kaggle, 3 seeds × 90 min; results/push64b-32b) | certified 1.4544814, 1.4548340, 1.4547688 at n = 1200; pushed to n = 2400: **C′ ≤ 1.4539483452**, 1.4543688, 1.4542615. Below AlphaEvolve's 1.4557 and the Arena list's 1.454555; 1.6e-3 above 1.4523 | (this commit) |
| Matched no-LLM control (random families, same seed program and refinement, Mac, 90 min) | **1.4548561** (34 generations, against the LLM's 15–18): the LLM seeds' range. Before refinement the LLM's families beat the seed 18 and 19 times (seeds 11 and 12) against at most 1: the refiner erases the LLM's advantage. Not credited to the LLM | (this commit) |
| Edge-singular sub-grid terms (scripts/eval/edge_singular_64b.py) on the n = 2400 best | no gain alone (α → 0); joint re-fit at n = 4800 from the α = ½ start: **C′ ≤ 1.4538013501**, 4.7e-6 below the plain n = 4800 push (1.4538060728) | (this commit) |
| Search-program mode 6.4bp built (problems/signed_search.py; research/PREREG_64bp.md) | units budget, 3 graded converged-optimum cases + 2 held out; seed grade gain 1.6e-5 (sd 4.3e-7); naive hopping never escapes; restarts help only on a weak optimum; 19 tests; controls S/M/R seed 21 started on the Mac | (this commit) |
| 6.4bp controls, seed 21 (Mac, 90 min) | best case values: S 1.45521, M 1.45507, R **1.45296** (a random strategy escaped a converged optimum) | (this commit) |
| 6.4bp L arm, Qwen3-32B-AWQ (Kaggle, seeds 21-25, 90 min each; 185 graded children, 30/38/34/41/42; Mac re-grade primary because one Kaggle child in seed 24 was time-capped; results/search64bp/analysis_mac.txt, analysis_kaggle.txt) | **H1 FAIL**: L beats S, M and R at matched K in 1 of 5 seeds (seed 24: L 1.4559945 vs R 1.4562118); L beats S and M in 5 of 5 but loses to R in 4. **Pre-specified secondary FAIL**: L's escape share above R's in 4 of 5 (sign test p = 0.188). Descriptive: escapes L 31/185, R 16/185, M 0/185; CMH L vs R p = 0.009, OR 2.13; L vs M 5/5 (p = 0.031, not a pre-specified test after the 23 Dec correction). Equal wall-clock: L behind R in 5 of 5. Paper B v3.0 §6.3 | 66968a6 |
| 6.4bp Mac re-grade of every L child (scripts/eval/regrade_64bp.py; results/search64bp/L-mac.log) | Kaggle vs Mac grades of uncapped children differ by up to 3.6e-4 (seed 23 best 1.4555908 Kaggle vs 1.4559493 Mac); escape counts change (seed 25: 1/42 vs 4/42). Same program on one machine re-grades identically. Lesson: grade every arm on one machine | 66968a6 |
| 6.4bp fresh-seed robustness (bases 9400/10400/11400; fresh_s21-23_mac.log, fresh_s24-25.log) | L below S, M and R on fresh seeds in seeds 22 and 24 only: 2 of 5, does not hold. R's seed-22 best 1.4555981 -> 1.4559045 on fresh seeds (selection on noise); L's bests move by at most 1.1e-4 | 66968a6 |
| 6.4bp strategy pushes (H2; each arm's best within K, seeds 21-23, plus the seed strategy; from the n = 2400 base 1.4539483452, 6,000,000 units; results/search64bp/push/) | only **R-s21** gains: certified **1.4532501832**; L (s21 full budget, 4408 s; s22 stops after 42,998 units; s23 full budget), M, S and the seed: no gain. H2 not met. Deviations: the PREREG text says 12,000,000 units (its script says 6,000,000); seeds 24-25 not pushed | 66968a6 |
| Resolution rung n = 19200 of deep1200_1000301 (results/record64b/deep1200_1000301_n19200.log) | no gain in 204 cycles; stopped. The ladder has reached its ceiling; the record stays 1.4481827503 | 66968a6 |
| Reading (Paper B v3.0 §6.7) | the model contribution behind the record entered through the search space (the random-strategy grammar, written by Claude Code), not through the open model in the loop; four confounds (grammar vs from scratch, ~10 generations, n = 600 selection vs n = 2400 target, noise) motivate 6.4bg (research/PREREG_64bg.md, registered before any run: c67762f, 05413d8; results pending) | — |
| Exploratory: R-s21's basin pushed (lbfgs_6_4.py) | certified 1.4529597 (n = 600), 1.4521900 (1200), 1.4518720 (2400): below the Arena's 1.4523 | (this commit) |
| Exploratory: basin hunt from that strategy (scripts/eval/basin_hunt_64b.py, sub-agent, 103 runs, 11.6 CPU-h) | 4 certified n = 600 basins 1.4509104-1.4512534 (3 families), all below the best known 1.451299567 | (this commit) |
| Exploratory: resolution pushes of the basins (lbfgs_6_4.py, n = 1200, 2400; two exact checkers) | **C′ ≤ 1.4501433047** (r0071, n = 2400); r0062 1.4501543, r0049 1.4502420, r0005 1.4504275: below the Arena paper's 1.4523 and the best (a) certificate, but 1.3e-3 ABOVE the live Einstein Arena leaderboard (1.44881, 21 Dec): not a record; no LLM credit | (this commit) |
| Exploratory: focused batch (24 runs of r0071's config launched, 20 completed, 4M units) + second-generation hunt with iterated deepening (scripts/eval/basin_hunt2_64b.py, sub-agent) | b2_900004 1.4495641 (n = 600) -> **1.4487895753** (2400); deep600_1000005 1.4492713 (600) -> **C′ ≤ 1.4487828639** (1200): below the live Einstein Arena record 1.44881 (re-checked 22 Dec); no LLM credit | (this commit) |
| Statistics | Fisher LLM vs random p = 7.9e-12, vs control p = 3.9e-24 (child level, descriptive); run level 3/3 vs 0/3 | 78b0171 |
| Structured 6.2s, 6.3s, 6.6s | headroom calibrated; LLM runs pending (Kaggle) | 0deed59 |
| Bin packing (non-maths), one seed | held-out test: **LLM 2.76%** vs random heuristics 2.95% vs best fit 4.24% excess | (this commit) |
| 6.5 building on the best existing solution | queued on the Mac and on Kaggle | — |

## D. Infrastructure checks

- Test suite: about 660 tests. They pass in an exact replica of CI (clean checkout, CI's packages only): 653 passed and
  10 skipped (optional packages or git-ignored data).
- Fixed along the way:
  - tests that read git-ignored third-party data;
  - a timing-sensitive test;
  - a LangGraph assumption;
  - queue loops that matched their own command line;
  - the AWQ launch ladder on T4s.
- Certification:
  - every record is exact (rational or integer) and rounded in the safe direction;
  - 6.2 and 6.6 were re-derived by a separate AI agent's checker;
  - the others are checked by in-house verifiers so far.

## E. After the literature check (20 Dec 2026): attempts on the current published records

| Target (current best) | Attempt | Outcome |
|---|---|---|
| 6.2 (1.5026646134, Lean repository) | the published 262,144-step construction decoded independently (exact S and M reproduced; `verify_6_2_big.py`); refinements: doubling with refill (A), with no refill (C), extreme-sharpness polish (D) | A worse (1.502677); C and D certify **exactly equal** to the published value: a strict local optimum for our methods. Stopped |
| 6.6 (0.4103779773, Chen and Gu) | point-mass plus monotone polynomial family, refined by step-function L-BFGS | 0.410357581028 (m=10000, certified); 0.410367880787 at m=19996 (certified); 9.7e-6 short; resolution extrapolates to about a tie |
| 95a ring loading (9/8) | our 6.61 scorer (definition matches); search at m=12-26 | best 47/42 (Yadav's value); 9/8 not reached (its instance is not public) |
| 68a Korenblum (upper, 0.6778994, Wang 2008) | exact certifier (Schur–Cohn zero count, rational checks); 10-fold polynomial family | certified kappa < 0.6778994879; equal to Wang's to 7 digits; the family's limit. A new structure is needed: LLM run pending (random-family control running) |
| 68a Korenblum, sketch and fit (14B, 90 min, from the 10-fold seed) | LLM best family 0.678324 (the random-family control 0.679236); hybrid (opt_68a.py from the LLM's structure, degree 60, 25 min) certifies kappa < 0.6778996618, 2.6e-7 above Wang; the classical best 0.6778994879 stands. Not beaten |
