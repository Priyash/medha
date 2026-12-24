# Who Gets the Credit? Matched No-Model Controls for LLM-Guided Mathematical Search

<!-- Author notes, provenance and source inconsistencies: research/paper/draft_system_v2_notes.md (not for submission). -->

*[AUTHOR] (name, affiliation, contact). Draft v3.0, 24 Dec 2026. Target: TMLR.*

*Markers: **[PENDING: ...]** marks an experiment that has not run; its result will replace the marker. **[CHECK: ...]**
marks a fact or reference still to be verified. **[FINAL VALUE: ...]** marks a number that is still moving.
**[COMMIT: ...]** marks a commit hash to be added. **[AUTHOR: ...]** marks a decision or fact only the author can
supply. Appendix A lists every marker and ends with a changelog.*

---

## Abstract

LLM-guided program search has produced new mathematical constructions. Published ablations remove parts of these
systems but keep the language model, so it is rarely known how much of a gain comes from the model rather than from the
scaffold, its search space and its numerical optimiser. We measure this with open models (Qwen3 8B, 14B and 32B), exact
rational certificates, and no-model controls (seed-only, parametric-mutation, random-structure and random-strategy) that
get the same optimiser budget, counted in evaluations. We study three settings, which differ in problem, model,
optimiser and protocol, so we describe each on its own.

1. **Improving a strong local-search heuristic.** The benchmark could not detect a model contribution. A headroom
   analysis shows that no program gains more than about one noise floor.
2. **Writing structure for a fixed optimiser.** The model's structures beat random ones before refinement: 9 of 9 LLM
   runs produced seed-beating structures, against 0 of 4 random-structure runs. After strong in-loop refinement, six
   Qwen3-32B runs (two batches of 3 with identical arguments) were compared with 3 random-structure control runs. The
   LLM is ahead in 17 of 18 run pairs when optimiser compute is matched by number of refinements, but in only 14 of 18
   at equal wall-clock and 14 of 18 after a common high-resolution push. The second batch fails our pre-written decision
   rule: it is ahead in only 5 of 9 pairs after the push (and 5 of 9 at equal wall-clock). So the structural advantage
   is consistent at matched refinements but not reliable at equal wall-clock or after the push, and the variance
   between runs is large. The LLM's prompt carried notes distilled from earlier LLM runs, and no control received
   equivalent information.
3. **Writing search strategies (pre-registered).** Qwen3-32B wrote search strategies from scratch for a fixed,
   evaluation-budgeted optimiser. It failed the pre-registered primary test: its best strategy beat all three matched
   controls in 1 of 5 seeds (4 needed); it beat the seed-only and mutation controls in all 5 but the random-strategy
   control in only 1. It also failed the pre-registered secondary: its
   share of programs that escape a converged optimum was higher than the random-strategy control's in 4 of 5 seeds
   (5 needed; sign test p = 0.19). Descriptively, it escaped more often than the controls (pooled 31 of 185 programs,
   against 16 of 185 for random strategies and 0 of 185 for mutation), but its best values were worse than the random
   control's in 4 of 5 seeds. No LLM strategy gained when pushed from our n = 2400 record base; one random-strategy
   program did.

In the third setting the main finding is about *where* model contributions entered. The step that mattered for our best
value was the search space: a random-strategy grammar written for this project by a frontier coding agent (Claude Code). A random draw from
that grammar gave the strategy from which classical basin hunting reached a certified value below the live leaderboard.
The open model in the loop did not beat random draws from that grammar on peak value. This is an attribution result for
one pipeline, not evidence that LLMs do not help. Two measurement lessons came with it: grades of the same program
differed by up to 3.6 × 10⁻⁴ between two CPUs, and a best-of-run "win" by the random control did not survive fresh seeds.
A registered follow-up gives every arm the same grammar (Section 6.8). We give a protocol for attribution that others can
adopt.

---

## 1. Introduction

Program-search systems pair a language model with an evaluator. The model proposes programs that construct or search
for mathematical objects, the evaluator scores them, and an evolutionary archive keeps the best ones. FunSearch [1],
AlphaEvolve [2, 3] and their successors [4-7] report new constructions this way. These systems combine several sources
of gain:
- a seed program;
- a numerical optimiser, often a strong one, such as L-BFGS, Adam with linear programming, or SLSQP with simulated
  annealing [4, 5];
- a selection scheme;
- the compute budget;
- the model.

The ablations we found remove one component at a time **but keep the model** (Section 8). So a reader cannot tell what
the same scaffold, with the same optimiser and budget but no model, would have found. We call this the *attribution
gap*.

We measure attribution directly. For every LLM arm we run one or more **no-model controls**. A control uses the same
loop, seed, optimiser and optimiser budget, but replaces the model's proposals with one of:
- (a) the seed itself;
- (b) random perturbations of the seed's constants;
- (c) random structures from a fixed grammar;
- (d) random search strategies from a fixed grammar.

**Three settings, described separately.** The settings below came one after another, each designed after the previous
one's result. They differ in problem (6.60 against 6.4(b)), model (8B/14B against 14B/32B), optimiser (an exact tabu
engine, a family fitter, a free-height refiner, a units-budgeted L-BFGS engine), headroom, and protocol. So they are
**not** a controlled comparison of "where in the pipeline the model acts", and we draw no cross-setting causal
conclusion.

1. **Improving a strong local-search heuristic (Section 4).** The benchmark could not detect a contribution from the
   models (Qwen3 8B and 14B). The registered comparison had one run per arm, and its pass rule was for an LLM-credited
   record. A headroom analysis shows that the most any program gains is about one noise floor, which one grading cannot
   detect. A failure decomposition shows the model rarely proposed the one fix that mattered. It also exposed two
   defects in our own system.
2. **Structure, then refinement (Section 5).** The model writes a short parametrised family and a fixed optimiser fits
   it. Before refinement the model's families are better than random ones: 9 of 9 LLM runs (14B and 32B) against 0 of 4
   random-family runs. With a strong in-loop refiner we ran two batches of three Qwen3-32B runs with identical
   arguments against the same three random-family control runs. At matched optimiser compute (equal numbers of
   refinements) the LLM is ahead in 17 of 18 run pairs (9 of 9, then 8 of 9). At equal wall-clock and after a common
   n = 2400 push it is ahead in 14 of 18 (9 of 9, then 5 of 9 on each). The first batch meets the decision rule written
   before control seeds 12-13 ran (Section 5.4); the second batch fails it. We read this as a structural advantage that
   is consistent at matched refinements but not reliable at equal wall-clock or after the push, with large variance
   between runs. The caveats: one problem, one model family, 3 control runs, prompt notes distilled from earlier LLM
   runs that no control receives, a different driver and machine, and no mutation control.
3. **Search strategy (Section 6).** The model writes the strategy that drives a fixed optimiser between basins, under a
   budget counted in optimiser evaluations. In the pre-registered comparison with three no-model controls (5 seeds,
   matched numbers of graded programs), Qwen3-32B-AWQ **fails** the primary rule: its best grade beats all three
   controls in 1 of 5 seeds (at least 4 needed). It also fails the pre-specified secondary: its escape share beats the
   random-strategy control's in 4 of 5 seeds (5 needed, p = 0.19). Descriptively, the model's strategies escape
   converged optima more often than the controls' (31 of 185 programs, against 16 of 185 for random strategies, 0 of 185
   for mutation and 0 of 185 for seed-only), but escape to shallower basins: random strategies reach the better best
   value in 4 of 5 seeds. When each arm's best strategy is pushed from our n = 2400 record base, only one program
   gains, and it is a random strategy (Section 6.6). Separately, that same random strategy was developed by classical
   basin hunting into a certified value below the live Einstein Arena leaderboard (Box 1, Section 6.5). Closed coding
   agents designed and ran that hunt, and a closed coding agent wrote the grammar the random strategy was drawn from.
   No credit goes to the open models under study.

**Where the model contributions entered.** Read together, the 6.4bp results locate the model contribution that
mattered for our best value in the **search space**, not in the loop: a strategy grammar written for this project by a
frontier coding agent, from which a uniform random draw produced the strategy behind the record chain. The open model
writing strategies from scratch did not beat random draws from that grammar on peak value. We state this as an
attribution finding about one pipeline (Section 6.7), with four confounds that a registered follow-up removes
(Section 6.8). It is not evidence that LLMs do not help with search strategy.

**Contributions.**

- **C1. A matched-control protocol for LLM-guided construction search** (Sections 3 and 7). No-model controls get the
  same optimiser compute, counted in evaluations rather than seconds. Pass rules are written before the run. Compute is
  reported both in optimiser units and in LLM tokens and GPU time. Compute-matched random-search baselines are standard
  practice elsewhere, for example in neural architecture search and AutoML [17, 18] and in algorithm configuration
  [CHECK: reference], and we borrow the idea from there. What we add is its use for LLM-guided construction search: in the papers we checked we
  found no such study that matches no-model controls in optimiser compute. The original FunSearch (with its
  Supplementary Information), ELM and Zhang et al. [15] were checked on 22 Dec 2026 (Section 8); none runs such a
  control. This is a statement about the papers we checked, not a survey.
- **C2. A before/after-refinement measurement** (Section 5): structure quality before refinement, the per-refinement
  distribution, and the best value of a run at matched refinements, at equal wall-clock and after a common push, for
  six LLM runs against three random-structure control runs. The readings disagree, which is itself the finding: the
  advantage holds at matched refinements and is not reliable on the other two. Prior work concedes the qualitative
  point that optimisers carry late gains [3, 5].
- **C3. A search-program mode with an evaluation-counted budget and a random-strategy control** (Section 6), following
  AlphaEvolve's search mode [3, §1.3], which is credited here.
- **C4. Measured diagnoses of a negative result** (Section 4): saturation in noise-floor units, and an
  ideation / implementation / selection decomposition.
- **C5. A pre-registered strategy-search test and an attribution of where model contributions entered** (Sections
  6.3-6.7): a failed primary and secondary, reported in full; a cross-machine grading divergence of up to 3.6 × 10⁻⁴ and
  a fresh-seed check that removed one control "win"; and the observation that the contribution behind our best value
  came from a frontier-agent-written search space, not from the open model in the loop.

**What we do not claim.**
- We do not claim that small models cannot help in general.
- We do not claim that LLMs cannot write useful search strategies. Our open model wrote code from scratch against a
  random control that sampled from a grammar of moves known to work; the follow-up in Section 6.8 tests the narrower
  question.
- We claim no credit for any certified value to the open models under study.
- The record path used a closed frontier model (Claude, via Claude Code) as a coding agent. That is a different claim
  from the open-model claim, and we keep the two apart throughout.

**Evidence labels.** Every result carries one of three labels.
- **[P] pre-registered:** the arms, budgets, metric and pass rule were written down before the run
  (`research/DISCOVERY_PLAN.md`, `research/PREREG_64bp.md`), and the result is reported under that rule.
- **[C] confirmatory:** a repeat of an effect seen in an earlier run, under an unchanged protocol, with the comparison
  fixed before the repeat. There was no written pass rule.
- **[E] exploratory:** designed, chosen or analysed after seeing data. This includes every analysis first computed for
  this draft.

**Statistics conventions.**
- The unit of replication is the **run** (one seed of one arm).
- Children, and refinements, within a run share lineages. Child-level Fisher exact p-values, and any pooled
  child-level or refinement-level statistic, are therefore **descriptive** and ignore that clustering.
- Next to each such statistic we give run-level counts and per-seed values.
- Shares have 95% Clopper-Pearson intervals. Mean differences have percentile bootstrap intervals (10,000 resamples
  unless stated).
- We give no bootstrap interval for a best-of-run value, because the maximum of a resample cannot exceed the observed
  maximum.

## 2. Problems, certification and budgets

### 2.1 Problems

We use problems from the catalogue of Georgiev, Gómez-Serrano, Tao and Wagner [3], numbered as there.

- **Problem 6.60:** the largest subset of the 12×12×12 grid with no five points on a common sphere or plane. The value
  is an integer, and the record is 33 [3]. Used in Section 4 (the policy track). The model writes a short tabu-search
  policy. A fixed exact engine, identical in every arm, runs it. A policy that tampers with the engine is rejected
  before evaluation.
- **Problem 6.4(b):** the signed autocorrelation constant, upper bound. For a step function f on (−1/4, 1/4) with n
  equal steps of heights a (any sign), R_b(a) = 2n · max_k (a∗a)_k / (Σ a)², and C′₆.₄ ≤ R_b(a) for every a with
  Σ a ≠ 0. Used in Sections 5 and 6. We chose it because it is the one problem in [B] where our classical optimiser lost
  to the best published value we knew of then (1.459868 from scratch, against AlphaEvolve's 1.4557). Classical
  optimisation of autocorrelation constants has a long history [13, 14].
- Problems 6.2, 6.3 and 6.6 appear only in calibration (Section 4.1) and in an exploratory transfer check
  (Section 6.5).

### 2.2 Certification

Every value we call *certified* is an exact rational upper bound. It is computed from the stored heights in integer
arithmetic and rounded in the safe direction (`scripts/eval/verify_6_4.py`, big-integer Kronecker substitution).

For the values in Section 6.5 we used three exact checkers and one floating-point check:
- `verify_6_4.py`, as above;
- `certify_64b_fast.py`, an NTT over several primes with a CRT bound, cross-checked against big integers;
- a third verifier, `research/verification/p64b_independent.py`, written from the problem definition only and sharing no
  code with the others. It confirms all 33 record files [CHECK: commit its run log];
- a floating-point recomputation with plain numpy and with the leaderboard's own formula,
  |max(convolve(f, f)·dx)| / (Σ f·dx)² with dx = 0.5/n.

All checkers were written by AI coding agents (Section 11). They are independent in method and code, not in authorship.
Each certificate depends only on the stored heights (`data/constructions/6.4b_medha_*.json`).

### 2.3 Standing against the literature, with dates

The standing of 6.4(b) changed **three times** during this work. Each change came from literature we had not yet read.

| date (2026) | best value known to us | source | what changed |
|---|---|---|---|
| to 19 Dec | 1.4557 | AlphaEvolve [2, 3] | starting reference |
| 20 Dec | 1.4523 | Einstein Arena paper [8], table as of May 2026 | first literature check |
| 21 Dec | 1.451299567136525 | best variant-(a) certificate, Tao's optimization-constants repository `constants/1d.md` [11] (snapshot 19 Dec; entry dated 17 Dec 2026, unrefereed) | max f∗f ≤ max \|f∗f\|, so every (a) certificate also bounds (b); pre-registration amendment 1 |
| 21 Dec, late; re-checked 22 Dec 01:02 | 1.44881 (then 1.44885, 1.44911, 1.44912, 1.45081; five decimals shown) | live Einstein Arena leaderboard [8], "Third Autocorrelation Inequality (Upper Bound)", read from screenshots | pre-registration amendment 2 |

The Arena paper's Appendix A.5 confirms that its problem is our variant (b) with our score. We did not read or use any
leaderboard construction, nor the constructions of the (a) certificates. We read only their values, cell counts and
titles. One leaderboard file was downloaded and never opened; Box 1 gives its timeline. [CHECK: screenshot of the live
leaderboard at submission time, with date.]

### 2.4 Budgets and noise floors

- **Graded fitness.** A program is scored as a search method. It runs on a fixed benchmark of cases with fixed seeds,
  and its grade is the sum or mean of its case scores.
  - 6.60: n = 10, 11, 12 × 3 seeds, 800 deterministic policy steps per case.
  - Structured 6.4(b): three fixed seeds at the target resolution, with a fitter budget counted in family calls.
  - 6.4(b) search mode: three converged optima at n = 600 with 120,000 engine units each (Section 6.1).
- **Engine units (search mode).** One objective-and-gradient evaluation of m heights costs m/600 units, and a score or
  autoconvolution costs 0.05·m/600 (`medha/discovery/seeds/signed_search_engine.py`). Equal units means equal optimiser
  compute on any machine. The wall-clock limit (90% of 120 s per case for S/M/R and the L canary; 90% of 480 s for the main
  L runs, see Section 6.2) is only a safety cap. A case that hits it is flagged.
- **Noise floors.**
  - 1.2 for the deterministic 6.60 benchmark (seed grade sd 1.16 over five calibration seed sets).
  - 0.004 for structured 6.4(b).
  - 2 × 10⁻⁶ for the 6.4(b) search mode. This is about 5 sd of the seed strategy's grade over seed bases, but the sd was
    measured on an earlier case set (Section 6.1).

## 3. The system and the control family

### 3.1 Loop

**Selection and proposals.**
- Parents are selected by PUCT over an archive with islands.
- Prompts carry the parent, its feedback, inspirations and run notes.
- Children are full rewrites or SEARCH/REPLACE edits.

**Evaluation.**
- Static checks run before evaluation.
- Evaluation is sandboxed and time- or step-budgeted, with exact scorers.
- A promotion stage reruns the top child of each generation with a longer budget.

**Models.** They run locally (MLX, 4-bit, on a 16 GB laptop) or on free Kaggle GPUs (vLLM, 2×T4, tensor-parallel 2).

**Small-model mode** (`--small-model`). The prompt carries idea summaries instead of copyable example code. Each child
gets a different search direction and an instruction to rewrite one named function. The prompt also offers safe engine
helpers and prose guidance.

**Proposal-quality options** (`--proposal-quality`). This flag turns on:
- feedback;
- tolerant diff matching;
- lineage notes every 2 generations;
- a 3,800-token prompt budget;
- a "make one substantive change" instruction;
- a text near-duplicate filter at similarity 0.995.

The loop disables that text filter under graded fitness (`medha/discovery/loop.py`, line 317). So in every graded run
in this paper only exact repeats are refused, and other children are graded and compared by behaviour.

**Drivers.** `--driver graph` (the default) and `--driver plain` run the same propose-check-evaluate-select steps,
orchestrated differently. The LLM arms in Sections 5.3 and 6 used `graph`; their controls used `plain` (Section 3.5).

### 3.2 Structured-family mode (Section 5)

**The editable block** is a family: `family(params, n) → heights`, `init_params(rng)`, and an optional `describe()`.

**The fixed part** is everything else:
- the objective and a projection;
- an engine of helpers: grids, piecewise-linear profiles, cosine and sine series, bumps, edge terms, sigmoids;
- a deterministic fitter. It runs multi-start L-BFGS on a log-sum-exp smoothing with continuation, using an analytic
  gradient in the heights times a forward-difference Jacobian of the family. It then runs Nelder-Mead on the exact
  score for at most 12 parameters. The budget is counted in family calls.

Every evaluation fits the family from `init_params`, so a grade belongs to the family, not to an archived construction
polished again.

**Static checks** refuse:
- a changed fixed part;
- blocks over a length limit (which prevents hard-coded constructions);
- calls to the scorer or the optimiser;
- imports other than numpy and math;
- reflection.

The mode is implemented in `medha/discovery/structured.py`.

**In-loop refinement** (`--refine-k 1`, used in Section 5.3). In each generation that produced a valid child, the best
child's fitted construction is refined by a free-height optimiser at n = 1200, and the refined exact value drives
selection. The refinement is deterministic and budgeted in iterations: 400 L-BFGS steps per sharpness stage and 60
kick-and-rerun cycles (`medha/discovery/loop.py`). So **every refinement costs the same optimiser compute in every
arm**, whatever the machine. A generation with no valid child has no refinement. So the number of refinements, not the
number of generations, is the matched compute.

### 3.3 Search-program mode, 6.4bp (Section 6)

**What the model writes.** Only `strategy(eng, rng)`, at most 90 lines and 6,000 characters
(`medha/discovery/problems/signed_search.py`).

**What the fixed engine owns** (`medha/discovery/seeds/signed_search_engine.py`):
- the objective R_b;
- the optimiser: L-BFGS with Armijo backtracking on a log-sum-exp soft maximum, whose sharpness rises geometrically
  from β_min to β_max;
- the units budget.

It exposes `polish`, `score`, `autoconv`, `resample`, `best` and `units_left`. When the units run out, the engine stops
the current call and returns the best heights any call has met.

**Static checks** refuse:
- a changed fixed part;
- use of engine internals;
- reflection;
- imports other than numpy and math;
- undefined calls;
- any handler that could catch the budget stop.

**Credit to prior work.** This is AlphaEvolve's *search mode* as described by Georgiev et al. [3, §1.3]. In their words:
"Instead of evolving programs that directly generate a construction, AlphaEvolve evolves programs that search for a
construction". In their version each heuristic gets "a fixed time budget (say, 100 seconds)". We change two things: our
budget is counted in optimiser evaluations, and we add a random-strategy control.

### 3.4 The control family

| control | flag | what each child is | informative when |
|---|---|---|---|
| **seed-only (S)** | `--control` | the seed program rerun; no model call | grading is stochastic. Under deterministic grading with fixed case seeds an S child's grade equals the seed's **by construction**, so S is then a determinism check (Sections 5 and 6) |
| **mutation (M)** | `--mutation-control` | the seed with its block constants perturbed (log-normal jitter; in 6.4bp: KICK, CBETA, STAGES, ITERS) | always; it tests "is it just tuning?" Run in Section 6 only (no M control in Section 5) |
| **random structure** | `--family-control random` (6.4bs) | a family drawn from a fixed grammar: piecewise-linear knots, Gaussian and rectangular bumps, exponential and power-law ends, products with the parent's family, symmetric variants | the model writes structure |
| **random strategy (R)** | `--family-control random` (6.4bp; `problems/signed_search_control.py`) | a strategy assembled from a fixed grammar (details below) | the model writes strategy |

The R grammar draws:
- 1-2 moves: an isotropic, interval, smooth or multiplicative kick; an interval reset or reverse; or a splice of two
  population members;
- polish settings: β_min ∈ {30, 300, 3×10³, 3×10⁴}, 3-16 stages, 50-400 iterations;
- greedy, threshold or Metropolis acceptance;
- a population of 1, 2 or 4, and a periodic full polish;
- with probability 0.2, exploration at n/2.

No control ever sees the LLM prompt.

**The grammars encode designer priors.** The author wrote the random-structure and random-strategy grammars with AI
coding agents; the random-strategy grammar (`problems/signed_search_control.py`, commit `1cf06a1`) was written by Claude
Code, a closed frontier model, for this project. The grammars contain the same move vocabulary that the LLM prompt
suggests. The 6.4bp prompt's `SEARCH_DIRECTIONS` name interval moves, reflecting a segment, Metropolis acceptance,
splicing and coarse-to-fine schedules. The prompt was frozen at pre-registration (commit `1cf06a1`); since then only its
one-line statement of the best known value has changed. So R is a strong control. It is not, though, a test of "the
model's choices within a shared vocabulary against random choices within it". The model received the vocabulary as
prose and had to write working code from scratch; R samples complete, working implementations of it. So R and L differ
in more than who chooses (Section 6.7, confound (i)). Neither arm tests where the vocabulary came from.

### 3.5 Differences between LLM arms and their controls

The arms of one comparison are matched in seed, optimiser, budget per program and grading. They also differ in ways
other than the proposer:

| comparison | difference | direction of possible bias |
|---|---|---|
| 6.4bp (Section 6): L vs S/M/R | L uses `--driver graph` (default) and `--small-model --proposal-quality`; S/M/R use `--driver plain` | **checked**: the S arm (seed 21, 2 generations, 10 programs) under both drivers gives an identical fitness sequence and bit-identical best heights; only wall-clock differs (`results/reviewfix/drv_plain`, `drv_graph`). The prompt options affect only L's prompt and parsing |
| 6.4bp | L runs on Kaggle, S/M/R on the Mac | optimiser compute is equal in units; uncharged strategy work runs under the same wall-clock cap on slower CPUs (Section 9); against L, if anything. **Measured**: one L child was time-capped on Kaggle (seed 24), and Kaggle and Mac grades of uncapped L children differ by up to 3.6 × 10⁻⁴ (Section 6.3). By the registered rule, Mac grades are primary for all L programs, so every H1 comparison is between Mac grades |
| 32B structured (Section 5.3): LLM vs random families (both batches) | LLM: `--seed-program problem:rich_ideas`, whose prompt notes are distilled from earlier LLM runs (structures that worked for the **14B runs** of Section 5.2; `data/ideas/6.4b_rich_ideas.json`); no control receives equivalent information | the 32B runs are **not an independent replication** of Section 5.2; the notes favour the LLM |
| 32B structured | LLM `--driver graph` on Kaggle; control `--driver plain` on the Mac | per-refinement compute is equal; wall-clock gives the controls 34-36 refinements against the LLM's 14-16 (Section 5.4); the 6.4bp driver check suggests the driver is not a confound, but it was not repeated in this mode |
| 32B structured | no mutation control was run | "is it just tuning?" is untested in this setting |
| 14B structured (Section 5.2) | both arms `--driver plain` on the Mac; one random-family run against three LLM runs | — |

### 3.6 Registration

Before each registered session we wrote down the arms, budgets, seeds and pass rule. Every amendment was recorded, with
its date and reason, before the runs it affected:
- the 6.60 session-4 registration and its amendments 2-3: `research/DISCOVERY_PLAN.md`;
- the 6.4bp registration: `research/PREREG_64bp.md`, commit `1cf06a1`. It was amended in commits `67c3aac` and
  `79fe0c8` (the threshold), `f62343e` (5 seeds, H1 at least 4 of 5, a pre-declared escape-share secondary),
  `3b0de43` (the pre-L checks), `2452192` (23 Dec: counting fix, Mac re-grade, fresh-seed re-grade, run-level
  secondary; Section 6.2), its same-day correction (in `537875c`), and `dd51f54` (23 Dec 14:29 IST: the raised
  per-case cap after the canary). `dd51f54` is the final version before the main L runs: the first main L rung was
  launched at 14:37 IST (run `search-6.4bp-qwen3-32b-awq-20261223-090724`, a UTC timestamp) and the second
  (seeds 24-25) at 21:57 IST (`…-awq-b-20261223-162708`) [COMMIT: confirm against the Kaggle logs]. All of these came
  before any L output was seen.
- the 6.4bg follow-up: `research/PREREG_64bg.md`, commit `c67762f` (24 Dec 2026, 22:30 IST), with its code and
  implementation amendment in `05413d8` and its target noise floor in `5398ecb`, all before any 6.4bg LLM output
  (Section 6.8).
- **What the amendments saw.** "Before any L run" does not mean "before any data". The 22 Dec amendment `f62343e`
  (22 Dec 13:15 IST) came **after** the S, M and R seed-21 runs (21 Dec) and after the basin hunts that started from
  the R-s21 strategy (Box 1). It therefore knew that R had escaped on seed 21 and how high R's seed-21 bar was when it
  changed the rule from 3 of 3 seeds to at least 4 of 5 and added the escape-share secondary. The 23 Dec amendment
  `2452192` came after all S, M and R runs on seeds 21-25 and after the referee report on v2.2, but before any L output
  (only the L canary had been started).

Git hashes are not an external timestamp. We planned to deposit the final pre-registration with an external timestamp
service such as OSF before the L arm ran; this was not done [AUTHOR: confirm], so the git history (and Kaggle's run
timestamps) are the only record of order. For the follow-up (Section 6.8) the same applies unless it is deposited
before its LLM arm runs [PENDING: OSF deposit of PREREG_64bg]. The structured 6.4(b) runs (Section 5) were **not**
registered with a written pass rule, so Section 5 labels them [E] and [C].

### 3.7 Compute in two metrics

We report compute for each comparison in both **optimiser units**, which the controls get too, and **LLM inference**,
which the controls do not need. Equal wall-clock gives the no-model arms **more** optimiser compute, because they pay no
generation latency.

**Table 1. Compute per run.** "Programs" means graded children. Token counts are prompt plus completion
(`ledger.tokens` in each `report.json`). "Generation s" is the wall-clock time spent waiting for the model. On Kaggle
the model runs on two T4s with tensor parallelism, so active GPU-seconds are about 2 × generation s.

| comparison | arm | wall-clock | programs | optimiser compute | LLM tokens | generation s (hardware) |
|---|---|---|---|---|---|---|
| 6.60 registered pair (Section 4.5) | Qwen3-14B 4-bit | 2 h | 72 | 72 × 9 cases × 800 steps = 518,400 policy steps | 338,992 | 5,255 (Mac, MLX) |
| | seed-only | 2 h | 152 | 1,094,400 policy steps | 0 | 0 |
| 6.4(b) structured, 14B, seeds 1/2/3 (Section 5.2) | Qwen3-14B 4-bit | 90 min each | 96 / 92 / 108 | equal fitter budget per program | 299,243 / 286,234 / 330,055 | 3,691 / 3,490 / 3,965 (Mac) |
| | random families | 90 min | 260 | 2.4-2.8 × the LLM arm's | 0 | 0 |
| | seed-only, seeds 1/2 | 90 min each | 512 / 508 | 5.3-5.5 × the LLM arm's | 0 | 0 |
| 6.4(b) structured + refinement, 32B, seeds 11/12/13 (Section 5.3) | Qwen3-32B-AWQ, first batch | 90 min each | 64 / 72 / 60; **16 / 15 / 15 refinements** (18 generations for seed 12) | identical per refinement (iteration-budgeted) | 225,665 / 250,748 / 214,902 | 887 / 967 / 934 (2×T4) |
| | Qwen3-32B-AWQ, replicate batch (identical arguments), seeds 11/12/13 | 90 min each | 72 / 72 / 56; **16 / 16 / 14 refinements** | identical per refinement | 248,425 / 254,093 / 205,531 | 899 / 1,032 / 1,010 (2×T4) |
| | random families, seeds 11/12/13 | 90 min each | 136 / 144 / 144; **34 / 36 / 36 refinements** | 2.1-2.6 × the LLM arms' refinements | 0 | 0 |
| 6.4bp, seeds 21-25 (Section 6.4) | S / M / R | 90 min each | 144-152 unit-consuming children per run (S and M 736 in total, R 748) | 360,000 units per graded program; 52.6 M units for the R-s21 run (438 case evaluations × 120,000) | 0 | 0 |
| | L (Qwen3-32B-AWQ), seeds 21/22/23/24/25 | 90 min each (5,545-5,802 s with model start) | 30 / 38 / 34 / 41 / 42 unit-consuming children (185 in total) from 36 / 44 / 40 / 48 / 52 proposals; 9-13 generations | 360,000 units per graded program: 10.8 / 13.7 / 12.2 / 14.8 / 15.1 M units (66.6 M in total) | 126,383 / 158,817 / 143,910 / 166,320 / 183,522 | 1,889 / 2,229 / 2,092 / 1,376 / 1,595 (2×T4) |
| | Mac re-grade of every L child (Section 6.3) | 529-824 s per seed (seeds 21-24; seed 25's time was not logged) | 185 | the same 66.6 M units again | 0 | 0 |
| | strategy pushes (Section 6.6), 13 programs | 5-4,408 s each | 13 | 6,000,000 units each (one program stopped after 42,998) | 0 | 0 |
| record path (Box 1, exploratory) | coding-agent basin hunts | hunt 1: 2.4 h (5 workers); hunt 2: about 3 h, then deepening; pushes: 0.5-1.5 h per level, 1.4 h at n = 9600 [CHECK: totals] | run records: 102 (hunt 1) + 20 (batch 2; 24 launched) + 28 (deepening) | in the run records ≈ 167.5 M + 80 M + 199 M ≈ 447 M units, plus wall-clock-budgeted resolution pushes [CHECK: v2.2 gave ≈ 360 M from earlier tallies] | Claude Code tokens not recorded [CHECK] | — |

## 4. Setting 1: improving a strong local-search heuristic

### 4.1 Why controls first [E]

**6.2, value mode.** A first session (Qwen3-4B, two T4 GPUs, 54 generations, 11.5 GPU-hours) reached 1.56361 from
scratch. The seed-only control alone (8 CPU workers, 200 minutes, 1,672 programs) certified 1.5147583526, and it was flat
after about 20 generations. 95% of its children tied their start exactly, and PUCT expanded the newest generation 98.7%
of the time.

**6.6.** The seed-only control, warm-started from a strong construction, certified 0.4103039113 in seven generations.
That was above the published value at the time [B]. With a model in the loop, the gain would have been credited to the
model.

### 4.2 The 8B pilot on 6.60 [E]

**Setup.** A strong tabu seed reaches 32 at n = 12 from scratch in about 40 s. Qwen3-8B wrote policies for one hour.

**Result.** The model reached 32 at n = 12. The seed-only control reached 33, which equals the record. No child beat
the seed's grade. Only 29% of the model's programs were valid:
- 21 of 48 repeated an earlier program;
- 5 had no program;
- 1 used an engine attribute that does not exist.

### 4.3 A five-arm proposal ablation (Qwen3-8B) [E]

We held the parent (the seed policy) and the prompt context fixed and changed one factor per arm. Valid candidates were
run at n = 12 from scratch for 30 s on fixed seeds, where the seed policy averages 31.5.

**Table 2. Proposal ablation, Qwen3-8B 4-bit, 56 samples.**

| arm | samples | valid | near-duplicates | mean size of valid (seed 31.5) |
|---|---|---|---|---|
| A full rewrite, T = 0.7 | 12 | 58% | 33% | 31.57 |
| B SEARCH/REPLACE edits | 12 | 50% | 42% | 31.5 |
| C temperature 1.0 | 12 | 58% | 25% | 31.79 |
| D thinking on (4,096 tokens) | 8 | 38% | 38% | 31.33 (2 truncated) |
| E minimal prompt, no examples | 12 | 92% | 0% | 23.5 |

- Every near-duplicate was an exact copy of an example program, with one constant nudged.
- Thinking mode cost 140-220 s per answer and added nothing of substance.
- Without examples (arm E), the model stopped copying but wrote much worse code.
- No proposal beat the seed.

[CHECK: an earlier snapshot of about 50 samples differs slightly; use the final summary and release the samples file.]

### 4.4 Qwen3-14B with small-model fixes [E]

A 25-minute pilot with `--small-model` made 16 proposals. 11 were valid (69%), and none of the 13 with code was a
near-duplicate.

One child graded +1.95 above the seed in the run, against the timed benchmark's noise floor of 1.0. **Fresh-seed
regrading removed it**: +0.04 on the official seeds, and +0.03 and +1.04 on two fresh seed sets, a mean of +0.37. The
in-run margin came from cases timed in seconds on a busy machine. We switched to deterministic step budgets before the
registered run.

### 4.5 The registered 14B comparison [P]

**Setup.** Both arms ran for 2 hours, with deterministic 800-step cases (noise floor 1.2), one run per arm. The pass
rule was for an **LLM-credited record**, and all three parts had to hold:
- the LLM arm certifies a set larger than the record;
- no control run reaches that size;
- the winning policy, rerun 10 times for 8 minutes, reaches the record size at least 3 times, against at most 0 for the
  seed.

**LLM arm.** 18 generations and 72 children, of which 27 (37.5%) were valid. Its best grade was +0.05 above the seed
(260.746 against 260.697). No child beat the seed by more than the floor (`results/pair14/L14/report.json`).

**Control.** The seed-only control ran 38 generations and, through promotion, again reached 33 at n = 12.

**The pass rule was not met.** With one run per arm, a record-based rule, and the headroom in Section 4.6, this result
means **the benchmark could not detect a contribution**. It does not show that the model contributes nothing. The
comparison was at equal wall-clock, which gave the control 2.1 × the policy steps (Table 1).

### 4.6 Why the benchmark could not detect a contribution: saturation [E]

Before blaming the model, we asked whether any program can beat the seed on this benchmark. All comparisons below are
paired against the seed on fresh seed sets.

**Table 3. Headroom above the seed policy (deterministic grading, noise floor 1.2).**

| test | result |
|---|---|
| 120 log-normal retunings of the seed's constants plus an 18-point grid (138 programs) | top 5 re-graded on fresh seeds: mean +0.98 (bootstrap 95% CI +0.38 to +1.60), i.e. **0.8 noise floors**; best single program +1.69, **1.4 noise floors** |
| six structurally different methods (steepest tabu, penalty tabu, ruin-and-recreate, multistart, simulated annealing, iterated local search) | none beats the seed (−0.02 to −48) |
| 4 × the step budget | no method's advantage appears only with more search |
| seven hand-written improvement ideas | none beats the seed beyond the noise floor on two seed sets |

On the official seed set, which was also the selection set, the retunings spread up to +4.0. Fresh seeds remove most of
that spread (`research/paper/figures/fig4_headroom_660.png`).

The most any program achieves is about one noise floor. A single grading of nine cases cannot detect a gain that size
reliably. This is a property of the benchmark, not a claim about models on local search in general.

### 4.7 Ideation, implementation, selection [E]

We split the pipeline into three stages and tested each in isolation with the 14B model and the loop's own prompts.

**Table 4. Failure decomposition (Qwen3-14B, 6.60).**

| stage | test | result |
|---|---|---|
| ideation | asked 10 times for 5 concrete ideas, with the loop's context | 0/10 spotted the seed's one real flaw (a rebuild rule that never fires within 800 steps); 2/10 proposed a related destroy-and-repair idea |
| implementation | given the one-line fix as the child's direction, 5 attempts | 5/5 correct, but **all five were discarded by the text near-duplicate filter** (similarity 0.998) before grading |
| selection | a known-better program inserted into the real archive; PUCT simulated over generations | picked first in 20/20 simulated generations |

The decomposition found two defects in our own system:
- dead code in the seed (`STUCK = 800` under 800-step cases);
- a text filter that was right for full rewrites and wrong for one-line edits.

Both were fixed before any further run. The seed now uses `STUCK = 120`, chosen in a paired check of six values. It is
no better on average (−0.20 ± 1.16 over five calibration seed sets). The text filter is now disabled under graded
fitness (Section 3.1).

## 5. Setting 2: structure, then refinement

### 5.1 Design

The model writes only the structure, and a fixed optimiser tunes it (Section 3.2). Because the fitter is identical in
every arm and fits every family from scratch, a grade difference belongs to the family. We then ask whether the
advantage survives when a strong refiner re-optimises every free height.

### 5.2 Before refinement, 14B (three seeds) [E for seed 1, C for seeds 2-3]

**Table 5. Structured mode on 6.4(b), Qwen3-14B 4-bit (Mac), 90 minutes per run, from a 64-knot seed family (grade
1.4992), graded on 3 fixed seeds, noise floor 0.004.** "Beat the seed" means a grade more than 0.004 above the seed
family's. Denominators are all children, with valid children in brackets.

| run | children beating the seed family | share (95% CI) | best family value | hybrid (classical polish of the arm's best, n = 1200), certified |
|---|---|---|---|---|
| LLM seed 1 | 19 / 96 (75 valid) | 19.8% (12.4-29.2%) | 1.481875 | **1.4579982523** |
| LLM seed 2 | 9 / 92 (59 valid) | 9.8% (4.6-17.8%) | 1.479373 | **1.4569358258** |
| LLM seed 3 | 17 / 108 (72 valid) | 15.7% (9.4-24.0%) | 1.482536 | **1.4576436844** |
| random families (no LLM), one run | 0 / 260 (260 valid) | 0% (0-1.4%) | 1.4957 | not run |
| seed-only, seeds 1-2 (structural: grade = seed's) | 0 / 1,020 (0 / 1,280 with seed 3) | — | 1.495733 | **seed-only hybrid**: 1.460327 (float), both seeds |
| classical optimiser from scratch (n = 800) | — | — | — | 1.459868 (float) |

**Run level (the unit of replication).** 3/3 LLM runs against 0/1 random-family run had any seed-beating child
(one-sided Fisher p = 0.25). Seed-only runs cannot produce a seed-beating child by construction, so they are not
counted.

**Child level (descriptive).** For LLM seeds 1+2 pooled, 28/188 against 0/260 random gives p = 7.9 × 10⁻¹². The
seed-beating children come from 4 of 4 (seed 1) and 3 of 8 (seed 2) first-generation lineages.

**Effect size on all children.** Mean grade change over the parent among valid children:
- LLM: −0.0446 (95% CI −0.0659 to −0.0270);
- random: −0.0856 (−0.1056 to −0.0665);
- difference: +0.013 to +0.068.

Random families beat their own parent more often (21% against 14%), but only from weak random parents. None reaches the
seed's grade (`research/paper/figures/stats.json`, commit 78b0171).

**Hybrids.** A fixed classical polish (`lbfgs_6_4.py`, identical settings and seed) was applied to each arm's best.
- From the LLM structures it ends 0.0023-0.0034 below the **seed-only** hybrid and 0.0019-0.0029 below the scratch
  result.
- No random-family hybrid was run, so the hybrids compare the LLM's structure with the seed's, not with random
  structure.
- One polish seed was run per construction.

[PENDING (optional): random-family hybrid, and the polish spread over several optimiser seeds per arm.]

### 5.3 Before refinement, 32B with in-loop refinement [E]

**Setup.** Kaggle run `struct-6.4bs-next-qwen3-32b-awq-20261220-134339`:
- Qwen3-32B-AWQ on 2×T4, 4.7 h for three seeds; seeds 11-13, 90 minutes each;
- `--seed-program problem:rich_ideas`, `--refine-k 1` (Section 3.2), graded fitness, PUCT, `--driver graph`.

**Replicate batch.** A second Kaggle run, `struct-6.4bs-next-qwen3-32b-awq-20261222-073125`
(`results/push64b-32b-rerun/`), used identical arguments (seeds 11-13, 90 minutes each, same flags, `status.json`). It
started on 22 Dec at 13:19 IST, two minutes before the v2.1 draft containing Section 5.4's decision rule was committed
(13:21 IST), and finished at 18:02 IST. Its results were therefore available before v2.2 (22:03 IST), but v2.2 did not
report them. v2.3 reports them in full and applies the same rule to them. Equal seed numbers did not reproduce the
runs: the batches differ from the first generation on (seed 11's first refined value is 1.4579912 in batch 1 and
1.4772647 in the replicate), so we treat them as two replicates of one protocol.

The control is `--family-control random` on the Mac, seeds 11, 12 and 13, with the same seed program, refinement,
grading and 90 minutes, using `--driver plain` (`results/push64b-32b/control/`). Seeds 12 and 13 were run after
Section 5.4's decision rule was written. Both LLM batches are compared with these same three control runs. The prompt
notes in `rich_ideas` are distilled from earlier LLM runs (the 14B runs), and no control receives equivalent
information, so this is **not an independent replication** of Section 5.2. There is no mutation control (Section 3.5).

**Table 6. Family quality before refinement (32B).** All columns use the same inclusion set in every arm: the
children the proposer produced, excluding the two island seeds, the refined ("promoted") copies, and the controls' one
island-migrant copy per run. "Median family grade" is the median family grade over those children with a finite
grade, recomputed from each run's `state.json`. The last column gives, for reference, the median when the refined
copies' values are included instead (the inclusion set v2.2 used for the LLM rows only; its control medians came from
a different set and are replaced).

| arm | generations / refinements | families beating the seed by > 0.004 (all children / valid) | median family grade (children only) | best family gain over seed | median incl. refined copies |
|---|---|---|---|---|---|
| Qwen3-32B, batch 1, seed 11 | 16 / 16 | 18 / 64 (18 / 36 valid) | 1.4955 | +0.0128 | 1.4919 |
| Qwen3-32B, batch 1, seed 12 | 18 / 15 | 19 / 72 (19 / 42 valid) | 1.4963 | +0.0174 | 1.4935 |
| Qwen3-32B, batch 1, seed 13 | 15 / 15 | 1 / 60 (1 / 42 valid) | 1.5533 | +0.0149 | 1.5294 |
| Qwen3-32B, replicate, seed 11 | 18 / 16 | 13 / 72 (13 / 29 valid) | 1.5136 | +0.0101 | 1.4935 |
| Qwen3-32B, replicate, seed 12 | 18 / 16 | 1 / 72 (1 / 35 valid) | 1.5406 | +0.0071 | 1.5057 |
| Qwen3-32B, replicate, seed 13 | 14 / 14 | 4 / 56 (4 / 42 valid) | 1.5046 | +0.0108 | 1.5005 |
| random families, seed 11 | 34 / 34 | 0 / 136 (136 valid) | 1.5600 | −0.0255 | 1.5530 |
| random families, seed 12 | 36 / 36 | 0 / 144 (144 valid) | 1.5661 | −0.0280 | 1.5540 |
| random families, seed 13 | 36 / 36 | 0 / 144 (144 valid) | 1.5718 | −0.0193 | 1.5669 |

**Replication.** Batch-1 seeds 11 and 12 and replicate seed 11 show the 14B effect again. Batch-1 seed 13 (1 child),
replicate seed 12 (1 child) and replicate seed 13 (4 children) are weak. The LLM's median family is better than every
control's median in all six runs on either inclusion set.

**Run level [E].** Across both model sizes, 9 of 9 LLM runs produced a seed-beating family, against 0 of 4 random-family
runs (one-sided Fisher p = 0.0014). This pools two protocols (14B without refinement or notes, and 32B with both). If
the two runs with a single seed-beating child are counted as failures, the count is 7/9 against 0/4 (p = 0.021). Within
the 32B protocol alone, 6/6 (or 4/6) against 0/3 (p = 0.012, or 0.12).

**Child level (descriptive).** 32B pooled: 56/396 against 0/424 (batch 1: 38/196; replicate: 18/200).

### 5.4 After refinement [E; the decision rule was written before control seeds 12-13 ran and before any replicate result]

**Table 7a. Best value after in-loop refinement, matched by number of refinements.** Each entry is control best after
k refinements minus LLM best (positive means the LLM is ahead). k is the LLM run's refinement count. Source:
`history[].refined` in `results/push64b-32b/{s11,s12,s13,control/s11,control/s12,control/s13}/report.json` and
`results/push64b-32b-rerun/{s11,s12,s13}/report.json`. All bests are exact certificates (the `certified.exact`
rational of each report, rounded up).

| LLM run (k, best at n = 1200) | control 11 | control 12 | control 13 | P(LLM refinement < control refinement), per control |
|---|---|---|---|---|
| batch 1, seed 11 (16, 1.4544814498) | +3.7 × 10⁻⁴ | +7.1 × 10⁻³ | +3.7 × 10⁻³ | 0.84 / 0.92 / 0.87 |
| batch 1, seed 12 (15, 1.4548339595) | +2.4 × 10⁻³ | +6.7 × 10⁻³ | +3.4 × 10⁻³ | 0.74 / 0.86 / 0.79 |
| batch 1, seed 13 (15, 1.4547688294) | +2.5 × 10⁻³ | +6.8 × 10⁻³ | +3.4 × 10⁻³ | 0.59 / 0.71 / 0.76 |
| replicate, seed 11 (16, 1.4527348787) | +2.1 × 10⁻³ | +8.8 × 10⁻³ | +5.5 × 10⁻³ | 0.74 / 0.86 / 0.80 |
| replicate, seed 12 (16, 1.4571779808) | **−2.3 × 10⁻³** | +4.4 × 10⁻³ | +1.0 × 10⁻³ | 0.37 / 0.47 / 0.54 |
| replicate, seed 13 (14, 1.4558207272) | +1.4 × 10⁻³ | +5.7 × 10⁻³ | +2.4 × 10⁻³ | 0.67 / 0.84 / 0.76 |

**Table 7b. Final values.** Every value is an exact certificate, rounded up: in-loop bests from each report's
`certified.exact` (and re-certified from `best.json`), pushed values by `certify(heights, "b")` in
`medha/discovery/problems/signed_autocorrelation.py` on 23 Dec 2026 (the batch-1 LLM and control values agree with the
verify_6_4.py certificates of 22 Dec). Pushes use `lbfgs_6_4.py --mult 2 --cycles 1000 --bmin 300` (about 36-37
minutes on the Mac), identical for every run. Files: `data/constructions/6.4b_medha_llm32b_s{11,12,13}_n2400.json`
(batch 1), `results/push64b-32b-rerun/s{11,12,13}_n2400.json` (replicate), `results/push64b-32b/control/s{11,12,13}_n2400.json`
(controls).

| run | refinements | in-loop best (n = 1200) | pushed to n = 2400 |
|---|---|---|---|
| Qwen3-32B, batch 1, seed 11 | 16 | 1.4544814498 | 1.4539483452 |
| Qwen3-32B, batch 1, seed 12 | 15 | 1.4548339595 | 1.4543688295 |
| Qwen3-32B, batch 1, seed 13 | 15 | 1.4547688294 | 1.4542614559 |
| Qwen3-32B, replicate, seed 11 | 16 | 1.4527348787 | **1.4522975361** |
| Qwen3-32B, replicate, seed 12 | 16 | 1.4571779808 | 1.4566531078 |
| Qwen3-32B, replicate, seed 13 | 14 | 1.4558207272 | 1.4553296014 |
| random families, seed 11 | 34 | 1.4548561150 | 1.4544561086 |
| random families, seed 12 | 36 | 1.4572805499 | 1.4568420865 |
| random families, seed 13 | 36 | 1.4552690169 | 1.4548787388 |

**Table 7c. The replicate batch under all three readings** (control minus LLM; positive means the LLM is ahead).

| replicate run | (i) equal refinements: c11 / c12 / c13 | (ii) equal wall-clock: c11 / c12 / c13 | (iii) after the n = 2400 push: c11 / c12 / c13 |
|---|---|---|---|
| seed 11 | +2.1 × 10⁻³ / +8.8 × 10⁻³ / +5.5 × 10⁻³ | +2.1 × 10⁻³ / +4.5 × 10⁻³ / +2.5 × 10⁻³ | +2.2 × 10⁻³ / +4.5 × 10⁻³ / +2.6 × 10⁻³ |
| seed 12 | −2.3 × 10⁻³ / +4.4 × 10⁻³ / +1.0 × 10⁻³ | −2.3 × 10⁻³ / +1.0 × 10⁻⁴ / −1.9 × 10⁻³ | −2.2 × 10⁻³ / +1.9 × 10⁻⁴ / −1.8 × 10⁻³ |
| seed 13 | +1.4 × 10⁻³ / +5.7 × 10⁻³ / +2.4 × 10⁻³ | −9.7 × 10⁻⁴ / +1.5 × 10⁻³ / −5.5 × 10⁻⁴ | −8.7 × 10⁻⁴ / +1.5 × 10⁻³ / −4.5 × 10⁻⁴ |
| LLM ahead | **8 of 9** | **5 of 9** | **5 of 9** |

**The decision rule.** It was written in v2.1 of this draft (commit `2651cca`, 22 Dec 13:21 IST), before control seeds
12 and 13 ran and before any replicate result existed. It said: report the control-minus-LLM margin for each of the
3 × 3 seed pairs under (i) equal refinements, (ii) equal wall-clock and (iii) the n = 2400 pushed values. If the LLM is
ahead in at least 7 of 9 pairs under both (i) and (iii), state that the structural advantage survives refinement at
matched compute.

**Results, batch 1.**
- **(i) Equal refinements (primary, matched optimiser compute):** the LLM is ahead in 9 of 9 pairs, with margins from
  3.7 × 10⁻⁴ to 7.1 × 10⁻³.
- **(ii) Equal wall-clock (secondary):** the controls had 34-36 refinements against the LLM's 15-16. The LLM is still
  ahead in 9 of 9 pairs, with margins from 2.2 × 10⁻⁵ to 2.8 × 10⁻³.
- **(iii) After the same n = 2400 push:** the LLM is ahead in 9 of 9 pairs, with margins from 8.7 × 10⁻⁵ to 2.9 × 10⁻³.
- Batch 1 meets the rule.

**Results, replicate batch (Table 7c).**
- **(i) Equal refinements:** the LLM is ahead in 8 of 9 pairs (margins +1.0 × 10⁻³ to +8.8 × 10⁻³). Replicate seed 12
  is behind control 11 by 2.3 × 10⁻³.
- **(ii) Equal wall-clock:** the LLM is ahead in 5 of 9 pairs (the controls had 34-36 refinements against 14-16).
- **(iii) After the same n = 2400 push:** the LLM is ahead in 5 of 9 pairs.
- **The replicate fails the rule**, on (iii) and also on (ii). Under the rule as written we may not state, for this
  batch, that the structural advantage survives refinement at matched compute.

**Both batches together (6 LLM runs against 3 control runs, 18 pairs).** (i) 17 of 18; (ii) 14 of 18; (iii) 14 of 18.
The rule was written for one batch of 9 pairs, and we do not re-define it for 18 pairs after seeing the replicate. Our
reading: **at matched refinements the advantage is consistent (17 of 18), but at equal wall-clock and after a common
push it is not reliable (14 of 18 each, with one replicate run behind two of the three controls on both).** The
replicate's seeds 12 and 13 end behind the best controls; its seed 11 is the best value of all nine runs.

**Per-refinement distribution (descriptive).**
- Medians: LLM batch 1 1.45761, 1.45855 and 1.46497 per run; replicate 1.45904, 1.47177 and 1.46149; controls 1.46344,
  1.47001 and 1.47369.
- The probability that an LLM refinement beats a control refinement is 0.59-0.92 over the nine batch-1 run pairs and
  0.37-0.86 over the nine replicate pairs; pooled 0.79 (batch 1), 0.67 (replicate) and 0.73 (both). Replicate seed 12
  is below 0.5 against two controls. Pooling ignores clustering within runs.
- Refinements below 1.458: LLM 20/46 (batch 1) and 9/46 (replicate), controls 9/106.
- Below 1.455, the tail that sets reported values: LLM 5/46 (batch 1) and 1/46 (replicate), controls 1/106. For both
  batches pooled, 6/92 against 1/106 (one-sided Fisher p = 0.040, descriptive; batch 1 alone gave p = 0.010).

**How to read these counts.** The pairs come from LLM runs and control runs, so they are not independent replications.
In batch 1 every LLM run beat every control run on (i), (ii) and (iii); for 3 against 3 runs the exact one-sided
permutation p-value of that complete separation is 1/20 = 0.05, the smallest this design can produce. **That statement
does not survive the replicate.** With 6 LLM runs against 3 control runs, readings (ii) and (iii) each rank one value
per run, and 14 of 18 pairs in the LLM's favour has an exact one-sided permutation p-value of 11/84 = 0.13. Reading (i)
compares each LLM run with the controls truncated at that run's own k, so it is not a single ranking and we give no
permutation p-value for it. All of this treats the runs of an arm as exchangeable; the LLM runs share a prompt that
carries notes from earlier LLM runs.

**Between-run variance is large.** Under the identical protocol, the six LLM runs' in-loop bests span 1.4527-1.4572
(4.4 × 10⁻³), wider than the spread of the three controls (1.4549-1.4573) and larger than most matched margins.
Replicate seed 11 pushed to n = 2400 certifies **1.4522975361**, the best value any open-LLM run in this study reached.
That is 2.5 × 10⁻⁶ below the Arena paper's displayed 1.4523 [8], a gap within that value's display rounding, so we do
not claim it beats that entry. It is far from a record: the live leaderboard (1.44881) and our own classical path
(Box 1, 1.4481827503) are 3.5 × 10⁻³ and 4.1 × 10⁻³ lower. One good run out of six is what large between-run variance
looks like; it is not evidence for the arm.

**What v2.1 said, and why it changed.** With control seed 11 alone, the equal-wall-clock reading looked like a tie
(1.4548561 against 1.45448-1.45483). Control seed 11's best came from one draw, its 16th refinement. Seeds 12 and 13
ended at 1.4572805 and 1.4552690. v2.2 concluded from this that the apparent tie was a single draw and that the LLM
leads on all three readings. With the replicate batch, the equal-wall-clock and pushed readings are close again: v2.1's
caution about those readings was closer to right than v2.2's conclusion.

**Caveats that remain.**
- **Not an independent replication of Section 5.2.** The LLM's `rich_ideas` prompt notes are distilled from earlier LLM
  runs (the 14B runs of Section 5.2), and no control receives equivalent information.
- **Different driver and machine.** LLM: `--driver graph` on Kaggle; controls: `--driver plain` on the Mac. Per
  refinement, optimiser compute is identical.
- **No mutation control** in this setting.
- **One problem, one model family, 3 control runs.** The six LLM runs are two batches of one protocol; the three
  control runs are shared by both batches, so a lucky or unlucky control affects all 18 pairs.
- The refinement compresses the advantage. The best-family gain over the seed before refinement is about 0.007-0.017,
  while the matched margins after it are −2.3 × 10⁻³ to 8.8 × 10⁻³ and the pushed margins −2.2 × 10⁻³ to 4.5 × 10⁻³.

[PENDING: per-refinement matched curves figure.]

**Why random structures reach nearby basins.** Each converged construction is a local optimum: about 48% of the lags t
lie within 10⁻⁵ of max f∗f. The 48-block coarse profiles of the batch-1 32B constructions, the 14B hybrids and the
scratch result have pairwise correlations from about 0.3 to 0.96. Yet all reach 1.4545-1.458 at n = 1200. There are
many basins of about the same depth. (The replicate constructions were not included in this profile comparison;
replicate seed 11 reached a deeper basin, 1.4527 at n = 1200.)

**A second problem (exploratory, partial).** On Korenblum's constant (68a, upper bound) we ran one seed each, 90 minutes.
- A 14B sketch-and-fit run's best family reached 0.678324, against 0.679236 for a random-family control.
- Its classical hybrid certifies κ < 0.6778996618.
- That is 1.7 × 10⁻⁷ above our classical best (0.6778994879), which comes from a 10-fold polynomial family.
- No random-family hybrid was run.

[PENDING (optional): C2 on 6.5 structured mode or 6.2s/6.3s with a random-family control.]

## 6. Setting 3: search strategy (6.4bp)

### 6.1 Design and calibration

**Cases** (`data/benchmarks/6.4bp_cases.json`, made by `scripts/eval/make_cases_64bp.py`) are converged local optima of
R_b at n = 600, all of different shapes (48-block profile correlation 0.02-0.47).
- Graded: hyb14b_s1 (1.4581320), llm32b_s12 (1.4554198), ctrl_s11 (1.4552197).
- Held out, never shown to a run: scratch800 (1.4630365), llm32b_s11 (1.4548070).
- Each case gets 120,000 units, with fixed case seeds 6400-6402.

**Grade** = minus the mean final R_b over the three graded cases.

**The seed strategy** is the incumbent kick-and-repolish of `lbfgs_6_4.py`. It adds a Gaussian kick of 1% of the RMS
height, re-polishes from sharpness CBETA = 3,000 over 9 stages of 400 iterations, and keeps only improvements. On the
frozen cases its grade is −1.4562390, with per-case gains of 3.6 × 10⁻⁵, 6.1 × 10⁻⁶ and 1.2 × 10⁻⁵
(`results/search64bp/S-s21/state.json`).

**Noise floor: a disclosed defect, then checked.** The pre-registered floor, 2 × 10⁻⁶, is 5 × an sd of 4.3 × 10⁻⁷. That
sd was measured in calibration on an **earlier case set**: the calibration seed grade is −1.4588470 at 150,000 units,
while the frozen cases' mean start is 1.4562572. Before any L run, it was re-measured on the frozen graded cases: seed
grade −1.4562394, sd 3.82 × 10⁻⁷ over seed bases 6400, 7400 and 8400 (`results/reviewfix/noise_frozen.out`). 5 × sd =
1.9 × 10⁻⁶, so the registered floor of 2 × 10⁻⁶ stands (amendment, commit `3b0de43`).

**Calibration probes and headroom.** Two calibration probes were written by the coding agent; neither takes part in any
arm.
- Naive interval hopping never had a kick accepted.
- Restarts from random 64-knot profiles gained only on the weak scratch800 optimum, which is why that case is held out.

A better basin at n = 600 is known (the held-out 1.4548070), so there is headroom.

### 6.2 Pre-registered questions and rules [P]

From `research/PREREG_64bp.md` (written 21 Dec 2026 before any LLM run of 6.4bp; commits in Section 3.6):

**H1 (credit).** Under a fixed, deterministic compute budget, do strategies evolved by an open LLM escape converged
optima better than (a) the seed strategy (S), (b) the seed with perturbed constants (M), and (c) random strategies (R)?
- **Primary metric:** the best grade within the number of programs the L run of the same seed graded in its 90 minutes.
  Equal programs means equal optimiser compute.
- **Pass (amended 22 Dec, before any L run but after the S/M/R seed-21 runs and the R-derived basin hunts, commit
  `f62343e`; Section 3.6):** L's best grade beats each of S, M and R by more than 2 × 10⁻⁶ in **at least 4 of 5** seed
  pairs (seeds 21-25). The original rule, all 3 of seeds 21-23, is also reported. "Matched program count" K counts
  the children that consumed optimiser units (amendment of 23 Dec, below).
- **Secondary, pre-declared in the same amendment: escape share.** A program *escapes* if, on at least one graded case,
  its final R_b is more than τ = 10⁻⁴ below that case's converged start. The seed's in-basin gain is at most about
  4 × 10⁻⁵ per case, so τ marks leaving the basin, not polishing within it. Compare L with M and with R at the matched
  program count. As amended on 23 Dec (below), the test is **run-level**: a one-sided sign test over the 5 seeds of
  "L's escape share is higher than R's", α = 0.05, as ONE pre-specified comparison (corrected the same day, see below);
  L vs M is reported, not tested, because M escapes in 1 of 736 children.
  The per-seed one-sided Fisher exact tests, the pooled one-sided Cochran-Mantel-Haenszel test, the Wilson 95%
  intervals and the Mantel-Haenszel odds ratio are reported as **descriptive**, because children within a run share
  lineages (`scripts/eval/analyze_64bp.py`). S is reported but not tested.
- **Amendment of 23 Dec 2026 (commit `2452192`; after an independent review of v2.2, after all S/M/R runs, before any
  L output; only the L canary had been started).** It changes no primary rule. It:
  - **fixes a counting bug.** `analyze_64bp.py` counted each run's island "migrant" (a zero-cost copy of an island's
    best program, eval_seconds 0) as a child. Migrants, and children rejected before grading (no graded case, 0 units),
    are now excluded, so K counts unit-consuming children and equal K means equal optimiser compute. Corrected control
    escapes: S 0/736, M 1/736, R 55/748 (Table 9);
  - **adds a Mac re-grade.** Grading is deterministic in units, but a Kaggle case can hit the wall-clock cap where the
    Mac's does not (Section 9). Every L program is re-graded on the Mac with the same code, cases and seeds. If any L
    child has a time-capped case on Kaggle, the Mac grades replace the Kaggle grades for all L programs in H1 and the
    secondary; both are reported either way;
  - **adds a fresh-seed re-grade (robustness, secondary).** Each arm's best program per seed is re-graded on three
    strategy-RNG seed bases fixed in the amendment and not used before (9400, 10400, 11400). We report whether L's
    fresh-seed grade is still below all three controls' fresh-seed grades in at least 4 of 5 seeds. This guards
    against selecting a program on its fixed case seeds. H1 as registered stays the primary;
  - **makes the escape-share secondary run-level** (the sign test above), with Fisher and CMH descriptive.
- **Amendment after the L canary (23 Dec, commit `dd51f54`, before the main L runs).** The canary (2 generations, 4
  children) is a technical check, and all of it is recorded (results/search64bp/L-canary): all 4 children parsed and ran,
  grades 1.4562372-1.4562572 against the seed's 1.4562390, no escape. On Kaggle, though, 7 of 12 child cases hit the
  108 s cap and were graded on 82-89% of their units (the seed's cases took 91-101 s there against about 25-36 s on the
  Mac). Since no S/M/R case hit the cap and a strategy cannot read the clock, the cap was raised to 432 s usable per
  case for every arm; no control result changes. The Mac re-grade stays.
- **Other secondaries:** the share of children beating their parent; the same at equal wall-clock; the time-capped
  shares.
- **Transfer:** each arm's best strategy on the two held-out cases. L "transfers" only if it also beats S, M and R there
  in at least 4 of 5 seeds.

**H2 (record).** Each arm's best strategy per seed is pushed from the n = 2400 base `6.4b_medha_llm32b_s11_n2400.json`
(1.4539483452) for 12,000,000 units and certified.
- **Pass:** any certified value below 1.44881, clearing it by more than its display rounding (5 × 10⁻⁶).
- The threshold was amended twice on 21 Dec, before any L run (Section 2.3).
- A record found by a no-model arm is reported as such, with no credit to the model.
- **Two deviations, disclosed.** (1) The registration's text says 12,000,000 units, but the push script committed with
  it (`scripts/eval/push_strategy_64bp.py`, commit `1cf06a1`) has 6,000,000 as its default and in its documented
  commands, and the pushes ran at 6,000,000 units. The registration is internally inconsistent; we report the 6,000,000
  runs and did not re-run at 12,000,000 [AUTHOR: decide whether to re-run at 12,000,000]. (2) The pushes were run for
  seeds 21-23 only (each arm's best program within that seed's matched K), plus the seed strategy; seeds 24 and 25
  were not pushed [PENDING (optional): pushes for seeds 24-25].

**Arms.**
- L: Kaggle 2×T4, Qwen3-32B-AWQ (vLLM), `--small-model --proposal-quality --max-tokens 2000`, default
  `--driver graph`.
- S, M and R: the Mac, `--driver plain --workers 2`.
- All arms: `--fitness graded --selection puct --islands 2 --children 2 --budget-s 120 --minutes 90`.

**Power and interpretation.**
- Suppose L and R were exchangeable on the best-of-run metric, so that each seed is a coin flip between them.
  - Then "at least 4 of 5" passes with probability 6/32 ≈ 0.19 even with no effect.
  - The original 3-of-3 rule passes with probability 1/8.
- So **a primary pass is modest evidence, and a fail is inconclusive**. A false-pass probability near 0.19 under no
  effect is a limitation of the registered primary rule, not only of its power, and we report it as such (Section 9).
- **Correction to the run-level secondary (23 Dec, before any L output).** As first amended, the sign test was
  Holm-corrected over two comparisons. Over 5 seeds the smallest one-sided p is 1/32 ≈ 0.031, above Holm's first
  threshold 0.025, so it could never reject; this was found while revising v2.3. The correction (research/PREREG_64bp.md,
  dated, before any L output) keeps one pre-specified comparison, L vs R, at α = 0.05: it passes only if L's escape
  share is higher than R's in all 5 seeds (p = 1/32). L vs M is reported, not tested.
- R's best-of-run bar is high on some seeds. On seed 21 its best gain is 665 noise floors and came from one draw
  (Section 6.4).

### 6.3 Result of H1 and the secondaries [P]

Sources: `results/search64bp/analysis_mac.txt` (primary) and `analysis_kaggle.txt`, written by
`scripts/eval/analyze_64bp.py --l-root results/search64bp/L-mac` and `--l-root results/search64bp/L-kaggle` (both
regenerated for this draft and identical to the committed files, commit `66968a6`); `results/search64bp/L-mac.log`;
`results/search64bp/fresh_s21-23_mac.log` and `fresh_s24-25.log`.

**Which grades are primary.** One L child in seed 24 had a time-capped case on Kaggle (cap 432 s). By the 23 Dec
amendment, the Mac grades therefore replace the Kaggle grades for all L programs in H1 and the secondary. No L child
was time-capped on the Mac, and no S, M or R case was capped anywhere. We report both; the verdicts are the same.

**Table 8. H1 at matched programs (Mac grades primary).** K is L's number of unit-consuming children for that seed;
S, M and R are truncated at their first K unit-consuming children. Grades are mean final R_b over the three graded
cases (lower is better; the seed's is 1.4562390). "Margin" is L's best minus the best of S, M and R (negative means L is
ahead). Escapes are out of K.

| seed | K | L best (Mac) | L best (Kaggle) | S best | M best | R best | margin | H1 (> 2 × 10⁻⁶) | escapes L / R / M (Mac) |
|---|---|---|---|---|---|---|---|---|---|
| 21 | 30 | 1.4558388 | 1.4558399 | 1.4562390 | 1.4562288 | **1.4549094** | +9.3 × 10⁻⁴ | fail | 11 / 3 / 0 |
| 22 | 38 | 1.4556473 | 1.4556469 | 1.4562390 | 1.4562156 | **1.4555981** | +4.9 × 10⁻⁵ | fail | 6 / 4 / 0 |
| 23 | 34 | 1.4559493 | 1.4555908 | 1.4562390 | 1.4562350 | **1.4552434** | +7.1 × 10⁻⁴ | fail | 8 / 1 / 0 |
| 24 | 41 | **1.4559945** | 1.4558645 | 1.4562390 | 1.4562346 | 1.4562118 | −2.2 × 10⁻⁴ | **pass** | 2 / 1 / 0 |
| 25 | 42 | 1.4560621 | 1.4559682 | 1.4562390 | 1.4562057 | **1.4555986** | +4.6 × 10⁻⁴ | fail | 4 / 7 / 0 |
| all | 185 | | | | | | | **1 of 5** | 31 / 16 / 0 |

**H1: FAIL.** L's best grade beats all three controls by more than the floor in 1 of 5 seeds (seed 24, where R's best
within K is weak); at least 4 were needed. The original rule (all of seeds 21-23) gives 0 of 3. On Kaggle grades the
count is also 1 of 5 (seed 24). L's best beats S and M in all 5 seeds (M by 1.4 × 10⁻⁴ to 5.7 × 10⁻⁴); it loses to
R in the other four seeds by 4.9 × 10⁻⁵ to 9.3 × 10⁻⁴. Under the power statement of Section 6.2, a fail of a best-of-run
rule on five seeds is inconclusive on its own; the secondaries and the pushes below are consistent with it.

**Pre-specified secondary (escape share, L vs R, run-level sign test, 5 of 5 needed): FAIL.** L's escape share is
higher than R's in 4 of 5 seeds (one-sided sign test p = 0.188; not in seed 25: 4/42 against 7/42). Kaggle grades give
the same 4 of 5.

**Descriptive statistics** (children within a run share lineages, so none of these is a test):
- Pooled escape shares at matched K: L 31/185 = 16.8% (Wilson 95% interval 12.1-22.8%), R 16/185 = 8.6% (5.4-13.6%),
  M 0/185 (0-2.0%), S 0/185. Per seed, L's share is 36.7%, 15.8%, 23.5%, 4.9% and 9.5%; R's is 10.0%, 10.5%, 2.9%, 2.4%
  and 16.7%.
- L vs R: pooled one-sided Cochran-Mantel-Haenszel p = 0.009, Mantel-Haenszel odds ratio 2.13 (Kaggle grades: p = 0.018,
  odds ratio 1.95). Per-seed one-sided Fisher p = 0.015, 0.37, 0.014, 0.50 and 0.90.
- L vs M: L's share is higher in 5 of 5 seeds (sign test p = 0.031); pooled CMH p = 2.0 × 10⁻⁹. As first amended on
  23 Dec this was one of two Holm-corrected tests; the same-day correction (before any L output) made L vs R the only
  pre-specified test, so **L vs M is reported, not tested**, and its p = 0.031 carries no confirmatory weight.

**What the two readings mean together.** The model's strategies leave converged optima more often than random
strategies from the grammar, but the basins they reach are shallower: R's best program is deeper in 4 of 5 seeds. The
escape threshold τ = 10⁻⁴ counts leaving a basin; it does not reward depth. On peak value, which is what H1 and the
record push measure, the model did not beat random draws from the grammar.

**Other registered secondaries.**
- **Equal wall-clock** (S, M and R over their full 90-minute runs, Table 9): L's best is worse than R's in 5 of 5
  seeds (by 7.3 × 10⁻⁵ to 1.2 × 10⁻³).
- **Share of children beating their parent by more than the floor** [E: computed for this draft from each run's
  `state.json`, first K children, parent's grade on the same machine]: L 33/185 (17.8%), R 35/185 (18.9%), M 25/185
  (13.5%).
- **Time-capped shares:** L on Kaggle 1 of 185 children (seed 24); L on the Mac 0 of 185; S, M and R 0.
- **Validity:** 185 of L's 220 proposals (84%; 81-86% per seed) were graded. The rest were refused before grading
  (variables computed but never used, blocks over 90 lines, syntax errors, one use of `eval`, one answer without
  `strategy()`; `report.json` `ledger.failures`).
- **Transfer to the held-out cases** was not run [PENDING (optional)]. With H1 failed, L cannot be credited whatever
  transfer shows.

**A measurement finding: the same program grades differently on two CPUs.** Grading is deterministic in units, and on
one machine a program re-grades bit for bit (Box 1's replay; and the two fresh-seed runs on the Mac, one reading the
Kaggle states and one the Mac states, give identical fresh grades for every program to the printed seven digits).
Across machines it does not. Over the children with no capped case, the largest |Kaggle − Mac| grade difference per
seed is 1.55 × 10⁻⁴, 7.3 × 10⁻⁵, 3.58 × 10⁻⁴, 1.30 × 10⁻⁴ and 9.4 × 10⁻⁵ (`L-mac.log`; seed 25's line was reconstructed
from its state file after the original log line was lost), up to about 180 noise floors. Seed 23's best grade moves by
3.6 × 10⁻⁴ (1.4555908 on Kaggle, 1.4559493 on the Mac), and escape counts change (seed 25: 1/42 on Kaggle, 4/42 on the
Mac; seed 22: 7/38 and 6/38). Our explanation, not separately tested: last-bit floating-point differences between the
two CPUs' numerical libraries change an accept/reject or line-search decision, and basin hopping amplifies one such
decision into a different trajectory (`scripts/eval/regrade_64bp.py`, docstring). No verdict changes here, but the
noise floor of 2 × 10⁻⁶ was measured on one machine and does not bound cross-machine differences. **Protocol lesson:**
a units budget equalises compute, not results; grade every arm on one machine (Section 7, item 13). The 23 Dec
amendment did this for L, and every comparison above is between Mac grades.

**Fresh-seed robustness (registered secondary): does not hold.** Each arm's best program within K, re-graded on three
fresh strategy-RNG seed bases (9400, 10400, 11400; mean of the three):

| seed | S fresh | M fresh | R best → fresh | L best → fresh | L below S, M and R on fresh seeds |
|---|---|---|---|---|---|
| 21 | 1.4562388 | 1.4562287 | 1.4549094 → 1.4547168 | 1.4558388 → 1.4558445 | no |
| 22 | 1.4562388 | 1.4562206 | 1.4555981 → **1.4559045** | 1.4556473 → 1.4556473 | yes |
| 23 | 1.4562388 | 1.4562343 | 1.4552434 → 1.4550129 | 1.4559493 → 1.4558421 | no |
| 24 | 1.4562388 | 1.4562345 | 1.4562118 → 1.4562012 | 1.4559945 → 1.4560112 | yes |
| 25 | 1.4562388 | 1.4562070 | 1.4555986 → 1.4555960 | 1.4560621 → 1.4559772 | no |

L is below all three controls on fresh seeds in 2 of 5 seeds (22 and 24); the registered check needs 4. One control
"win" did not survive: R's seed-22 best, 1.4555981 on the case seeds, averages 1.4559045 on fresh seeds, and on one
base (10400) it makes no gain at all (1.4562572, the converged starts). That is selection on noise within a run. L's
best programs moved by at most 1.1 × 10⁻⁴ (its seed-22 program never calls its RNG, so its fresh grade is identical by
construction). R's bests on seeds 21, 23 and 25 held or improved on fresh seeds, so R's peak advantage on those seeds
is not a fixed-seed artefact.

### 6.4 The no-model arms, seeds 21-25 [P arms as registered; the reading is E]

**Table 9. 6.4bp no-model arms, seeds 21-25** (Mac, 90 minutes per run, 144-152 unit-consuming children per run, no
case time-capped). "Best" is the best grade over the run, as mean final R_b over the three graded cases. "Escape" is
the pre-declared escape share (Section 6.2), with Wilson 95% intervals. Children are counted as amended on 23 Dec: the
zero-cost island migrant copy is excluded (v2.2 counted it, which gave one extra child per run and one extra M and five
extra R escapes). Source: each run's `state.json`, via `scripts/eval/analyze_64bp.py` (commit `2452192`).

| seed | S best | S escape | M best | M escape | R best | R escape (95% CI) |
|---|---|---|---|---|---|---|
| 21 | 1.4562390 | 0 / 144 | 1.4561896 | 1 / 144 | **1.4549094** | 12 / 144 = 8.3% (4.8-14.0%) |
| 22 | 1.4562390 | 0 / 148 | 1.4562156 | 0 / 148 | 1.4551180 | 16 / 152 = 10.5% (6.6-16.4%) |
| 23 | 1.4562390 | 0 / 148 | 1.4562107 | 0 / 148 | 1.4551295 | 9 / 152 = 5.9% (3.1-10.9%) |
| 24 | 1.4562390 | 0 / 148 | 1.4562316 | 0 / 148 | 1.4559215 | 5 / 148 = 3.4% (1.5-7.7%) |
| 25 | 1.4562390 | 0 / 148 | 1.4562057 | 0 / 148 | 1.4548937 | 13 / 152 = 8.6% (5.1-14.1%) |
| all | — | 0 / 736 (0-0.5%) | — | 1 / 736 (0.02-0.8%) | — | 55 / 748 = 7.4% (5.7-9.5%) |

**What the controls show.**
- **S** is degenerate under deterministic grading (Section 3.4). Its best grade equals the seed's on every seed, and
  it never escapes.
- **M** (seed constants perturbed) improves on the seed's grade by at most 4.9 × 10⁻⁵ in best grade, and escapes (a
  case gain above τ = 10⁻⁴) in 1 of 736 programs. v2.2 said M "improves within the basin"; we did not check basin
  membership directly, so we now state only the grade change and the escape count. Tuning the seed's constants rarely
  escapes.
- **R** (random strategies) escapes in 3-11% of programs on every seed. Its best grade beats the seed by 1.11 × 10⁻³ to
  1.35 × 10⁻³ on four seeds, and by 3.2 × 10⁻⁴ on seed 24.

So the bar L must clear is set by R: a best grade near 1.4549-1.4559, and an escape share near 7%.

**Seed 21 in detail.**
- R's best program (program 25, generation 5) was drawn within the first 24 children. So the seed-21 bar is reached
  early, whatever L's program count.
- On single cases, the best constructions are 1.45521 (S), 1.45507 (M) and **1.45296** (R, case llm32b_s12). The last is
  the start of Box 1.
- Counts: `report.json`'s summary for seed 21 counts 144 children, and that is right. `state.json` has 147 programs: 2
  island seeds, 144 children and 1 zero-cost migrant in generation 20, which v2.2 counted as a 145th child. The run
  used 438 case evaluations (146 graded programs × 3 cases), 52.6 M units.

### 6.5 Box 1: a certified value below the live leaderboard, and its credit chain [E, outside the protocol]

> **Box 1.** At the time of writing, the best certified value in the repository is **C′₆.₄(b) ≤ [FINAL VALUE:
> 1.4481827503]** (basin deep1200_1000301 at n = 9600, commit `02808ff`;
> `data/constructions/6.4b_medha_basin_deep1200_1000301_n9600.json`; confirmed by all three exact checkers, Section 2.2,
> per the commit; re-certified for this draft with `certify(heights, "b")`). That is **6.3 × 10⁻⁴ below the live Einstein
> Arena leaderboard's best** (1.44881, read 22 Dec 2026), or at least 6.2 × 10⁻⁴ allowing for display rounding.
> - It is classical search, designed and run by Claude Code agents (a closed frontier model) under the author's
>   instructions. The agents' hunts and pushes used at least 87% of the path's optimiser compute (about 89% by the
>   current run records).
> - It started from a strategy drawn by the no-model random-strategy control, from a grammar that Claude Code wrote
>   for this project (Section 3.4).
> - **No credit goes to the open models under study.** It is not the pre-registered H2, and it bears on H1 only as the
>   seed-21 bar of Section 6.4.
> - We report it as evidence that the system and protocol work at the research frontier, not as a contribution.
> - A further doubling to n = 19200 ran 204 restart cycles without a gain and was stopped
>   (`results/record64b/deep1200_1000301_n19200.log`), unlike n = 9600. The resolution ladder has reached its ceiling
>   for this basin; the value stays 1.4481827503. The companion paper [B] carries the record.

**Table 10. The credit chain, step by step.** "Agent" means a Claude Code sub-agent working under the author's
instructions.

| step | who or what acted | what happened | value (certified unless stated) | optimiser compute |
|---|---|---|---|---|
| 0. design | author with coding agents (Claude Code) | the 6.4bp engine, units budget, cases, and the R grammar, written by Claude Code (Section 3.4; a designer prior and, by Section 6.7, the step where the decisive model contribution entered) | — | — |
| 1. random draw [P arm] | R control, seed 21, no model | program 25 drew: splice with a population member, then reverse a random 21% interval; explore at n/2 until 27.4% of the units are left; re-polish from β_min = 30 over 4 stages × 400 iterations; Metropolis at T = 9.28 × 10⁻⁵; population 2; full polish every 5 rounds | case llm32b_s12 (a 32B-derived optimum): 1.4554198 → **1.4529597** at n = 600 | 120,000 units for this case; 360,000 for the program; 52.6 M for the R run |
| 1b. push | `lbfgs_6_4.py`, 1,000 restart cycles per doubling | resolution doubling | 1.4521900 (n = 1200), 1.4518720 (n = 2400) | wall-clock budgeted |
| 2. first hunt | agent: `scripts/eval/basin_hunt_64b.py` | generalised the R-s21 strategy into a parameter space (DIV, FRAC and its jitter, ITERS, TEMP, population, 1-3 M units, added moves including a mirror move) and ran it adaptively from converged and random 48-knot starts; 103 runs | best r0071 **1.4509104** at n = 600, from a **random** start | 169 M units, 11.6 CPU-h |
| 3. push | `lbfgs_6_4.py` / `hires_64b.py` | r0071 to n = 2400 | 1.4501433047 (1.3 × 10⁻³ above 1.44881) | wall-clock budgeted |
| 4. second hunt | agent: `scripts/eval/basin_hunt2_64b.py` | r0071's configuration from 24 fresh random starts at 4 M units (b2_900004: 1.4495641); then iterated deepening, re-hunting from inside the best basin at n = 600 (deep600_1000005: 1.4492713, 4 M units) and at n = 1200 (n1200best_1000104: 1.4487374, 8 M units; then deep1200_1000301 from it: 1.4486794, 8 M units) | below 1.44881 from here on | run records: 80 M (20 batch-2 records; 24 runs launched) + 199 M (28 deepening records, all arms) [CHECK: v2.2 gave ≈ 96 M + 95 M] |
| 5. push | `hires_64b.py --mult 2 --cycles 1000 --bmin 300` | resolution doubling of deep1200_1000301 | 1.4484046488 (n = 2400), 1.4482576185 (n = 4800), **1.4481827503** (n = 9600); the sibling deep600_1000005 was pushed separately to 1.4487828639 (n = 1200) and 1.4483414347 (n = 4800) | wall-clock budgeted: 0.5 h (n = 2400), 0.95 h (n = 4800), 1.43 h (n = 9600) |
| 6. certification | three exact checkers + float recomputation | Section 2.2 | identical bounds | — |

**Compute shares.** The escaping program used 360,000 units, and the whole R run 52.6 M. v2.2 put the hunts at about
360 M units; the run records now on disk sum to about 447 M (hunt 1: 167.5 M over 102 records; batch 2: 80 M over 20
records; deepening: 199 M over 28 records), plus the wall-clock-budgeted pushes. So at least 87% of the path's
optimiser compute came after the draw (89% by the current records), and more than 99% if only the escaping program is
counted. [CHECK: reconcile the record counts with Table 1 (103 hunt-1 runs, 24 batch-2 runs) and decide whether
deepening arms that did not lead to the headline value count towards "the path".]

**What the R draw did and did not show.** The hunt's own ablation suggests the drawn strategy family matters. Among 89
fresh first-hunt runs, the share ending below 1.452 was:
- 0.31 for β_min = 30, against 0.00 for 10, 100 and 300;
- 0.32 for 800 iterations a stage, against 0.00 for 200;
- 0.33-0.39 for segment shares of 0.3-0.4, against 0.12 or less for 0.21 or less;
- 0.62 at 3 M units, against 0.12 at 1 M.

But these are comparisons inside the hunted family, not counterfactuals.

**One counterfactual has been run** (`results/reviewfix/cbeta*.out`, one seed base). The seed strategy with its re-polish
sharpness lowered to CBETA = 300 or 30 gains nothing: its grade is −1.4562572, the converged starts. CBETA = 3,000
gives the seed's −1.4562390. So low re-polish sharpness alone does not escape. The escape needs the drawn combination:
segment reverse and splice, coarse exploration, Metropolis acceptance and a population. The M arm's 1 escape in 736
points the same way.

We still do not claim that a no-model control "produced the key strategic idea" of the record. A no-model control
produced the starting strategy that the agents then developed. Whether hunts at the same compute, started from the seed
or M strategies, would also have got there is untested. [PENDING: hunts from S/M strategies at matched compute.]

**Replay.** Rerun with its case seed, the R-s21 escape replays **bit for bit**: case llm32b_s12 is case index 1, seed
6401. It replays in-process, in the sandbox, and from the run state's program 25
(`scripts/eval/replay_64b.py`; `results/repro64b/replay_seed6401*.json`, `replay_state_p25.json`). An earlier replay
reached the same basin but a different value (1.4524971 against 1.4529597). It had used the run seed, 21, instead of the
case seed (`replay_seed21.json`). The recorded construction is not fully converged: a full polish takes it to
1.4527311.

**Independence from the leaderboard.** We did not read or use any leaderboard construction. This is the authors'
assertion; the evidence for it is below.
- A file containing the leader's construction appeared in the author's Downloads folder at about 23:51 local time on
  21 Dec 2026 (file modification time) [CHECK: time zone and access time]. The authors assert that it was never
  opened, by them or by any agent. The coding agents' tool-call logs for every session are kept in the session
  transcripts, which record each file an agent read [CHECK: archive the transcripts, or a list of every file each
  agent opened, with the release].
- The lineage that later went below 1.44881 starts with run b2_900004. That run began at about 23:33 from a random
  48-knot start (seed 900004). Its record was written at 23:52:09 after 1,160.9 s
  (`results/basins64b/runs/b2_900004.json`).
- Every later step descends from b2_900004 by the hunts and pushes in Table 10. The first certificate below 1.44881 came
  at 00:28 on 22 Dec.
- Every intermediate construction and run record is in the repository.

**Transfer to other problems (exploratory, negative).** Agents ran the same strategy family on 6.2 and 6.3
(`results/hunt62/NOTES.md`, `results/hunt63/NOTES.md`).
- On 6.2, two deepening runs from our record basin ended worse than they started (1.5039959 → 1.5041385 at n = 600;
  1.5032259 → 1.5034623 at n = 1200).
- On 6.3, hopping raised Q at the hunted resolution but lost refinement headroom. Nothing built from coarse starts came
  near our record basin resampled to the same n (−6.1 × 10⁻³ at n = 19,200).

The strategy that worked on 6.4(b) is problem-specific.

### 6.6 The pre-registered strategy pushes (H2) [P, with the two deviations of Section 6.2]

Each arm's best program within the matched K (seeds 21-23) and the seed strategy were pushed from the n = 2400 base
(`6.4b_medha_llm32b_s11_n2400.json`, 1.4539483451, certified ≤ 1.4539483452) with 6,000,000 units, strategy seed 1, on
the Mac (`scripts/eval/push_strategy_64bp.py`; `results/search64bp/push/*.log` and `*.json`; certified exactly by the
script). The L programs are the same under Kaggle and Mac grades (programs 18, 13 and 24).

**Table 11. Strategy pushes from the n = 2400 base.**

| arm, seed (program) | certified result | units used | polishes | seconds |
|---|---|---|---|---|
| seed strategy | no gain (1.4539483452) | 6,000,000 | 386 | 588 |
| S, seeds 21 / 22 / 23 (program 2, the seed) | no gain | 6,000,000 each | 386 each | 596 / 588 / 587 |
| M, seeds 21 / 22 / 23 (programs 3 / 26 / 17) | no gain | 6,000,000 each | 164 / 170 / 228 | 616 / 621 / 593 |
| **R, seed 21 (program 25)** | **1.4532501832** (−7.0 × 10⁻⁴) | 6,000,002 | 1,242 | 735 |
| R, seeds 22 / 23 (programs 23 / 2) | no gain | 6,000,000 each | 493 / 999 | 711 / 707 |
| L, seed 21 (program 18) | no gain | 6,000,000 | 18,303 | 4,408 |
| L, seed 22 (program 13) | no gain | 42,998 (the strategy makes one coarse-to-fine pass and returns) | 3 | 5 |
| L, seed 23 (program 24) | no gain | 6,000,000 | 2,361 | 1,750 |

**H2: not met.** No push certifies a value below 1.44881. The only push that leaves the base is R-s21's program 25,
the strategy that starts Box 1's chain; its 1.4532501832 is 4.4 × 10⁻³ above 1.44881 and also above the Arena paper's
1.4523. The value in Box 1 (1.4481827503) comes from the classical hunts that started from this strategy (Table 10),
outside H2. None of L's best programs gains from the base, although all three escaped converged optima at n = 600:
escape at n = 600 under 120,000 units did not predict a gain at n = 2400 (confound (iii) in Section 6.7).

### 6.7 Where the model contributions entered [E]

The pipeline that produced our best 6.4(b) value had model contributions at two places, from two different models.

| stage | who acted | what it produced in this study |
|---|---|---|
| design: engine, cases, and the random-strategy grammar | Claude Code (a closed frontier model) under the author's instructions | a search space in which a **uniform random draw** (R-s21, program 25, within the first 24 children) escaped a converged optimum by 2.5 × 10⁻³ on one case; the only pushed strategy that improved the n = 2400 base (Table 11) |
| in-loop strategy writing | Qwen3-32B-AWQ (the open model under study), from scratch | strategies that escape more often than R's (descriptive) and beat S and M on best grade in 5 of 5 seeds, but did not beat R on best grade (H1: 1 of 5) and made no push gain |
| development of the drawn strategy | Claude Code agents (basin hunts, deepening, resolution pushes) | 1.4529597 at n = 600 developed into the certified 1.4481827503 (Box 1); at least 87% of the path's optimiser compute |

**The finding.** In this pipeline, the model contribution that mattered for the record entered at design time,
through a frontier coding agent writing the search space, and not at run time, through the open model in the loop. On
peak value the open model did not beat random draws from that space. We state this as an attribution about one
pipeline. It is not evidence that LLMs do not help with search strategy: the two models differ in capability and in
role, and the comparison has four confounds, identified on 24 Dec 2026 after the results:

- **(i) Grammar against from scratch.** R samples complete, working strategies from a grammar of moves that the
  frontier agent wrote and that is known to work on this problem; L writes code from a prose description of the same
  moves. 16% of L's proposals failed before grading (Section 6.3); R's never do. The comparison mixes "choosing" with
  "implementing".
- **(ii) Little room for evolution.** L ran 9-13 generations, 30-42 graded children per seed. An evolutionary loop has
  little time to compound improvements, while a random draw needs none (R's seed-21 bar came within 24 children).
- **(iii) Selection scale against target scale.** Programs were selected on n = 600 cases with 120,000 units each; the
  target is the n = 2400 base with millions of units. L's n = 600 escapes did not carry to the push (Table 11).
- **(iv) Noise in best-of-run values.** Grades of the same program differ by up to 3.6 × 10⁻⁴ between two CPUs, and R's
  seed-22 best did not survive fresh seeds (Section 6.3). A best-of-run rule on five seeds is sensitive to both.

We have no counterfactual for the grammar itself: we did not run a grammar written by the open model, by a person, or
by a different agent. So "the grammar was decisive" is supported by the chain of Table 10 and Table 11, not by a
controlled comparison of grammars. The grammar's author also wrote the prompt's vocabulary (Section 3.4).

### 6.8 Registered follow-up: 6.4bg, the same grammar for every arm [P; results pending]

To remove confounds (i)-(iv), we registered a follow-up, `research/PREREG_64bg.md`, after the 6.4bp results and before
any 6.4bg run: the registration in commit `c67762f` (24 Dec 2026, 22:30 IST), the code in `05413d8` (23:10 IST), and
the target noise floor, measured with no model, in `5398ecb`. Its question is narrower: within the same grammar, does
the open model choose better configurations than uniform sampling or random mutation?

- **Genome.** The 6.4bp random-strategy grammar is written as an explicit genome of typed, bounded genes, and one
  compiler turns every arm's genome into a strategy in the 6.4bp frame (`medha/discovery/problems/signed_search_genome.py`).
  Removes (i).
- **Arms.** R: genomes drawn uniformly (the 6.4bp random-strategy distribution). G: an evolutionary baseline that
  resamples 1-2 genes of the selected parent. LG: Qwen3-32B-AWQ edits the parent's genome, given the grammar, the
  parent's grade and per-case statistics, and the top 5 archive genomes. Seeds 31-35.
- **Length.** Up to 100 graded children per seed (LG: or 3.5 h on Kaggle); R and G are compared on their first K, with
  K = LG's count. Addresses (ii).
- **Primary endpoint at target scale.** For each arm and seed, the top 3 children by Mac grade are each run from three
  converged n = 2400 constructions of the random-family control (not LLM-derived) with 2,000,000 units per start. H1
  passes if LG's best target score is below both R's and G's by more than the floor in at least 4 of 5 seeds; ties count
  against LG. The floor, measured before any LG run, is 10⁻⁶ (the seed genome scores 1.4553923112 at all three seed
  bases; `results/search64bg/floor.json`). Removes (iii).
- **One machine.** Every LG child is re-graded on the Mac and all analyses use Mac grades; fresh-seed robustness is a
  secondary. Addresses (iv).
- **What it cannot remove.** The grammar is still the frontier agent's. A pass would credit the open model with
  choices within that grammar, not with the grammar.

**Results pending.** [PENDING: 6.4bg results, reported under PREREG_64bg.md with all amendments.] The conclusions of
Sections 6.3-6.7 do not depend on them.

## 7. A protocol for attribution

1. **Run matched no-model controls at matched optimiser compute.** Count optimiser evaluations, or refinements, not
   seconds. Include a random-structure or random-strategy control drawn from a grammar with the same vocabulary as the
   prompt. (Section 4.1: a seed-only control certified a new bound on 6.6 and equalled the record on 6.60.
   Section 6.4: a random strategy found the escape. Section 6.3: random strategies beat the LLM on best value in 4 of 5
   seeds.)
2. **Match everything except the proposer**, or list what differs: driver, machine, prompt notes, filters (Section 3.5).
3. **Check that each control can produce a gain.** Under deterministic grading a seed-only child equals its seed
   (Sections 3.4 and 5.2).
4. **Report before and after refinement, as distributions, and lead with matched compute** (Section 5.4: equal
   wall-clock and equal refinements give different readings).
5. **Report compute in both metrics**: optimiser units for every arm, and LLM tokens and GPU time for the model arm
   (Table 1).
6. **Pre-register with an external timestamp**: arms, budgets, primary metric, pass rule, noise floor measured on the
   frozen benchmark, and a power statement. Date every amendment. Label results as pre-registered, confirmatory or
   exploratory.
7. **Treat the run as the unit**, and give per-seed values next to any pooled statistic (Sections 5.3-5.4). Repeat the
   LLM arm under identical arguments and report every batch: our first batch separated completely from its controls
   and the replicate did not (Section 5.4).
8. **Measure headroom before interpreting a null** (Section 4.6).
9. **Check the live leaderboard and every variant that bounds your quantity, with dates** (Section 2.3).
10. **Certify exactly**, with independent checkers, rounding in the safe direction (Section 2.2).
11. **State the credit chain for every headline value**, with compute per step, and run the counterfactual that the
    credit claim needs (Box 1). Keep coding agents, which are tools, apart from the models under study.
12. **Engineering hygiene** (Appendix B).
13. **Grade every arm on one machine.** A budget counted in evaluations equalises compute, not results: in 6.4bp the
    same program graded up to 3.6 × 10⁻⁴ apart on two CPUs, about 180 noise floors (Section 6.3). Measure the noise
    floor on the grading machine, and re-grade every reported best on fresh seeds.
14. **Attribute the search space, not only the proposer.** Say who wrote each grammar, prompt vocabulary and engine,
    and treat them as places where a model contribution can enter. A random control drawn from a strong grammar
    credits the grammar's author, not "no model" (Sections 3.4 and 6.7).

## 8. Related work

**Baselines in LLM-guided search (checked 22 Dec 2026).** Zhang et al. [2024] showed that LLM-based evolutionary program
search had been compared mainly against random sampling or hand-designed heuristics; on four heuristic-design tasks at
10,000 evaluations they found a greedy (1+1)-EPS baseline competitive with FunSearch, EoH and ReEvo, and that sampling
an LLM without search is insufficient. Their controls remove the search but keep the LLM; ours keep the search and the
optimiser and remove the LLM, so the two studies ask complementary questions. FunSearch frames the LLM as a GP mutation
operator that avoids hand-designed primitives [1]; its Supplementary Information Appendix A, which the main text cites for this point, contains no
genetic-programming or other no-LLM search baseline: its ablations (A.1: without skeleton, without evolution, less
diversity, without merging; A.2: choice of LLM) all keep the LLM, and its only non-LLM comparison is the CP-SAT solver
on admissible sets (A.4), not matched in compute (210 instances for at least 50 h each). ELM shows a diff model repairing multi-bug programs where tree-GP node mutation fails in
100,000 trials [Lehman et al.]; both compare per mutation step, not search outcomes at matched compute. Classical
optimisers alone have beaten LLM-search constructions: Boyer and Li [2025] used simulated annealing and gradient ascent
to improve AlphaEvolve's 0.8962 to 0.901564 on the second autocorrelation inequality. Zhang et al. also note that
functional duplicate detection is unsolved, which bears on our novelty-filter finding (Section 4).

**LLM-guided program search.**
- FunSearch [1] evolved short programs with an LLM over millions of samples.
- AlphaEvolve [2] evolves whole programs with frontier models. Its mathematical follow-up [3] covers 67 problems and
  introduces the search mode we follow.
- ShinkaEvolve [4] focuses on sample efficiency.
- TTT-Discover [5] trains the model at test time.
- ThetaEvolve [6] reaches new bounds with an open 8B model.
- Ellenberg et al. [7] re-implement FunSearch with cheap API models.
- The Einstein Arena [8] collects agent results on these problems.
- PatternBoost [9] alternates local search and a transformer.

**Ablations that keep the model.**
- AlphaEvolve's "No evolution" ablation [2, §4] "repeatedly feeds the same initial program to the language model".
- ShinkaEvolve's Best-of-N baseline [4, §5] "ignores the evolutionary history, always using the initial program as
  parent", and still samples from the LLM.
- TTT-Discover [5, §4] matches Best-of-N baselines in LLM samples.

**No-LLM baselines we found.**
- Ellenberg et al. [7] plot a "random priority" line as "a proxy for how well the greedy algorithm does without any
  training at all".
- Georgiev et al. [3, §44.1] contain a no-LLM comparison point inside an oracle puzzle [CHECK: what exactly that
  baseline is].

**Checked prior art (22 Dec 2026).** Zhang et al. [15] benchmark FunSearch, EoH, ReEvo and a (1+1)-EPS baseline at
10,000 evaluations; their controls keep the LLM and remove the search (see the Baselines paragraph above). FunSearch's
Supplementary Information A.1-A.4 contains ablations that all keep the LLM and a CP-SAT comparison that is not
compute-matched; ELM compares single mutation steps (Section 8, Baselines). Comparisons of genetic programming with
LLM-driven code evolution [16] [CHECK: references] remain to be surveyed.

**Compute-matched random baselines elsewhere.** Outside LLM-guided search, comparing a method with random search at
matched compute is standard. In neural architecture search, Li and Talwalkar [17] found random search with early
stopping competitive with leading NAS methods, and Yang, Esperança and Carlucci [18] found that many NAS methods barely
beat randomly sampled architectures within a well-designed search space. That second point is ours too: our random
grammars share the prompt's vocabulary (Section 3.4), so they test the model's choices within a designed space. C1
transfers this practice to LLM-guided construction search; it is not new as a principle.

**Prior signals that optimisers carry late gains (C2).**
- Georgiev et al. concede that "some of the individual improvements it was able to achieve could likely also have been
  matched by more traditional computational or theoretical methods performed by human experts" [3, abstract]. They also
  write: "for problems where the scoring function is cheap to compute, the sheer brute-force advantage of traditional
  methods can be hard to overcome" [3, §1.3].
- In TTT-Discover's Erdős-minimum-overlap result, the discovered algorithm uses "FFT-accelerated gradient descent
  combined with random hill climbing and simulated annealing". They also note: "Surprisingly, the Best-of-25600 baseline
  also improved upon the AlphaEvolve construction" [5, p. 8].
- ShinkaEvolve's best circle-packing program integrates "SLSQP gradient-based refinement with simulated annealing" [4].
- Classical optimisation of autocorrelation constants long predates LLM search: Matolcsi and Vinuesa [13] for the
  supremum of autoconvolutions, and gradient methods by Boyer and Li [14] [CHECK: references], discussed in [3].

We found no measurement of structure quality before against after refinement, compared with random structures.

**Saturation and failure analysis (C4).** Saturation is noted qualitatively in [3], [6] and [7]. ShinkaEvolve reports
that embedding-based novelty rejection with an LLM judge helps [4]. Our text-similarity filter hurt, because it discarded
correct one-line edits (Section 4.7). The two results are consistent if novelty is judged by meaning or by behaviour.

**Small models, cheap hardware.** This is established: ThetaEvolve runs an 8B model "on 4 A6000" [6], and Ellenberg et
al. report inexpensive runs [7] [CHECK: cost figure]. Our laptop and free-Kaggle setting is engineering, not a scientific
claim.

## 9. Threats to validity

**Compute matching and arm differences.**
- **Cross-machine compute matching.** In 6.4bp, units make the optimiser compute per program identical. Wall-clock is
  only a cap (108 s usable per case for S/M/R; 432 s for the main L runs after the canary, Section 6.2). On the Mac the controls' median case took 21-23 s and none hit the cap, but R's
  slowest cases took 33-36 s per seed (S and M at most 27 s). Kaggle's CPU is about 2.6-2.9 × slower on the same
  iteration-budgeted refinement (Section 5.4), so an L strategy as heavy as R's slowest would take about 86-105 s on
  Kaggle, close to the 108 s cap; one with more uncharged work could exceed it. A capped case handicaps L, and the canary
  confirmed it (7 of 12 child cases capped at 108 s). Hence the raised cap for the main L runs and the Mac re-grade
  of every L program (Section 6.2). With the raised cap, 1 of 185 L children had a capped case on Kaggle and none on
  the Mac (Section 6.3). In Section 5, the wall-clock reading gave the controls 34-36 refinements against the LLM's 14-16. The
  matched reading is primary; the two readings agree for batch 1 (9 of 9 pairs each) but not for the replicate (8 of 9
  against 5 of 9).
- **Uncharged work inside strategies.** A strategy's own numpy work outside engine calls is not charged in units. It is
  bounded only by the wall-clock cap. The static checks forbid engine internals, but they cannot forbid a hand-written
  optimiser. In the pushes, L-s21's program needed 4,408 s for its 6,000,000 units against 588-735 s for the S, M and
  R programs (Table 11); it makes many short polishes at coarse resolution, but we have not audited it for uncharged
  work. [CHECK: audit the L arm's best strategies for uncharged optimisation; report seconds per case alongside
  units.]
- **Cross-machine nondeterminism.** Grading is deterministic in units on one machine, but not across CPUs: in 6.4bp the
  same L program graded up to 3.6 × 10⁻⁴ apart on Kaggle and the Mac, and escape counts changed (Section 6.3). The
  registered noise floor (2 × 10⁻⁶) was measured on one machine and does not bound this. Every 6.4bp comparison in
  Section 6.3 uses Mac grades, so H1 and the secondary are within one machine. The Section 5 comparisons are not (LLM
  on Kaggle, controls on the Mac). Their refinement is a different, iteration-budgeted optimiser whose cross-machine
  divergence we did not measure; a divergence of the 6.4bp size would exceed Section 5's smallest margins (for example
  2.2 × 10⁻⁵ and 1.0 × 10⁻⁴), so those pairs could change sign [CHECK: re-grade one Section 5 refinement on both
  machines].
- **Arm differences** (Section 3.5).
  - Driver (graph against plain) in 6.4bp and in the 32B comparison. The 6.4bp check shows identical fitness and
    bit-identical heights under both drivers (Section 3.5). It was not repeated in structured mode.
  - `--small-model --proposal-quality` prompts in L only. The text filter is off under graded fitness, so these options
    change only the LLM's prompt and parsing.
  - The 32B `rich_ideas` prompt notes, distilled from earlier LLM runs (the 14B runs). No control receives equivalent
    information: the random-family grammar is fixed and does not learn from earlier runs, LLM or control. Part of the
    32B arm's before-refinement advantage may be inherited from those earlier runs rather than produced in the run.
  - No mutation control in Section 5.
  - Different machines.
  - Seed grades differ slightly across machines in the 32B comparison (−1.4992231 on Kaggle, −1.4991748 on the Mac), far
    below the 0.004 floor.

**Credit and independence.**
- **The record path used a closed frontier model.** Claude Code sub-agents designed and ran the hunts, the deepening and
  the pushes. This is not the open-model claim.
- **Designer priors in the controls.** The R grammar and the L prompt share a vocabulary written by the author with
  coding agents. "Random" is random within a designed space.
- **The grammar's author is a frontier model.** The random-strategy grammar was written for this project by Claude Code
  (Section 3.4). So the R arm is not "no model": it carries a frontier model's design, made once and offline. Section 6.7
  attributes the decisive step of the record chain to that grammar; we have no controlled comparison of grammars, so
  that attribution rests on the credit chain, not on a counterfactual.
- **Independence from the leaderboard.** The timeline is in Box 1. We cannot prove a negative, but the lineage that went
  below 1.44881 started before the file appeared, from a random start.

**Pre-registration.**
- **Noise floor.** The pre-registered 6.4bp floor came from an sd measured on an earlier case set. Re-measured on the
  frozen cases before any L run, it stands (Section 6.1).
- **What the amendments saw.** The 22 Dec amendment (`f62343e`: 5 seeds, at least 4 of 5, the escape-share
  secondary) was written after the S, M and R seed-21 runs and after the basin hunts that started from the R-s21
  strategy, so it was made with knowledge of R's seed-21 escape and bar. The 23 Dec amendment (`2452192`) came after all
  S/M/R runs and the referee report. Both came before any L output (Section 3.6).
- **No external timestamp.** The pre-registration was not deposited with an external service before the L runs
  [AUTHOR: confirm]; the order rests on git history and Kaggle run timestamps.
- **Push deviations.** The H2 pushes ran at 6,000,000 units (the registration's text says 12,000,000; its committed
  script says 6,000,000) and on seeds 21-23 only (Section 6.2). H2's verdict would change only if a longer push or a
  seed-24/25 push certified below 1.44881, which is far from every observed push (Table 11).
- **Confounds found after the results.** The four confounds of Section 6.7 were identified on 24 Dec 2026, after the
  6.4bp results. They explain why the failure is not evidence of no effect; they were not used to change any 6.4bp
  rule. The follow-up registered to remove them (Section 6.8) has no results yet.
- **Power and false passes.** The H1 primary rule is best-of-run on 5 seeds, passing in at least 4. Under
  exchangeability of L and R alone it passes with probability 6/32 ≈ 0.19 even with no effect. That false-pass
  probability is a limitation of the registered rule: a pass is modest evidence, and a fail is inconclusive. The
  observed 1 of 5 is a fail; with the secondary at 4 of 5 and no push gain, we read it as no detected peak-value
  advantage, not as evidence of no effect.
- **The run-level secondary needs 5 of 5 seeds.** With 5 seeds the one-sided sign test reaches p ≤ 0.05 only when L
  is ahead of R in every seed (p = 1/32); its power is low, and it was corrected once before any L output (Section 6.2).
- **Literature standing changed three times** (Section 2.3). Two of the changes amended H2's threshold, before any L
  run. The leaderboard shows five decimals and may move again.

**Scope.**
- **One model family (Qwen3)**: 4-bit for 8B and 14B, AWQ for 32B. A registered gpt-oss-120b arm has not run.
- **Few runs per arm.**
  - Section 5's after-refinement result is 6 LLM runs (two batches of 3) against 3 control runs, on one problem with
    one model. Batch 1's complete separation (exact p = 0.05) did not replicate: the replicate batch was ahead in 8, 5
    and 5 of 9 pairs on the three readings, and failed the pre-written rule. Between-run variance under one protocol
    (in-loop bests 1.4527-1.4572) is larger than most margins. The 3 control runs are shared by both batches.
  - The before-refinement result has 9 LLM runs against 4 random-family runs, pooled over two protocols.
  - Section 6 has one LLM run per seed on 5 seeds (30-42 graded children each) against one run per control and seed.
- **One main problem.** Sections 5 and 6 are on 6.4(b). The 68a case and the transfer checks are exploratory.
- **No cross-setting conclusion.** The settings differ in problem, model, optimiser, headroom and protocol (Section 1).
- **Benchmark dependence.** Saturation is a property of our 6.60 benchmark.
- **Verifiers.** All checkers were written by AI agents. They are independent in method and code. [CHECK: a human or
  third-party re-check of the headline certificate.]

## 10. Reproducibility

- **Code:**
  - `medha/discovery/`: loop, grading, `structured.py`;
  - `medha/discovery/problems/`: problem definitions (6.4bp: `signed_search.py`, `signed_search_control.py`; the
    grammar's sampler and compiler, shared with 6.4bg: `signed_search_genome.py`);
  - `medha/discovery/seeds/`: engine and seeds (`signed_search_engine.py`).
- **Runs:** `scripts/run/run_discovery.py`; commands are in `PREREG_64bp.md`.
- **Studies and tools:**
  - studies: `scripts/eval/proposal_study.py`, `headroom_660.py`, `failure_decomp_660.py`, `basin_hunt_64b.py`,
    `basin_hunt2_64b.py`;
  - optimisers: `lbfgs_6_4.py`, `hires_64b.py`;
  - replay: `replay_64b.py`;
  - 6.4bp analysis, re-grades and pushes (`OMP_NUM_THREADS=1`, from the repository root):
    ```
    python scripts/eval/analyze_64bp.py --l-root results/search64bp/L-mac      # primary (Mac grades)
    python scripts/eval/analyze_64bp.py --l-root results/search64bp/L-kaggle   # Kaggle grades, reported alongside
    python scripts/eval/regrade_64bp.py mac --l-root <Kaggle L outputs> --out results/search64bp/L-mac --workers 4
    python scripts/eval/regrade_64bp.py fresh --l-root results/search64bp/L-mac --workers 4   # bases 9400/10400/11400
    python scripts/eval/push_strategy_64bp.py --run results/search64bp/R-s21 --program 25 --units 6000000 \
        --out results/search64bp/push/R-s21.json       # likewise for each arm and seed (programs in Table 11)
    python scripts/eval/push_strategy_64bp.py --seed-strategy --units 6000000 --out results/search64bp/push/seed.json
    ```
    The exact push queue is `results/queue/push_19200.txt`.
  - certificates: `verify_6_4.py`, `certify_64b_fast.py`, `research/verification/p64b_independent.py`.
- **Figures and tables:** `scripts/paper/make_figures.py` writes `research/paper/figures/` and
  `research/paper/tables.md`. [PENDING: add the Section 5.4 matched-refinement and per-refinement analysis to
  `make_figures.py`; the numbers above were computed from `results/push64b-32b/*/report.json` and
  `results/push64b-32b-rerun/*/report.json` (`history[].refined`), and the n = 2400 certificates with
  `certify(heights, "b")`.]
- **Registrations and log:** `research/DISCOVERY_PLAN.md`, `research/PREREG_64bp.md`, `research/PREREG_64bg.md`,
  `research/EXPERIMENTS.md`.
- **6.4bp outputs** (commit `66968a6`): `results/search64bp/` (S/M/R runs, `L-kaggle/`, `L-mac/`, `L-mac.log`,
  `analysis_*.txt`, `fresh_*.log`, `push/`).
- **Certified constructions:** `data/constructions/6.4b_medha_*.json`.

[CHECK: archive the untracked run outputs and construction files, commit the remaining scripts, and tag a release with a
DOI.]

## 11. AI-assistance disclosure

**What the coding agents did.** AI coding agents (Claude Code, a closed frontier model, outside the open-model system
under study):
- wrote most of the system's code, the optimisers, all certifiers, the control grammars and the analysis scripts;
  in particular, Claude Code wrote the 6.4bp random-strategy grammar, which Section 6.7 identifies as the step where
  the model contribution behind our best value entered;
- ran experiments under the author's instructions, including the basin hunts and resolution pushes behind Box 1;
- drafted parts of the text, including this draft.

**What is measured.** The open models under study (Qwen3 4B, 8B, 14B and 32B) are the only models whose contributions
are measured under controls. No certified value in this paper is credited to them. The coding agent's contribution
(the grammar, the hunts) is described through the credit chain (Box 1, Section 6.7), not measured against a control.

**What the author did.** The author designed the programme, wrote the registrations, chose the controls, decided what
to report, checked the results, and is responsible for every claim. All mathematical claims are machine-certified in
exact arithmetic.

## References

[CHECK: verify every entry; renumber at submission.]

[1] B. Romera-Paredes et al. Mathematical discoveries from program search with large language models. *Nature* 625
(2024).
[2] A. Novikov et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131, 2025.
[3] B. Georgiev, J. Gómez-Serrano, T. Tao, A. Z. Wagner. Mathematical exploration and discovery at scale.
arXiv:2511.02864 (v3, 22 Dec 2025).
[4] R. T. Lange, Y. Imajuku, E. Cetin. ShinkaEvolve: towards open-ended and sample-efficient program evolution.
arXiv:2509.19349, 2025.
[5] M. Yuksekgonul, D. Koceja, X. Li, F. Bianchi et al. Learning to discover at test time (TTT-Discover). [CHECK: arXiv
number, possibly 2512.23675.]
[6] Y. Wang et al. ThetaEvolve: test-time learning on open problems. arXiv:2511.23473, 2025.
[7] J. S. Ellenberg, C. S. Fraser-Taliente, T. R. Harvey, K. Srivastava, A. V. Sutherland. Generative modeling for
mathematical discovery. arXiv:2503.11061; *Adv. Theor. Math. Phys.* (2025).
[8] F. Bianchi, Y. Kwon, A. Pappu, J. Zou. Harnessing the collective intelligence of AI agents in the wild for new
discoveries (Einstein Arena). arXiv:2606.10402 (v2, 26 Aug 2026). Live leaderboard "Third Autocorrelation Inequality
(Upper Bound)", read 21-22 Dec 2026.
[9] F. Charton, J. S. Ellenberg, A. Z. Wagner, G. Williamson. PatternBoost. 2024. [CHECK]
[10] J. Lehman et al. Evolution through large models (ELM). 2022.
[11] T. Tao et al. Optimization constants repository, `constants/1d.md` (snapshot 19 Dec 2026). [CHECK: URL and
citation form.]
[12] Qwen Team. Qwen3 technical report. 2025. [CHECK]
[13] M. Matolcsi, C. Vinuesa. Improved bounds on the supremum of autoconvolutions. [CHECK: venue and year; local PDF in
`research/paper/`.]
[14] C. Boyer, Z. K. Li. [CHECK: title and venue of the gradient-method autocorrelation paper discussed in [3].]
[15] R. Zhang, F. Liu, X. Lin, Z. Wang, Z. Lu, Q. Zhang. Understanding the importance of evolutionary search in
automated heuristic design with large language models. 2024. [CHECK: authors, venue (PPSN 2024?) and arXiv number.]
[16] [CHECK: GP-versus-LLM code-evolution comparisons.]
[17] L. Li, A. Talwalkar. Random search and reproducibility for neural architecture search. *UAI* 2019. [CHECK: venue,
year and arXiv number (possibly 1902.07638).]
[18] A. Yang, P. M. Esperança, F. M. Carlucci. NAS evaluation is frustratingly hard. *ICLR* 2020. [CHECK: venue, year
and arXiv number (possibly 1912.12522).]
[B] Companion paper on the certified bounds, `research/paper/draft_bounds.md`.

---

## Appendix A. Every marker in this draft, and the changelog

**PENDING (experiments):**
1. [PENDING: 6.4bg results]: Section 6.8 (and at most one sentence in the abstract if they are added).
2. [PENDING: OSF deposit of PREREG_64bg]: Section 3.6.
3. [PENDING: hunts from S/M strategies at matched compute]: Box 1.
4. [PENDING: per-refinement matched curves figure], and the `make_figures.py` addition: Sections 5.4 and 10.
5. [PENDING (optional)]: random-family hybrid and polish spread (Section 5.2); C2 on a second problem (Section 5.4); a
   mutation control in structured mode; 6.4bp transfer to the held-out cases (Section 6.3); 6.4bp pushes for seeds
   24-25 (Section 6.2).

Resolved in v3.0: the 6.4bp L arm (abstract, Sections 1, 6.3, 6.6, 9; Tables 1, 8, 11); the final pre-L hash
(`dd51f54`, Section 3.6).

Resolved in v2.3: report.json's 144 against 145 (report.json is right; the migrant was miscounted); exact certificates
of the three control n = 2400 pushes (Table 7b).

Resolved in v2.2: the 2 extra random-family control seeds (batch 1 meets the rule); S/M/R seeds 22-25; the driver-equivalence
check; the frozen-set noise floor; the pre-declared escape-share secondary and 5 seeds (commit `f62343e`); the CBETA
counterfactual.

**AUTHOR (decisions and facts only the author can supply):**
6. [AUTHOR] name, affiliation and contact (header).
7. [AUTHOR: confirm] that no external (OSF) deposit was made before the 6.4bp L runs (Sections 3.6 and 9).
8. [AUTHOR: decide whether to re-run at 12,000,000]: the H2 push units deviation (Section 6.2).

**FINAL VALUE / COMMIT:**
11. [FINAL VALUE: 1.4481827503]: Box 1 (deep1200_1000301, n = 9600, commit `02808ff`). The n = 19200 rung made no gain,
    so this is expected to be final. Freeze at submission.
12. [COMMIT: confirm against the Kaggle logs]: the L rung launch times relative to `dd51f54` (Section 3.6).

**CHECK:**
13. (FunSearch's main text, its Supplementary Information and ELM were checked on 22 Dec 2026: none runs a no-LLM search control at matched compute.), plus Zhang
    et al. [15], the GP-vs-LLM comparisons [16], Matolcsi-Vinuesa [13], Boyer-Li [14] and Georgiev §44.1: Section 8.
14. Further CHECKs:
    - the live leaderboard screenshot at submission (Section 2.3);
    - the third verifier's run log (Section 2.2);
    - the Downloads file's time zone and access time, and archiving the agents' session transcripts or file-access
      lists (Box 1);
    - hunt unit totals and run-record counts (Table 1, Table 10, compute shares);
    - an algorithm-configuration reference for C1; Li and Talwalkar [17]; Yang et al. [18];
    - the uncharged-work audit (now including L-s21's 4,408 s push) and a human re-check of the certificate (Section 9);
    - a cross-machine re-grade of one Section 5 refinement (Section 9);
    - Claude Code token and hunt wall-clock totals (Table 1);
    - the 8B samples snapshot (Section 4.3);
    - references; the release archive.

**Changelog.**
- **v3.0 (24 Dec 2026), the 6.4bp L arm complete.**
  1. **Results.** Table 8 filled from `results/search64bp/analysis_mac.txt` (primary: one Kaggle child in seed 24 was
     time-capped, so by the 23 Dec amendment Mac grades replace Kaggle grades for all L programs) and
     `analysis_kaggle.txt`; both regenerated with `analyze_64bp.py` and identical to commit `66968a6`. H1 **fails**
     (1 of 5 seeds, seed 24; original 3-of-3 rule 0 of 3); the pre-specified secondary **fails** (L's escape share above
     R's in 4 of 5, p = 0.188). Descriptive: pooled escapes L 31/185, R 16/185, M 0/185; CMH L vs R p = 0.009, OR 2.13;
     L vs M 5/5 (p = 0.031), stated as not a pre-specified test after the 23 Dec correction. Equal-wall-clock,
     beat-parent (computed for this draft), time-capped and validity secondaries added; transfer marked not run.
  2. **Abstract.** The FAIL version is kept and rewritten from the evidence; the PASS version is deleted. Section 1,
     C5 and "What we do not claim" updated.
  3. **Measurement finding.** Kaggle and Mac grades of uncapped L children differ by up to 3.6 × 10⁻⁴ (`L-mac.log`);
     escape counts change (seed 25: 1/42 against 4/42). Protocol item 13 (grade all arms on one machine) and a
     cross-machine threat added.
  4. **Fresh-seed robustness** (`fresh_s21-23_mac.log`, `fresh_s24-25.log`): L below all controls in 2 of 5 seeds;
     R's seed-22 best does not survive fresh seeds.
  5. **H2 pushes** (new Section 6.6, Table 11): only R-s21 gains (1.4539483452 → 1.4532501832); no L, M, S or seed
     push gains; H2 not met. Two deviations disclosed: 6,000,000 units against the registration text's 12,000,000 (the
     committed script says 6,000,000), and seeds 21-23 only.
  6. **Reframing** (new Section 6.7): the model contribution behind the record entered through the search space, a
     grammar written by Claude Code, not through the open model in the loop; four confounds identified on 24 Dec;
     stated as an attribution for one pipeline, not as "LLMs do not help". Sections 3.4, 9 and 11 and Table 10 updated
     to name the grammar's author; protocol item 14 added.
  7. **Follow-up** (new Section 6.8): 6.4bg registered before any run (`c67762f`, `05413d8`, floor `5398ecb`), results
     pending; the paper does not depend on them.
  8. **Other.** Table 1 L row filled (programs, units, tokens, generation seconds) from `L-kaggle/*/report.json`; the
     final pre-L hash `dd51f54` added; the OSF deposit was not made before the L runs (author to confirm); Box 1 notes
     the n = 19200 rung (no gain in 204 cycles); reproducibility commands for `regrade_64bp.py`, fresh re-grades and
     pushes added; an AUTHOR marker class added to Appendix A.
- **v2.3 (23 Dec 2026), after an independent referee report on v2.2.**
  1. **Setting 2 replicate reported.** A second Qwen3-32B Kaggle batch with identical arguments
     (`results/push64b-32b-rerun/`, run `…-20261222-073125`, seeds 11-13) had finished before v2.2 but was not reported.
     Against the same 3 controls it is ahead in 8/9 pairs at matched refinements, 5/9 at equal wall-clock and 5/9 after
     the n = 2400 push (certified 1.4522975361 / 1.4566531078 / 1.4553296014). It **fails** the pre-written ≥ 7/9 rule.
     Combined: 17/18, 14/18, 14/18. Tables 6, 7a, 7b and a new Table 7c; "every LLM run beats every control run" is
     withdrawn; abstracts, Section 1, C2, Section 9 reworded (consistent at matched refinements, not reliable at equal
     wall-clock or after the push; large between-run variance). Replicate seed 11 (1.4522975361 at n = 2400) is noted as
     the best open-LLM-run value, not a record. Margins re-derived from `history[].refined`; batch-1 numbers reproduced
     exactly.
  2. **Table 6 medians.** The inclusion set is stated (children only; island seeds, refined copies and migrants
     excluded) and applied to every arm; v2.2's LLM medians had included refined copies and its control medians used a
     different set. Both versions are shown. Run level before refinement is now 9/9 against 0/4.
  3. **6.4bp counting bug** (commit `2452192`): the island migrant was counted as a child. Table 9, Table 1, Section 1
     and Box 1 corrected (S 0/736, M 1/736, R 55/748; R-s21 52.6 M units); the 144-against-145 CHECK is resolved in
     favour of report.json.
  4. **Pre-registration.** The 23 Dec amendment is described (Mac re-grade, fresh-seed re-grade on bases 9400/10400/
     11400, run-level sign test (L vs R only, after the same-day correction), Fisher/CMH descriptive, K = unit-consuming children). The 22 Dec amendment is
     disclosed as made after the S/M/R seed-21 data and the R-derived hunts. "The more powerful test" is removed; the
     primary rule's 0.19 false-pass probability is a stated limitation; the run-level secondary is shown to be unable to
     reject at five seeds.
  5. **Scope.** C1 is limited to LLM-guided construction search in the papers we checked, with NAS/AutoML precedent
     [17, 18] (CHECK); the `rich_ideas` provenance and its lack of a control equivalent are stated in Sections 3.5, 5 and
     9.
  6. **Minor.** M's "improves within the basin" replaced by the measured grade change; Table 7b caption reconciled (all
     values exact certificates, including the controls' in-loop bests); Box 1 frozen to 1.4481827503 (n = 9600) with
     Table 10 and compute shares updated from the run records (CHECKs remain); Box 1 independence stated as the authors'
     assertion, with the session transcripts named as evidence; Kaggle timing threat now uses R's slowest Mac cases
     (33-36 s per seed).
- **v2.2 (22 Dec 2026), new results.**
  1. **Regime 2b control seeds.** Random-family control seeds 12 and 13 ran (`results/push64b-32b/control/s12`, `s13`),
     with n = 2400 pushes of all three controls. The decision rule pre-written in v2.1 is met: the LLM is ahead in 9 of 9
     pairs under (i) equal refinements (3.7e-4 to 7.1e-3), (ii) equal wall-clock (2.2e-5 to 2.8e-3) and (iii) the
     n = 2400 pushes (8.7e-5 to 2.9e-3). The v2.1 "not detectable at equal wall-clock" came from control seed 11's
     single draw.
  2. **Text updated.** Abstracts, Section 1, Table 1, Table 6 (controls added; medians recomputed from state.json, see
     the notes file), Section 5.4 (rewritten: Tables 7a and 7b, run-level caveats) and Section 9.
  3. **Run-level counts.** Before refinement, now 6/6 against 0/4 (p = 0.005).
  4. **6.4bp controls, seeds 21-25.** Table 9 now has best grades and pre-declared escape shares: S 0/741, M 2/741, R
     4-11% per seed. Table 8 is restructured for 5 seeds, and Section 6.2 records the 22 Dec amendments (5 seeds, at
     least 4 of 5, escape share).
  5. **Resolved PENDINGs.** The frozen-set noise floor (sd 3.82e-7; the floor stands), driver equivalence (identical) and
     the CBETA counterfactual (low sharpness alone does not escape) are now reported, from `PREREG_64bp.md` (commit
     `3b0de43`) and `results/reviewfix/`.
- **v2.1 (22 Dec 2026), after an independent TMLR-style review ("reject in current form, resubmission
  encouraged"):**
  1. **Seed 12 matched refinements.** Seed 12 has 18 generations but 15 refinements. Matched at k = 15 its margin is
     2.39 × 10⁻³, not 2.2 × 10⁻⁵ (Table 1, Table 7). All three matched margins are now stated to hinge on the control's
     16th refinement.
  2. **Section 5 framing.** Section 5 now leads with matched compute. Per-seed P values are 0.84, 0.74 and 0.59, and the
     text notes that pooling ignores clustering. Equal wall-clock is secondary. "Erases" and "removes most" are gone
     from the abstracts. Abstract B no longer contradicts Section 5.4.
  3. **Cross-setting thesis.** The thesis is replaced by per-setting descriptions, with the confounds between settings
     stated (Section 1, Section 9).
  4. **Arm differences.** A new Section 3.5 covers drivers, `--proposal-quality`, the `rich_ideas` provenance, the
     missing M control and the machines. The review said `--proposal-quality` adds a 0.995 pre-evaluation filter in
     6.4bp. The code disables that filter under graded fitness (`loop.py`, line 317), and the draft says so.
  5. **Setting 1** is reworded to "the benchmark could not detect a contribution".
  6. **The record.** It is removed from the abstracts and moved to Box 1, with "no credit to the open models under study"
     and the at-least-87% compute share. The "key strategic idea" claim is dropped, and the counterfactual is added as
     PENDING. The replay finding is added (bit for bit with case seed 6401, so the REPRO marker is resolved), along with
     the Downloads-file timeline.
  7. **Pre-registration.** The noise-floor defect is disclosed, power caveats are added, the secondary metric is marked
     PENDING, commit hashes are given, and OSF is suggested.
  8. **Related work.** Zhang et al., GP-vs-LLM comparisons, Matolcsi-Vinuesa and Boyer-Li are added as CHECKs. C1 is
     weakened.
  9. **Minor.**
     - 6/6 vs 0/2 is labelled [E] (pools two protocols).
     - Case times are now 25.3 / 25.3 / 24.7 s.
     - The Section 5.2 hybrid is now named the seed-only hybrid (no random-family hybrid was run).
     - Program counts are settled at 147 evaluated and 145 children, so M is 18/145 and R is 15/145.
     - The third verifier is added.
     - Appendix D and the author notes are moved to `research/paper/draft_system_v2_notes.md`.
- **v2 (22 Dec 2026):** first draft of the redraft from `draft_system_v2_plan.md`.

## Appendix B. Engineering lessons

1. **Value-mode fitness ties.** When every child starts from the global best and must return something no worse, 95% of
   children tie exactly, and selection degenerates to "newest first" (98.7%). Grade programs as search methods.
2. **Timing-dependent grading creates phantom wins.** A +1.95 in-run margin shrank to +0.37 on fresh seeds. Use
   deterministic budgets and re-grade every claimed win on fresh seeds.
3. **Text near-duplicate filters discard correct small edits** (similarity 0.998 for a one-line fix). Check for
   duplicates by behaviour.
4. **Audit the seed.** Dead code was our seed's only real flaw, and nobody, human or model, saw it until the
   decomposition.
5. **Fit the answer to the budget.** A 3,200-token seed with 2,048-token answers truncated every full rewrite.
6. **Small models copy what they are shown.** Give them ideas, not code.
7. **Fail loudly.** A dead model-server thread produced 2,195 empty answers before we added a stop after 40 consecutive
   failed calls.
8. **Strawman seeds inflate gains.**
9. **Replay with the seed the grader used.** A replay with the run seed instead of the case seed looked like a
   reproducibility failure (Box 1).

## Appendix C. Other exploratory results (not part of the claims)

- **Online bin packing, one seed [E].** Results on held-out test instances, as excess over the L1 bound (noise floor
  0.02):
  - best fit: 4.24%;
  - random heuristics from a fixed grammar: 2.95% (1,156 programs);
  - Qwen3-14B sketch-and-fit: 2.76% (108 programs, 329,758 tokens).

  Not compared with FunSearch, whose published numbers use different instances.
- **Iteration on a converged hybrid [E].** LLM 0/116, control 0/360.
- **Edge-singular terms [E].** A joint re-fit at n = 4800 ends 4.7 × 10⁻⁶ below the plain push (1.4538013501 against
  1.4538060728).
