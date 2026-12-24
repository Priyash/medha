# Pre-registration: 6.4(b) strategy-genome mode (problem 6.4bg)

Written 24 Dec 2026, before any run of 6.4bg (no arm, no calibration grade). The design, arms, metrics and pass criteria
below are fixed; any later change is recorded under "Changes after registration", with its date and reason, above the
results. It follows the 6.4bp study (research/PREREG_64bp.md), whose results are known to the authors and motivate it.

## Why this study

In 6.4bp an open LLM (Qwen3-32B-AWQ) wrote search strategies from scratch; it failed H1 (its best grade beat the
seed-only, mutation and random-strategy arms in 1 of 5 seeds) and the secondary (escape share above the random-strategy
arm in 4 of 5 seeds, 5 required), and no LLM strategy gained when pushed to the n = 2400 record base, while one
random-strategy program did. A review of the gaps (24 Dec) found that the comparison confounded four things:
(i) the random arm samples a grammar of moves known to work, written for this project by a frontier coding agent, while
the LLM wrote code from scratch; (ii) about 10 generations (30-42 children per seed) leave no room for evolution to
compound; (iii) selection graded small-scale escapes (n = 600) while the target is the n = 2400 push; (iv) best-of-run
values are noisy (cross-CPU differences up to 3.6e-4; one random "win" did not survive fresh seeds).
This study removes (i)-(iv) and asks the narrower question that remains.

## Question

- **H1 (credit).** With the SAME strategy grammar and compiler for every arm, at a matched number of graded programs, do
  strategy configurations chosen by an open LLM (editing a parent's genome, given the grammar, the parent's grade and
  per-case statistics, and the archive) produce better target-scale results than (a) configurations sampled uniformly
  from the grammar and (b) an evolutionary baseline that mutates the same parents at random?

## The genome and its compiler

The grammar of the 6.4bp random-strategy control (medha/discovery/problems/signed_search_control.py: moves 1-2 of iso /
interval / smooth / mult / reset / reverse / splice with amplitude and interval share; polish beta_min, stages, iters;
acceptance greedy / threshold / Metropolis with T; population 1/2/4 and parent choice; refresh period; coarse resolution
with probability and share) is written as an explicit genome (a JSON object with typed, bounded genes). One compiler
turns a genome into a strategy block in the 6.4bp frame. Every arm's child is a genome, compiled by that compiler,
checked, run by the fixed 6.4bp engine and graded identically. A genome outside the bounds is rejected before grading
(0 units) and is not a child.

## Arms (same loop: islands 2, children 2, PUCT selection, graded fitness, the 6.4bp graded cases)

- **R (uniform):** each child's genome is drawn uniformly from the grammar (the 6.4bp random-strategy distribution).
- **G (evolutionary baseline):** each child mutates the selected parent's genome: 1-2 genes chosen at random and
  resampled from their prior (a gene of a move that is absent may add or swap a move). The seed's genome is the seed
  strategy's configuration expressed in the grammar.
- **LG (LLM):** Qwen3-32B-AWQ (as in 6.4bp) receives the grammar (every gene, its meaning and bounds), the parent's genome,
  its grade and per-case statistics (start, final, gain, units, polishes), the top 5 archive genomes with grades, and
  the target (strategies are judged after a push at n = 2400 with a 2,000,000-unit budget; they must use their budget);
  it returns an edited genome as JSON. Same prompt-quality options as 6.4bp's L arm; max tokens 1200.
- Seeds 31, 32, 33, 34, 35 for every arm (new; not used in 6.4bp).
- **Run length:** each arm runs until K_max = 100 graded children per seed (LG: or 3.5 h of a Kaggle session, whichever
  first). K for a seed = LG's graded child count; R and G are compared on their first K graded children.

Hardware: LG on Kaggle (2 x T4 for the model; strategies on its CPUs, per-case cap 432 s); R and G on the Mac. Every
LG child is re-graded on the Mac (scripts/eval/regrade_64bp.py, as in 6.4bp) and ALL analyses use Mac grades, so every
comparison is on one machine (removes (iv)'s cross-CPU part).

## Primary endpoint: target-scale score (removes (iii))

For each arm and seed, the top 3 children by Mac grade within the first K are each run, on the Mac, from three
target-scale starts: the three converged n = 2400 random-family-control constructions
results/push64b-32b/control/s{11,12,13}_n2400.json (certified 1.4544561086 / 1.4568420865 / 1.4548787388; not
LLM-derived), with 2,000,000 units per start and the strategy-RNG seed 20000 + k (k = start index). A program's
target score = the mean final R_b over the three starts; the arm-seed score = the best target score among its top 3.
- **H1 passes** if LG's arm-seed score is below BOTH R's and G's by more than the target noise floor in at least 4 of
  5 seeds.
- **Target noise floor:** before any LG run, the seed strategy's target score is measured with strategy-RNG seed bases
  20000, 21000, 22000; floor = max(5 x sd, 1e-6). Recorded here before LG runs.
- **Ties:** a comparison within the floor counts as a loss for LG.

## Secondaries (reported; no claim without the primary)

- Escape share at n = 600 (TAU = 1e-4, as 6.4bp), LG vs R and LG vs G: one-sided sign test over the 5 seeds per
  comparison at alpha 0.05 (5 of 5 needed), reported separately; Fisher/CMH descriptive.
- Best Mac grade within K (the 6.4bp H1 statistic), LG vs R and G.
- Fresh-seed robustness of the top program (bases 9400/10400/11400, as 6.4bp).
- Evolution: the share of children beating their parent, LG vs G (both edit parents; R ignores them), sign test over
  seeds.
- Validity: the share of LG genomes rejected (bounds/parse) and the units used per child.

## Exploratory (labelled exploratory in any paper)

- Each arm's best program pushed from the record base (problems/signed_search.RECORD_BASE, n = 2400, 6,000,000 units),
  certified; any certified value below 1.44881 (the live Einstein Arena leaderboard, 21 Dec 2026) is reported with its
  full credit chain.

## Not done before the results

No LG output is read before this file is committed. Calibration (the target floor, R and G runs) uses no model. The
grammar, its bounds, the compiler and the prompt are frozen at the commit that adds the 6.4bg code; changes after that
are recorded below with dates.

## Threats to validity

- The grammar was written by a frontier coding agent (Claude Code) in this project. This study measures the open LLM's
  contribution WITHIN that grammar; the grammar's own contribution is stated separately and is not credited to the open
  model.
- One model (Qwen3-32B-AWQ), one problem (6.4(b)), 5 seeds; a pass is evidence for this setting only.
- LG's prompt carries information R and G cannot use (grades in natural language); that is the treatment, not a
  confound. G receives the same parents through the same selection.
- K is set by LG's throughput; R and G are truncated to it.

## Changes after registration

- **24 Dec 2026, at the commit that adds the 6.4bg code (before any 6.4bg run, calibration or model call):**
  implementation details the registration left open, fixed here.
  - **Seed genome:** the 6.4bp seed strategy is not exactly expressible in the grammar. The 6.4bg seed program is the
    closest genome (iso kick 0.01, beta_min 3000, 9 stages, 400 iters, greedy, population 1); it omits the seed's
    initial full polish of the start and its per-round extra RNG draw (medha/discovery/problems/signed_search_genome.py,
    seed_genome). The target floor is measured on this compiled seed genome.
  - **Parent choice is not a gene:** in the 6.4bp grammar it is a fixed per-round 50/50 rule (best or random member), so
    a gene would break R's reproduction of the 6.4bp random-strategy distribution. The 6.4bp random control's answers are
    byte-identical before and after the refactor (hash over 65 seeds x 30 proposals; a smaller hash is pinned in a test).
  - **G mutation:** 1-2 genes resampled from their prior, each forced to change; a splice move with population 1 forces
    population 2.
  - **LG prompt:** options that only apply to code (hook mode, tolerant diffs, helpers, guidance) are off for genomes;
    the others (tried changes, IDEA line, directions, token budget) are kept.
  - **Kaggle sessions:** LG seeds in three rungs, (31, 32), (33, 34), (35), to stay under the 12 h session cap with
    210 min per seed and model loads; --max-graded 100 is exact (children past the cap are not graded).
  - **Beat-parent share:** for LG children whose parent is the seed, the comparison uses the seed's Mac grade.
- **24 Dec 2026, target noise floor (before any LG run, including the canary):** the compiled seed genome's target score
  is 1.4553923112 at all three seed bases 20000/21000/22000 (it makes no gain from the three converged n = 2400 starts,
  1.4544561085 / 1.4568420864 / 1.4548787387, in 2,000,000 units each), sd 0, so floor = max(5 x 0, 1e-6) = 1e-6
  (results/search64bg/floor.json). Consequence, stated before any LG output: a program that does not leave the n = 2400
  starts scores exactly 1.4553923112, so ties at that value are expected and count as losses for LG.

## Results

(not yet run)
