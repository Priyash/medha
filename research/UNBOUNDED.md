# Unbounded self-improvement: what can be tested, what the literature shows, and the pre-registered test

> Moved 15 Dec 2026: `LEADS.md`, `FRONTIER_REVIEW.md`, `ARCHIVE_OF_ATTEMPTS.md`, `NOTES_INDEX.md` and `debate/` are now under `research/archive/`; the code of every study before section 21 is in the tag `archive/cac-cps-cse-2026-12-15`.

Started 13 Dec 2026 (07:50 UTC), in answer to: "check more research paper including alpha proof or other established
research and try to build yourself a research work which will prove this self evolving unbounded intelligence".

This file is the design, written BEFORE the results it predicts. Sections 1-6 and the predictions in 7 were committed
before the whole-world pilot (7) had produced a number. Results are appended below the line at the end, never edited
into the earlier sections.

## 1. What can honestly be claimed

"Unbounded" is a statement about a limit, so no finite run can prove it. Every system below was shown to improve for
as long as it was run; none was shown to improve forever, and none is claimed to. What a finite experiment CAN
measure is the **price of a level**: how much compute the next level costs, as the level rises.

- If what the system has learned makes the next level cheaper than it would otherwise be, but the price still rises
  without bound, the system has a **finite horizon at any fixed compute budget** (the budget reaches level n where the
  price of n exceeds it). It can still be useful, and it is the usual case (below).
- If the price stays flat over the whole tested range, the system is **compounding** there: a fixed per-round budget
  keeps buying a level per round. That is the strongest statement a finite run supports, and it is a statement about a
  (system, world) pair, never about the system alone.
- A claim about "intelligence" or about an LLM does not follow from either. The toy world has an exact verifier and a
  hidden hierarchy; real domains have neither for free. What follows is a measured horizon and a list of the
  ingredients that moved it.

## 2. What the established systems show (primary sources read 13 Dec; paraphrased)

| system | verifier | where tasks come from | what accumulates | evidence on the price of a level |
|---|---|---|---|---|
| AlphaZero on Hex (Jones 2021) | win/loss, exact | self-play | policy/value net | compute to reach a given strength rises exponentially in the strength and again in board size; about 7x per board-size step for perfect play |
| AlphaProof (Nature 2025; DeepMind 2024) | Lean kernel, exact | a Gemini model auto-formalizes about a million informal problems into Lean; at test time the system generates and learns from millions of variants of the target | policy net trained by RL, plus per-problem test-time RL | the hardest competition problems took up to three days each; both combinatorics problems were not solved |
| AlphaGeometry (Nature 2024) | symbolic deduction engine, exact | 100 million synthetic theorems and proofs, no human demonstrations | language model trained on the synthetic data | 25 of 30 olympiad problems; AlphaGeometry 2 reaches 84% on 25 years of problems |
| AlphaEvolve (2025) | automated evaluators with a score | LLM proposes code edits; evolutionary database | best programs found | gains where a machine-gradable score exists (4x4 complex matrices in 48 multiplications) |
| STP, self-play theorem proving (Dong and Ma 2025) | Lean / Isabelle, exact | a conjecturer trained on conjectures "barely provable" by the current prover | prover and conjecturer | doubled LeanWorkbook from 13.2% to 28.5% at 51.3B tokens; 98.5% of the compute of plain expert iteration produced no proof |
| Absolute Zero Reasoner (2025) | a code executor | one model proposes and solves its own code-reasoning tasks | the one model | best among "zero-data" models at the scale tried; no claim beyond it |
| Darwin Godel Machine (2025) | benchmark scores | the agent edits its own code; an archive keeps every variant | an archive of agents | SWE-bench 20% to 50%, Polyglot 14.2% to 30.7% in 80 iterations; it beats baselines without self-modification and without the archive; the foundation model stays frozen |
| DreamCoder / Stitch / LILO | exact on examples | wake: real tasks; sleep: dreams from the library | a library of abstractions plus a neural search policy | library learning pays, but the search cost rises with the library; Stitch compresses 1,000 to 10,000 times faster than DreamCoder; one LLM synthesis round costs about as much as 48 CPU-hours of DreamCoder search |
| POET / Enhanced POET | agent's score | environments are generated and paired with agents; stepping stones transfer | environment-agent pairs | the original lacked a universal progress measure and had a limited problem space |
| OOPS (Schmidhuber 2002/04) | quickly checkable solutions | an ordered problem sequence | the earlier solutions, as a prefix that reshapes the search | bias-optimal incremental search; reuse sped search up about 1000 times in its experiments |

Three general results that bound all of the above:

- **Self-improvement cannot create information the system does not already have** (the sharpening analysis, Huang et
  al. 2024). The information in a self-improving loop comes from the verifier and from the world's tasks; search
  turns it into knowledge. Whether the conversion keeps pace is the whole question.
- **The generation-verification gap governs how much a model can improve itself** (Song et al. 2024); a verifier
  that is exact and cheap, as here, is the best case.
- **Replace versus accumulate** (Gerstgrasser et al. 2024): training each generation on only the previous generation's
  output degrades; accumulating the earlier data does not. A library and a policy refit must accumulate.

And the one result that says when growth is exponential rather than bounded: a 2026 theory of self-play theorem
proving shows that if the graph of theorems is well connected (an isoperimetric condition) and each iteration's
training error is small enough, the set of theorems the prover can prove grows exponentially with the iterations,
with an exact verifier assumed. So whether a loop compounds is a property of the **structure of the world**, not
only of the learner. (Read through a summariser from the first part of a very long page; the statement of the
theorem is the paper's own introduction.)

What the table does not contain is a system whose price per level stays flat for ever. The honest reading of
the literature is: sustained improvement, at a price that usually rises, in domains with an exact verifier and
structure to reuse.

## 3. The four ingredients the successful systems share, and where this loop stands

1. **An exact verifier.** Medha's toy world: the hidden program is executed, no model judges. Present.
2. **Tasks near the frontier, paced by the learner.** The band curriculum (solve rate between 0.1 and 0.6). Present.
3. **Amplify, then distil.** Search at a larger budget than the deployed one finds solutions; the certified ones refit
   the policy and mine the library (the AlphaZero / expert-iteration pattern). Present (the 2x wake margin, the
   conditioned policy with hindsight relabels and dreams, the symbolic library).
4. **Structure the learner can reach.** Each new skill must be near what is already known, and visible. In this world
   the new routines are compositions a + b of known ones, but a task shows a routine only up to the depth it is cut at
   (the cut world). Partly present: the 13 Dec oracle studies found the learner's library holds 2.3 whole routines of
   86 at the end of a run.

Missing, compared with the systems above: abstractions with parameters (DreamCoder's lambdas; here macros are
straight-line), a learner that generates its own novel tasks (AZR, STP; here the world supplies novelty), and
re-verification of what was learnt on tasks it did not train on is present only as the held-out capability test.

## 4. The test

**Level and price.** For a run, level(c) is the running maximum of `reach` (the deepest depth mastered at the top of the
band by recent verified attempts) after cycle c, and E(c) the cumulative search evaluations. For a window of 5
cycles: price = mean over seeds of (evaluations spent) / mean over seeds of (levels gained), charged at least 0.05
levels a window. `scripts/cost_per_level.py` computes the table, the slope of ln(price) on the level (per level;
positive means the price rises) and a bootstrap 95% interval over seeds. Price doubles every ln2 / slope levels.

**Pre-registered classification of an (arm, world) family** (N seeds, 40 cycles):

- FLAT: the upper end of the slope's 95% interval is at most +0.05 per level (price doubling no faster than every 14
  levels) and the final mean level is at least 12.
- RISING: the lower end of the interval is above +0.05.
- INCONCLUSIVE: otherwise. A family where most seeds end at the depth cap (32) is reported as capped, not FLAT.

**Compounding contrast.** The same world with the library switched off (`whole-cond-topk-nk`: same search, same
policy, same compute, no macros). Compounding from accumulated knowledge means the final level of the library arm
exceeds the no-library arm's by at least 4 levels, paired by seed, with the interval above 0.

**Keeping up** (secondary). Deployed pass at a fixed budget (600) on tasks of the world as it then is, from the
existing capability snapshots, against the world's age. FLAT keeping-up means no fall from age 10 to age 40.

**What the test cannot do.** It cannot show the price stays flat beyond the levels reached; it cannot separate "the
loop compounds" from "the world has a cap" if runs hit the depth cap; and a slope from 8 windows of one family is a
description, not a law.

## 5. Worlds

- **cut** (the world every earlier study used): a task is a concatenation of routine draws, cut at the depth asked for.
- **whole** (new, `dsl.TaskGenerator(whole=True)`): the same routines and weights, but a task is made of complete
  routines whose lengths add up to exactly the depth asked for. A lone primitive fills a gap no routine fits. It
  is the positive control: if the price is flat anywhere, it should be here, and a rising price here points at the
  loop and not at what the world hides.
- **growth rate g** (`world_grow`): routines added per cycle, 1, 2 (the default) or 4. The theory in 2 predicts a
  threshold: the loop can only compound while it absorbs routines at least as fast as the world adds them.

## 6. Evidence before any new run: the price of a level in the cut world (stored runs, seeds 0-39)

`python scripts/cost_per_level.py <runs> --arms ... --seeds 0 39 --window 5`

| arm | levels reached | k-evals per level, first window | last window | ln(price) slope per level (95% CI) | price doubles every |
|---|---|---|---|---|---|
| reference | 11.8 | 16.6 | 159 | +0.267 [+0.143, +0.467] | 2.6 levels |
| cond-topk (40 seeds) | 13.2 | 11.0 | 139 | +0.222 [+0.123, +0.374] | 3.1 |
| cond-topk (all 80 stored seeds) | 12.2 | 10.8 | 160 | +0.232 [+0.144, +0.351] | 3.0 |
| no-policy | 8.7 | 43.2 | 402 | +0.463 [+0.307, +0.712] | 1.5 |
| no-knowledge (no library) | 4.0 | 18.7 | 2,236 | stalls: no gain after cycle 5 | |
| world-slow (1 routine a cycle) | 12.3 | 18.4 | 152 | +0.201 [+0.070, +0.379] | 3.4 |
| cond-topk-oracle-all (perfect library) | 13.1 | 8.4 | 100 | +0.186 [+0.086, +0.342] | 3.7 |
| cond-topk-oracle6 (library of the last 6 cycles' routines) | 13.3 | 9.2 | 64 | +0.097 [+0.017, +0.212] | 7.2 |
| cond-topk-hier | 13.2 | 11.0 | 146 | +0.234 [+0.127, +0.407] | 3.0 |
| cond-topk-mdl | 12.0 | 11.2 | 144 | +0.249 [+0.109, +0.466] | 2.8 |

Reading: in the cut world every arm has a RISING price (its interval is above +0.05); the library and the policy
bend the curve (without the library the system stalls at level 4) but do not flatten it. The shape is the classic
one: in AlphaZero strength grows with the logarithm of compute, so the price of a unit of strength rises
exponentially. Handing the system a perfect library does not flatten it either (+0.186), and a slower world barely
helps (+0.201): in this world the library's content and the world's speed are not what bends the price; what the
search must do with a library of that size is. (Descriptive; these arms were not pre-registered for this test.)

## 7. Pre-registered predictions for the whole-world study (written before any whole-world run finished)

Arms (all with the whole world, 40 cycles, depth cap 32, the other settings those of the cut-world `cond-topk`):
`whole-cond-topk` (g = 2), `-g1`, `-g4`, `-nk` (no library), `-prefix`, `-hier`.
Pilot: seeds 0-2, exploratory, no verdicts; its job is to see whether anything is broken and to freeze the
confirmation. Confirmation: fresh seeds 100-119, the arms the pilot leaves standing, the classification of 4.

My probabilities, before the pilot:

| prediction | P |
|---|---|
| W1. whole-cond-topk (g=2): slope at least 0.08 lower than the cut world's cond-topk (0.232), i.e. at most 0.15 | 65% |
| W2. FLAT by the rule of 4: g=1 / g=2 / g=4 | 30% / 20% / 5% |
| W3. the library matters here too: final level of whole-cond-topk minus whole-cond-topk-nk at least +4 levels (paired) | 90% |
| W4. the slope rises with the world's speed: slope(g1) < slope(g2) < slope(g4) | 70% |
| W5. prefix-closed search and macros of macros each change the slope by less than 0.05 either way | 60% |
| W6. the whole world makes NO difference (slope at least 0.20, as in the cut world) | 25% |

What each outcome would mean:

- **W2 FLAT at g=1 or 2**: the positive control passes. The loop's machinery compounds when each routine is shown whole
  at the pace it can absorb; the cut world's finite horizon is then a consequence of what the cut hides, and the next
  lever is a mechanism that gets the learner to see whole structure (asking for deeper tasks, or composing
  hypotheses from parts), measured with the same instrument.
- **RISING in the whole world, any g**: the loop's own machinery has a finite horizon in this task family even with the
  structure fully visible. Then the candidates are, in order of what the cut-world oracle studies suggest: the cost of
  searching a growing library (cond-topk prunes to 12 symbols a position), the 12-step macro cap, the library's
  eviction of old building blocks that later routines reuse (a new routine is a + b with b drawn from ALL routines,
  so an old macro can be needed again), and the 4-symbol search depth. The follow-up is to switch each off in turn
  with `library_max`, `macro_max_len`, `hier_mining` and `search_depth`.
- **W6 true**: visibility is not the limit, which would contradict the oracle studies' reading of the cut world.

## 7b. The ladder (added 13 Dec, 08:30 UTC, after a one-seed look at the whole-world pilot and before any ladder run)

Order of events, so the predictions can be weighed: the section 7 predictions were committed (ae825d8) before any
whole-world run finished. Then I looked at the first two finished runs (seed 0 only, exploratory): `whole-cond-topk`
sat at reach 4-6 for the whole run (the cut world's `cond-topk` reaches about 13), `whole-cond-topk-nk` stayed at 4.
That is the opposite of W1/W2. The reading I take from it, before the other seeds are in: the whole world is not an
easier world. A depth-d task is built from whichever whole routines fit exactly, so at one depth there are many
different tilings and few repeats, while in the cut world a depth-d task is a prefix of the newest lineage, so the same
few structures come back every cycle and can be mined. What the loop has to absorb per level is the number of DIFFERENT
structures the level contains (its width), not how much of each it sees. The whole world is therefore not the positive
control I said it was.

The positive control that follows from that reading is a world whose width is fixed and set by me and whose depth is
unbounded within the run: the **ladder**. `w` hidden programs ("lineages") of 96 steps each, grown so that every run
of 5 consecutive steps is as short as it looks and every prefix keeps a varied, non-empty output; a task of depth d is
the first d steps of one lineage, chosen uniformly. Nothing grows. Depth d + 1 is depth d plus one step, so what the
system learns at one depth is exactly what the next needs. If any world lets this loop's price per level stay flat, it
is this one at w = 1.

Two limits are set by constants of the loop, not by the world, and the test must not mistake them for failure of
compounding: the search writes at most 4 symbols and a mined macro has at most 12 steps, so a flat library reaches
about depth 48 (and only if its macros end where the tasks end; prefix-closed search removes that proviso), and macros
of macros are capped at 32 steps. A literally unbounded ladder needs recursion without a cap. So the ladder measures
the price up to the architecture's wall, and the **horizon** statistic (the level up to which the price stays within
3x of its second-window value) reports where the wall is.

Arms (cond-topk settings, 40 cycles, depth cap 96): `ladder-w1`, `-w2`, `-w4`, `-w8`; controls `ladder-w1-nk` and
`ladder-w4-nk` (no library); `ladder-w1-prefix`; and the negative control `iid-cond-topk` (every task a fresh random
program: there is nothing to reuse, so nothing can compound). Pilot seeds 0-2, exploratory; confirmation on fresh seeds
with the rule of section 4.

| prediction (my probability, written before any ladder run) | P |
|---|---|
| L1. ladder-w1 ends at a mean level of at least 20 | 70% |
| L2. FLAT by the rule of 4: w1 / w2 / w4 / w8 | 40% / 35% / 25% / 10% |
| L3. the library is what climbs the ladder: final level of ladder-w1 minus ladder-w1-nk at least 8 | 90% |
| L4. iid-cond-topk ends at level 5 or below and is not FLAT (nothing to reuse) | 95% |
| L5. prefix-closed search adds at least 4 levels to ladder-w1 | 55% |
| L6. the price rises with width: slope(w8) > slope(w1) | 80% |
| L7. ladder-w1 hits a wall: its horizon is shorter than the levels it reaches | 60% |

Reading the outcomes:

- L2 true for w1 and w2 but not w8: compounding in depth holds while the width stays within what the loop absorbs; the
  price of a level is then a function of width, which is the quantity to improve (and the cut world's width grows by
  two routines a cycle, which would explain its rising price).
- L2 false for w1: the loop cannot compound even on the easiest ladder, so its machinery, not its world, is the limit;
  the next step is the ablation of 7.
- L4 false (iid climbs): the instrument or the loop is crediting something that is not reuse; stop and find it.

### 7c. What the confirmation reports (fixed before it runs; 13 Dec, 08:34 UTC)

One mechanical run happened before this was written: a 10-cycle `ladder-w1` run on seed 0, to see that the loop runs on a
ladder at all; I printed its per-cycle series (reach 7 and 2 macros at cycle 10, about 89 k evaluations). Seed 0 is not in
the confirmation. The whole-world pilot (seeds 0-2) is described in 7b and reported in its results
section. Nothing from seeds 100-119 has been run.

Confirmation: GitHub workflow `ladder` (tag `confirm`), arms `ladder-w1`, `ladder-w1-nk`, `iid-cond-topk`, `ladder-w2`,
`ladder-w4`, `ladder-w8`, `ladder-w4-nk`, `ladder-w1-prefix`, `ladder-w1-hier`; seeds 100-119 (20 per arm); 40 cycles; depth cap
96; window 5. The numbers come from `scripts/cost_per_level.py --max-depth 96` with the contrasts below, paired by seed.
Seeds 0-2 (local pilot) are exploration and are not pooled with the confirmation.

| prediction | the statistic that decides it | true if |
|---|---|---|
| L1 | final level of `ladder-w1`, mean over seeds | at least 20 |
| L2 | class of each of w1, w2, w4, w8 (section 4 rule, cap 96) | FLAT |
| L3 | `ladder-w1` minus `ladder-w1-nk`, final level, paired | difference at least 8 and its 95% interval above 0 |
| L4 | `iid-cond-topk` final level and class | mean level at most 5 and class not FLAT |
| L5 | `ladder-w1-prefix` minus `ladder-w1`, final level, paired | difference at least 4 and its interval above 0 |
| L6 | `ladder-w8` minus `ladder-w1`, slope of ln(price), paired | difference above 0 and its interval above 0 |
| L7 | horizon of `ladder-w1` (3x rule) | not "never exceeded" (the price does leave 3x of its second window) |

`ladder-w2`, `ladder-w4-nk`, `ladder-w1-hier` and the other contrasts the report prints are exploratory. A class of CAPPED
(most seeds at depth 96) is reported as capped. If more than half of a family's later windows gain less than 0.05 levels the
report says the run stalled; its slope is then a description of the stall (the price of a stalled level is only
bounded from below), and the class stays INCONCLUSIVE unless the interval says RISING.

### 7d. Results: the whole-world pilot (exploratory; 3 seeds, 40 cycles; seeds 0-2 per arm; 13 Dec)

`python scripts/cost_per_level.py /tmp/whole_flat --arms <the six> --seeds 0 2 --max-depth 32`. With 3 seeds the bootstrap
intervals are wide and the slope of a stalled family describes the stall (most later windows gain less than the 0.05
floor), so no class is called; every arm is INCONCLUSIVE by the rule. What can be said is in the levels.

| arm | final level per seed | mean | library size per seed | evaluations (k) per seed |
|---|---|---|---|---|
| whole-cond-topk | 8, 7, 9 | 8.0 | 15, 12, 16 | 693, 617, 622 |
| whole-cond-topk-nk (no library) | 4, 4, 4 | 4.0 | 0, 0, 0 | 790, 771, 817 |
| whole-cond-topk-g1 (1 routine a cycle) | 6, 6, 17 | 9.7 | 14, 11, 18 | 679, 634, 616 |
| whole-cond-topk-g4 (4 a cycle) | 6, 7, 11 | 8.0 | 11, 12, 22 | 628, 587, 542 |
| whole-cond-topk-prefix | 6, 7, 10 | 7.7 | 12, 15, 13 | 636, 612, 678 |
| whole-cond-topk-hier | 6, 7, 9 | 7.3 | 11, 14, 20 | 685, 598, 646 |

Against the section 7 predictions (each is judged on 3 seeds, so none is settled):

- **W1** (the whole world's price rises at least 0.08 per level slower than the cut world's 0.232): not supported. The
  slope of `whole-cond-topk` is +0.567 [-1.47, +1.21], and the family reaches level 8, not 13. The whole world is harder,
  not easier, for this loop; I had the direction wrong.
- **W2** (FLAT at g = 1, 2, 4): no family is FLAT.
- **W3** (the library matters, at least +4 levels over `-nk`): met on these seeds, +4.00 [+3.00, +5.00] paired. The library is
  what climbs at all: without it every seed stops at 4 and stays there for 35 cycles.
- **W4** (slope g1 < g2 < g4): not supported (+0.03, +0.57, +0.13); the final levels do not order either (9.7, 8.0, 8.0),
  and one g1 seed reached 17, which says the seeds differ more than the arms.
- **W5** (prefix-closed search or hier change the slope by under 0.05): the differences are +0.63 and +0.84 with intervals
  that include 0 (wide); not settled, no sign of a level gain (-0.33, -0.67).
- **W6** (the whole world makes no difference, slope at least 0.20): the slope is above 0.20 but its interval spans 0.

What this changes: one of the two reasons I gave for the whole world, that it removes what the cut world hides, is wrong
(the whole world hides nothing and is harder). The other, that the width of a level (distinct structures to absorb) is
the load, is untested here, and the ladder tests it by fixing the width.

## 8. Rules for the study

- Pilot results are exploratory. A claim needs the confirmation, with the arms, seeds and rule fixed before it runs.
- Compute is compared as search evaluations (the per-cycle budgets are the arms' own, identical across arms except
  where an arm's name says otherwise); wall-clock is reported beside it, since a long macro applied twice can make a
  huge integer (the 12 Dec seed-61 case) and evaluations do not see that.
- No result is described as a proof of unbounded improvement. The strongest sentence the test can support is "the
  price per level stayed flat (interval above) over levels a to b in world W".

## 9. A second reading: Nature, Science, economics and artificial life (13 Dec, 09:10 UTC; paraphrased; added after the ladder pilot began)

Asked for ("use more paper from nature or other scientific platform"). Read for one question: **what does a field that
has actually measured "unbounded" do to test it, and what does it count as evidence?** Where only a snippet or an
abstract could be read, the source line says so.

**9.1 Evolution: the one place "unbounded" was tested with a held-out prediction.** In the long-term evolution
experiment, 12 populations of E. coli were followed for 50,000 generations. Fitness gains slow down at every point, so the
curve looks as if it is approaching a ceiling. Wiser, Ribeck & Lenski (Science 2013) fitted two families: a hyperbola
(w = 1 + a t / (t + b), which has an asymptote) and a power law (w = (c t + 1)^p, which has none). They fitted on a
truncated early part of the data (for example the first 20,000 generations) and asked which predicted the later
trajectory. The hyperbola kept underestimating later gains; the power law predicted them. A later paper (Lenski et al., Proc
R Soc B 2015) saw the 40,000 to 60,000 generation stretch gain about 5.1% against about 1.3% predicted by the hyperbola and
about 3.9% by the power law, and no ceiling in sight. The mechanism they give: clonal interference plus diminishing-returns
epistasis (a mutation helps less on a fitter background).
*What this changes here.* (a) "Unbounded" is not "flat price". The E. coli curve decelerates throughout and is unbounded;
a wall is what bounded looks like (zero gain for ever, price going to infinity). My section 4 rule calls only FLAT a success;
a decelerating-but-unbounded family is a different and real outcome, so the report now has a second axis. (b) The accepted
test is a held-out prediction between a bounded and an unbounded family, so `scripts/cost_per_level.py --fit` does exactly
that on level against cumulative evaluations (fit on the first half of the cycles, predict the second half; hyperbola
against power law, logarithm and line; bootstrap over seeds). It is fixed before the confirmation: UNBOUNDED when the best
unbounded law cuts the held-out error by at least 10% and the bootstrap interval of the error difference is above 0; BOUNDED
when the hyperbola does by at least 10% with the interval below 0; otherwise UNDECIDED. It can reject a ceiling inside the
range seen. It cannot prove there is none: a straight line is also what a very distant ceiling looks like, and the
unit tests say so (a linear world is never called BOUNDED, and is not called UNBOUNDED either unless the hyperbola does
worse). (c) The power here is small: 40 cycles against 2,500 times as many generations, so an UNDECIDED is the likely
verdict for a slowly bending curve and says nothing.

**9.2 Economics: the same quantity, measured for human research.** Bloom, Jones, Van Reenen & Webb (American Economic
Review 2020) find that research effort has to rise steeply to keep growth constant: research productivity falls sharply
(Moore's law needs many times the researchers it needed in the early 1970s). The price of the next unit of progress rises
in the one large system for which it has been measured, so a rising price is the usual case, not a defect of a learner.
Romer (1990) against Jones (1995, Journal of Political Economy; reviewed in Jones 2022, Annual Review of Economics): ideas
are produced at a rate proportional to research effort times (stock of ideas) to the power phi. With phi = 1 ("standing on
shoulders") the price per idea is flat in the stock and growth is endogenous; with phi < 1 the price rises as a power of the
stock and growth is tied to effort. If the level is the logarithm of the stock, c L = ln A, the slope of ln(price) on the
level is c (1 - phi): zero exactly when phi = 1. That is an interpretation, not a derivation from the loop, but it says what
"the price is flat" would mean for the library: the new level is bought by reusing the old one whole.
The Anthropic Institute working paper (WP 2026-04, Jones and co-authors) models AI progress as a loop in which capability
growth rises with research input to a power lambda and falls with the stock to a power beta (ideas getting harder to find);
automation feeds the loop; the system accelerates without bound if the feedback strength (lambda times the compute share
times a weak-link term) exceeds beta and settles at a steady growth rate if not. The paper itself reports that its fit to
the capability index cannot tell many parameter sets apart and says its numbers are not probabilities. Epoch's work on the
returns to software R&D and a Hugging Face paper on a "recursive reproduction number" use the same threshold at 1 (the
second only at abstract level; no estimate was reported on the page I could read). *What this changes here.* The slope of
ln(price) is this loop's beta net of what its own library feeds back, with compute per cycle held fixed, so no outside
growth of inputs is mixed in. A flat price is then feedback at least equal to difficulty; a rising price is difficulty
winning, at a rate the interval measures.

**9.3 Artificial life: why a growing library is not evidence.** Bedau and Packard (1992) defined evolutionary-activity
statistics to tell systems whose adaptive components keep appearing and persisting from systems that saturate; later work
classified long-run dynamics by whether the cumulative activity of new components keeps growing. Channon showed the Geb
system passes the test; Maley's analysis showed that unbounded activity is necessary but not sufficient for open-endedness
(components that appear and persist but add nothing are counted). *What this changes here.* The size of the library, or
the number of macros ever admitted, is not the deciding statistic and never was. The deciding statistics stay the price per
level and the no-library contrast (what the library bought). I add one exploratory, non-deciding statistic: the number
of macros admitted after cycle 20 that are used by at least three certified programs after they were admitted (an
evolutionary-activity count). It is computed after the fact from the saved runs.

**9.4 Program-search systems: what they report about compounding.** FunSearch (Nature 2023) couples a language model to an
exact evaluator and an island-based database of programs; it improves a single problem and reports no library. AlphaCode
(Science 2022): solve rate rises log-linearly with samples and with compute, that is, the price of each further point of
solve rate is exponential. AlphaProof (Nature 2025): AlphaZero-style reinforcement learning in Lean on a very large set of
auto-formalized problems, plus test-time reinforcement learning on variants of one hard problem, which is the system
making its own curriculum around the frontier; the compute per solved problem rises steeply with difficulty (the nature.com
page could not be fetched; read from the table page, the supplement, the press release and Google's research page).
DreamCoder (Philosophical Transactions of the Royal Society A 2023; PLDI 2021) builds a library of abstractions by
wake-sleep and reports a deepening hierarchy; its abstractions take parameters, mine do not (a macro is a fixed chunk).
Voyager (TMLR 2024) keeps an ever-growing library of executable skills with an automatic curriculum: 63 unique items in 160
prompting iterations, about 3.3 times the baselines. Its ablation (3 trials only) shows the library matters at depth,
not at the start: without it the early tiers took about as long (wooden 7 +/- 2 against 6 +/- 2 iterations), iron took
29 +/- 11 against 21 +/- 7, and diamond was never reached in 160 iterations (0 of 3 against 1 of 3). *What this changes
here.* The compounding contrast (library against no library) should be read at the final level, not at the start, and the
no-library arm should be the same search with the same policy (it is). A three-trial ablation is an anecdote; the
confirmation uses 20 seeds.

**9.5 A hypothesis about why the price rises, to be checked by the controls (mine, not from a source).** Take a world in
which a task at depth d is one of W(d) structurally different programs, with no shared prefix between depths. Any learner
that sees only exact-match feedback must, per task, pay on the order of the information needed to single out one of W(d)
programs, less whatever its policy has learnt about the distribution. When W(d) grows geometrically with depth (an iid
composition of P primitives has W = P^d) the price must rise geometrically for every learner, whatever it has stored. When
W is constant in d (the ladder: every depth-d task is a prefix of one of w fixed programs) a flat price is possible, and
what is needed to reach it is that the previous solution can be reused as one symbol. This predicts: the iid control cannot
climb (it sat at depth 3 to 4 in the pilot); price grows with the width w in the ladder; and the cut world's doubling every
three levels is mostly the world's own growth in W(d), not a defect of the library. It does not predict the observed numbers;
it says where a measured slope comes from. The width arms w = 1, 2, 4, 8 test the middle claim. The iid control tests
the first.

**9.6 What changed in the design because of this section** (all before the confirmation):
1. `--fit` (commit ec095e8) and the second axis of the report: class (FLAT, RISING, CAPPED, INCONCLUSIVE) crossed with
   fit verdict (BOUNDED, UNBOUNDED, UNDECIDED). The strongest sentences, in order: "FLAT and not BOUNDED over levels a to b in
   world W"; "RISING and UNBOUNDED (a decelerating curve with no ceiling inside the range)"; "BOUNDED: a wall in range".
2. The exploratory evolutionary-activity count above.
3. Two arms added on the ladder after the first runs stalled (section 10): macros of macros with prefix-closed search
   (`ladder-w1-hier-prefix`), and the same with macros up to 128 steps (`ladder-w1-hier-prefix-long`).
4. No change to L1 to L7 or to the section 7c statistics. These are additions; none replaces a registered statistic.

## 10. Results: the version-1 ladder pilot (exploratory; seeds 0-2, 40 cycles; 13 Dec, 08:50 to 09:25 UTC)

Run locally on the registered arms, plus the arms below, before the confirmation. Three seeds an arm: no claim rests on
this section. Depth numbers here are the version-1 labels, which overstate the true depth (section 11).

| arm | final level, seeds 0 / 1 / 2 | mean | macros (longest, steps) | evaluations (k) |
|---|---|---|---|---|
| ladder-w1 (plain loop) | 23 / 17 / 22 | 20.7 | 9, 3, 8 (12, 10, 12) | 318 / 513 / 421 |
| ladder-w1-nk (no library) | 4 / 4 / 4 | 4.0 | none | about 723 |
| iid-cond-topk (no structure) | 4 / 4 / 4 | 4.0 | none | 760 to 803 |
| ladder-w2 | 18 / 18 / 20 | 18.7 | 9 to 15 (12) | 366 / 468 / 385 |
| ladder-w1-prefix (prefix-closed search) | 23 / 17 / 18 | 19.3 | 10, 3, 5 (12, 10, 11) | 255 / 503 / 472 |
| **ladder-w1-hier (macros of macros)** | **30 / 36 / 35** | **33.7** | 12, 9, 11 (23, 21, 21) | 238 / 243 / 243 |
| ladder-w1-hier-prefix | 26 / 36 / 25 | 29.0 | 12, 10, 13 (19, 21, 28) | 179 / 230 / 344 |
| ladder-w1-hier-prefix-long (macros up to 128 steps) | 26 / 36 / not finished | | | identical to the line above on seeds 0 and 1 |

What the instrument says (`scripts/cost_per_level.py`, seeds 0 to 2):

- **The library is what climbs.** Without it the loop sits at depth 4 on the ladder and on the iid control alike, after 720
  to 800 thousand evaluations; with it, a ladder is climbed 4 to 5 levels per 5 cycles at 3 to 11 thousand evaluations a
  level. (The no-library arm and the iid arm are the same loop; the difference is only that one world has structure.)
- **The plain loop meets a wall.** Mean level by window: 4.0, 8.3, 12.3, 15.7, 19.0, 20.3, 20.7, 20.7. The price per level
  rises from about 10k to 1.6 million evaluations at the end (slope of ln price +0.306 per level, 95% interval [+0.188,
  +0.664], doubling every 2.3 levels; the later windows gain almost nothing, so that slope describes the stall as much as the
  cost). Class RISING. The price stayed within 3x of its second window only up to level 19.
- **The wall's mechanism (one seed read in detail, seed 1).** The certified depth-17 program is a 10-step macro followed by
  three primitives, 13 steps in all, and it appears in 12 certified programs. Flat mining admits a chunk of at most 12 steps
  (`macro_max_len`), search composes at most 4 symbols, and the chunk that would make the next macro is 13 steps long, so it
  can never be admitted: the run stalls with a library of three macros that are all prefixes of the same thing. Seeds
  0 and 2 stall at 23 and 22 for the same reason with 12-step macros.
- **Macros of macros remove it.** Mean level by window, 3 seeds: 4.0, 8.3, 12.3, 15.7, 20.7, 25.0, 30.0, 33.7; the price per
  level was 10.2, 9.3, 5.5, 9.7, 3.1, 6.7, 4.4, 10.8 thousand evaluations, never above 3x its second window's price. Slope
  of ln price -0.004 [-0.039, +0.015]: class FLAT by the section 4 rule. Paired against the plain loop: final level +13.0 [+7.0,
  +19.0], slope -0.310 [-0.702, -0.173]. The longest macro was 21 to 23 steps, so the 32-step cap of the hierarchy was not
  reached (which is why a 128-step variant gave identical numbers on seeds 0 and 1).
- **Prefix-closed search does nothing alone and nothing on top.** Without hierarchy: -1.3 levels against the plain loop
  [-4, 0]. On top of the hierarchy: -4.7 [-10, 0] against hierarchy alone (seed 2 stalled at 18 for twelve cycles and then
  climbed to 25 with a 28-step macro; the other two are 26 and 36). The line of section 7b ("-prefix ... lift the wall")
  is not supported.
- **Width costs levels.** `ladder-w2` (plain) ends at 18.7 against 20.7 for w1, slope +0.276 [+0.236, +0.402].
- **Bounded or unbounded (held-out fit, section 9.1).** Hierarchy: UNBOUNDED, but only after I widened the power-law family
  to include accelerating curves (p up to 2) because the first fit, with p at most 1, left the line best by 9% and the
  verdict UNDECIDED; the pilot's level against evaluations is convex (the price per level fell from about 10k to 3 to 5k as the
  library compounded, then rose again to 10.8k in the last window). With the wider family the power law cuts the held-out error by
  41% against the hyperbola, interval of the difference [+0.41, +3.37], 3 seeds. The plain loop and hierarchy-with-prefix: UNDECIDED. The
  family was changed after seeing this pilot (commit d7fd90e) and the confirmation uses the changed family.

**Two honesty problems found in this pilot (both fixed before any confirmation run).**
1. *The depth label overstated the depth.* Greedy deletion of single steps from a version-1 lineage, on 300 inputs, gave
   the shortest equivalent length found (an upper bound on the true minimum): label 6: 4 to 6; 10: 8 to 9; 17: 12 to 15; 24:
   13 to 19; 40: 23 to 29; 60: 32 to 44; 96: 43 to 63. So "level 34" in the table above is about level 21 to 25 in steps. The
   direction of every conclusion above survives (the comparisons are between arms in the same world), but no absolute depth
   in this section should be quoted. Version 2 of the world (section 11) removes it.
2. *A one-lineage ladder is incremental, not transferable, compounding.* In `ladder-w1` one solution serves every task of its
   depth, so reusing the previous solution is the whole of what is learnt. It shows that the loop can compound and where the
   cap is; it does not show transfer between different tasks, and it says nothing about worlds with branching structure. The
   width arms ask a part of that; the cut world, where macros of macros were already tested and did nothing (the 12 Dec
   hierarchy confirmation, +0.012 [-0.024, +0.051]), asks the rest.

## 11. Amendment (13 Dec, written 09:28 UTC, amended 10:27 UTC): ladder version 2, the arms and the predictions M1 to M11, written after the version-1 pilot and before any version-2 confirmation run (the amendment adds `iid-hier` and M11, after the first four version-2 pilot runs were read: plain 17, hierarchy 27, hierarchy-128 27, width-4 hierarchy 12, seed 0 each)

**What changed from section 7b/7c, and why.**
1. *World.* Version 2 keeps a lineage step only if deleting any one step of the extended chain, the new one included,
   changes the output on at least 2 of 60 inputs (and keeps the old 5-step window check and viability checks). Every prefix is
   checked when it is made, so a depth-d task is d steps none of which can be dropped. Checked on the committed code:
   greedy single-step reduction on 300 other inputs removes nothing from 8 lineages (grammar seeds 0, 1, 5, 100, 110, 119) at depths 30, 60, 96. A depth label
   now means a depth. L1 to L7 and section 7c are unchanged in their wording and are judged in this world; the pilot above
   makes me expect L1, L2 (plain arms) and L7's threshold to behave differently from when I wrote them, and that is reported
   as it comes, not re-registered.
2. *Arms (16; section 7c's 9 plus 7).* New: `iid-hier` (the negative control with macros of macros on), `ladder-w1-hier-prefix`, `ladder-w1-hier-long` (macros up to 128 steps; in this world a macro that
   reaches depth 32 has about 32 steps, so the 32-step cap binds just where runs get to), `ladder-w1-cap24` (the plain loop with flat macros up to 24 steps:
   does the wall move with the cap?), and `ladder-w2-hier`, `ladder-w4-hier`, `ladder-w8-hier` (what width costs once the wall is gone).
   `ladder-w1-hier-prefix-long` was dropped (identical to `-prefix` on two seeds).
3. *Instrument.* `--fit` (section 9.1) with the power law allowed to accelerate (p up to 2).
4. *Confirmation.* Tag `confirm2`, seeds 100 to 119 (fresh), 40 cycles, depth cap 96, 16 arms, window 5. The workflow's default
   arms and contrasts are updated to match (`.github/workflows/ladder.yml`).

**The headline claim, and the conditions under which I will make it** (all required; fixed now):
(a) `ladder-w1-hier` minus `ladder-w1-nk`: final level at least +15, interval above 0 (compounding comes from the library);
(b) `ladder-w1-hier` is class FLAT (slope interval's upper end at most +0.05, mean final level at least 12) and its mean final level is at least 25;
(c) its held-out fit is not BOUNDED;
(d) `iid-cond-topk` and `iid-hier` each end at a mean level of at most 5 and are not FLAT (the result needs structure in the world, whatever the mechanism).
If all four hold the sentence I will write is: "in a world whose tasks form a cumulative ladder, the loop with macros of macros kept the
price per level flat over levels 1 to N (slope [a, b]) in 20 seeds, with no ceiling inside the range and nothing comparable without the library
or without the structure." It will not say the loop is unbounded, and it will not be extended to worlds without a ladder. If any of (a) to (d) fails the headline is not made.

**Predictions** (probabilities are my belief now, before the version-2 pilot is read; judged on the confirmation):
| id | statement | P |
|---|---|---|
| M1 | `ladder-w1-hier` minus `ladder-w1` final level at least +6, interval above 0 | 80% |
| M2 | `ladder-w1-hier` class FLAT | 50% |
| M3 | (a) above | 90% |
| M4 | (b)'s second half: `ladder-w1-hier` mean final level at least 25 | 55% |
| M5 | `ladder-w1-cap24` minus `ladder-w1`: at least +3, interval above 0 (the wall moves with the cap) | 65% |
| M6 | `ladder-w4-hier` slope minus `ladder-w1-hier` slope above 0, interval above 0; and `ladder-w8-hier` final level below `ladder-w1-hier`'s with the interval below 0 | 60% |
| M7 | `ladder-w1-hier` fit verdict not BOUNDED / UNBOUNDED | 90% / 35% |
| M8 | `ladder-w1-hier-prefix` minus `ladder-w1-hier`: interval includes 0 or is below | 75% |
| M9 | `ladder-w1-hier-long` minus `ladder-w1-hier` at least +2, interval above 0 (the 32-step hierarchy cap binds) | 45% |
| M10 | `ladder-w2-hier`, `ladder-w4-hier`, `ladder-w8-hier` class FLAT | 40% / 25% / 10% |
| M11 | `iid-hier` mean final level at most 5 and not FLAT | 90% |

Contrasts reported (paired by seed): hier-w1 minus plain-w1; hier-w1 minus nk-w1; hier-w1 minus iid-hier; plain-w1 minus nk-w1; plain-w1 minus iid;
prefix-w1 minus plain-w1; cap24 minus plain-w1; hier-w1 minus cap24; hier-long minus hier; hier-prefix minus hier; w2, w4, w8 minus w1 (plain);
w2-hier, w4-hier, w8-hier minus w1-hier; w4 minus w4-nk; w4-hier minus w4-nk.

## 12. Results: the registered version-2 confirmation (`confirm2`: 20 fresh seeds, 100 to 119, 40 cycles, depth cap 96; read 13 Dec, 11:40 UTC)

GitHub run 49099311193, 16 arms, each in two seed halves; numbers from `scripts/cost_per_level.py --max-depth 96 --fit` on the
orphan branch `ladder-results` (`results/confirm2/report/`). Every comparison is paired by seed. This is the study section 11 registered,
so it is judged against section 11 as written, including where I was wrong.

| arm | final level (mean of 20) | class (section 4) | slope of ln price per level [95%] | held-out fit |
|---|---|---|---|---|
| ladder-w1-nk (no library) | 4.0 | stalled from cycle 6 | not defined | BOUNDED |
| iid-cond-topk and iid-hier (no structure) | 4.0 (identical records) | RISING (stall: see below) | +2.91 [+0.42, +5.12] | UNDECIDED |
| ladder-w1 (plain loop) | 15.35 | RISING | +0.456 [+0.379, +0.583] | BOUNDED |
| ladder-w1-prefix | 15.15 | RISING | +0.550 [+0.475, +0.662] | UNDECIDED |
| ladder-w1-cap24 (flat macros up to 24 steps) | 24.35 | RISING | +0.077 [+0.057, +0.105] | UNDECIDED |
| **ladder-w1-hier (macros of macros, 32 steps)** | **26.45** | **INCONCLUSIVE** | **+0.047 [+0.036, +0.065]** | UNDECIDED |
| ladder-w1-hier-long (macros of macros, 128 steps) | 27.05 | FLAT | +0.040 [+0.033, +0.047] | UNDECIDED |
| ladder-w1-hier-prefix | 22.50 | RISING | +0.114 [+0.077, +0.170] | UNDECIDED |
| ladder-w2 / ladder-w2-hier | 14.30 / 22.50 | RISING / RISING | +0.544 / +0.065 | BOUNDED / UNBOUNDED |
| ladder-w4 / ladder-w4-hier | 12.60 / 15.55 | RISING / INCONCLUSIVE | +0.264 / +0.079 | UNBOUNDED / UNBOUNDED |
| ladder-w8 / ladder-w8-hier | 8.35 / 8.85 | INCONCLUSIVE / INCONCLUSIVE | +0.116 / +0.129 | UNBOUNDED / UNBOUNDED |

Paired contrasts (final level, mean difference [95% interval]): `ladder-w1-hier` minus `ladder-w1-nk` **+22.45 [+21.10, +23.45]**;
minus `ladder-w1` +11.10 [+9.80, +12.15]; minus `ladder-w1-cap24` +2.10 [+0.45, +4.00]; `ladder-w1` minus `ladder-w1-nk` +11.35 [+10.70, +12.10];
`ladder-w1-cap24` minus `ladder-w1` +9.00 [+7.60, +10.20]; `ladder-w1-hier-long` minus `ladder-w1-hier` +0.60 [+0.00, +1.70];
`ladder-w1-hier-prefix` minus `ladder-w1-hier` -3.95 [-5.95, -2.00]; `ladder-w1-prefix` minus `ladder-w1` -0.20 [-1.00, +0.55];
width, plain loop: w2 -1.05 [-1.80, -0.30], w4 -2.75 [-3.65, -1.80], w8 -7.00 [-7.95, -6.05]; width, with hierarchy: w2 -3.95 [-5.55, -2.25],
w4 -10.90 [-12.10, -9.70], w8 -17.60 [-19.00, -16.05].

**The headline of section 11 is not made.** Condition (a) holds (+22.45, interval above 0). (c) holds (the fit says UNDECIDED, not BOUNDED).
(d) holds (both iid arms end at 4.0 and are not FLAT). **(b) fails**: `ladder-w1-hier` is INCONCLUSIVE, not FLAT. Its slope interval
is [+0.036, +0.065] and the rule asks for an upper end of at most +0.05; the mean final level (26.45) clears the 25 that (b) also asks for.
The rule was written before the run, and it says that if any of (a) to (d) fails the headline is not made. It is not made.

What the near miss does and does not mean. The price of a level in `ladder-w1-hier` went from about 8.7 thousand evaluations (cycles 1 to 5) to 21.8
thousand (cycles 36 to 40) and never left 3x of its second window's price, which is slow growth (it would double every 14.7 levels), over 22 levels.
That is not the same as flat and not the same as a wall. `ladder-w1-hier-long` (128-step macros) is FLAT by the rule (+0.040 [+0.033, +0.047]), but it was
not the headline arm and I am not allowed to pick the arm after seeing the result; it is reported here as exploratory, with M9 below (its edge over
`ladder-w1-hier` is +0.60 [+0.00, +1.70], under the +2 I predicted). One more caution on the rule itself: over levels 10 to 50 a price growing in proportion to the level has a slope of ln price
of +0.037 (FLAT territory), as its 1.5th power +0.056 and as its square +0.075 (RISING or INCONCLUSIVE). So FLAT
admits a price that grows linearly with the level, and the classes separate roughly exponential from slower growth, and no more.

**Section 7c (L1 to L7), judged as written: 3 of 7.** L1 false (`ladder-w1` ends at 15.35, not 20: the version-2 world is harder than the version-1 labels suggested,
as section 11 warned). L2 false (none of w1, w2, w4, w8 is FLAT: RISING, RISING, RISING, INCONCLUSIVE). L3 true (+11.35 [+10.70, +12.10]). L4 true (iid ends at 4.0,
not FLAT). L5 false (prefix-closed search: -0.20 [-1.00, +0.55]). L6 false (the slope of w8 minus the slope of w1 is -0.340 [-0.521, -0.203]: width did not
raise the slope; it lowered the level, -7.00, and the plain w1 arm's slope is high because it stalls). L7 true (`ladder-w1` leaves 3x of its second window at level 13.25).

**Section 11 (M1 to M11): 7 of 12 statements true** (M7 and M6 have two parts). M1 true (+11.10 [+9.80, +12.15], predicted at least +6). M2 false (INCONCLUSIVE; 50%).
M3 true (+22.45; 90%). M4 true (26.45; 55%). M5 true (+9.00 [+7.60, +10.20]: the plain loop's wall moves with the macro cap; 65%). M6 false (the hierarchy's slope at w4 minus w1
is +0.032 [-0.005, +0.066], interval includes 0, although `ladder-w8-hier` is below `ladder-w1-hier` by -17.60 [-19.00, -16.05]; 60%). M7: not BOUNDED true (UNDECIDED; 90%),
UNBOUNDED false (35%). M8 true (-3.95 [-5.95, -2.00]: prefix-closed search with hierarchy is worse, not better; 75%). M9 false (+0.60 [+0.00, +1.70]; 45%).
M10 false for all three (w2-hier RISING, w4-hier and w8-hier INCONCLUSIVE; 40/25/10%). M11 true (iid-hier ends at 4.0, not FLAT; 90%).

**Two things in the table need explaining so they are not over-read.**
1. *The iid arms are RISING with a slope of +2.9.* They creep from 3.1 to 4.0 and stop; the price per level rises about a hundredfold across less than one level, which the slope
   reports as +2.9, so the number describes the stall (the report flags it). `iid-hier` equals `iid-cond-topk` record for record: with no structure no macro of macros is ever mined.
   Both are what a negative control should be: no growth beyond 4.0.
2. *The fit verdict is nearly uninformative at 40 cycles.* For `ladder-w1-hier` the best unbounded law (log) beats the hyperbola by 18% on held-out error, with an interval of
   [-0.61, +1.12] levels; that is UNDECIDED. Where the verdict says UNBOUNDED (w2-hier, w4, w4-hier, w8, w8-hier) the arms are still climbing steadily at cycle 20, and a power law extrapolates the next 20 cycles
   better than a hyperbola does; that is a statement about the next 20 cycles, not about a ceiling.

**Reading.** In this world, with this loop: the library is what climbs (+11 levels plain, +22 with macros of macros, against no library); the plain loop's wall is a cap (12-step macros;
24 steps lifts it by 9 levels); macros of macros remove the cap and leave a slowly rising price over 26 levels; and width is expensive (each doubling of the number of lineages costs
about 4 to 7 final levels with the hierarchy on). Nothing here shows a price that stays flat past level 30. The next
section is about what happens past level 30, which this study could not see because every run stopped at 40 cycles.

## 13. The second wall: the library's own size (13 Dec, written 11:50 UTC; a one-seed diagnosis, a fix tried on that seed, two from-scratch pilots; none of it registered)

**What was seen.** The 160-cycle run of `ladder-w1-hier-long` (seed 0, ladder version 2) climbed at about 3 levels per 5 cycles and a flat 15 to 22
thousand evaluations a level to depth 51 (cycle 84), then made no progress for 31 cycles (depth 52 at cycle 115, 55 at cycle 160). The price of a level
over the last two 40-cycle blocks was about 135 thousand and 700 thousand evaluations. This is not the 12-step wall of section 10 (the macros there were
capped; these were not: the library held a 53-step macro) and it is beyond what confirm2 could see (40 cycles, level 26).

**Diagnosis (one seed; the live run was stopped at cycle 88 and probed; every number below is that one state).**
- The library held 27 macros. Their functional depths (the lineage step count each computes, on 12 inputs) were 4, 7, 9, 11, 12, 15, 18, 21, 24, 26, 29, 32, 35, 36, 37,
  38, 39, 40, 41, 43, 45, 46, 49, 50, 51, plus two side macros (9 and 12 steps) that are no prefix of the lineage. Past about 15 steps a macro's body carries two
  redundant steps (a 53-step body computes depth 51).
- In the last 60 certified programs 25 of the 27 macros appeared in none. Two (52 and 53 steps) appeared 13 and 47 times; the programs were 1 or 2 symbols long.
  The stall was not a lack of learning signal at the frontier: the loop was solving 11 to 13 of its 24 training tasks a cycle and re-certifying the same two macros.
- Eight fresh depth-52 tasks, budget 600 evaluations, 12 symbols tried per node: **0 of 8 with the whole library**; also 0 of 8 at budget 2,400, at 40 symbols a node,
  and with every symbol tried; 8 of 8 only at budget 6,000 with every symbol tried (4,336 evaluations on average). The same tasks with the library cut to its n largest macros:

| macros kept | 1 | 2 | 4 | 8 | 12 | 27 (all) | 0 |
|---|---|---|---|---|---|---|---|
| depth-52 tasks solved of 8 (budget 600) | 8 | 8 | 8 | 8 | 3 | 0 | 0 |
| mean evaluations | 35 | 53 | 58 | 170 | 581 (budget-bound) | 600 (budget-bound; also unsolved at 2,400) | 600 |

- The reading: a node's children are all the library's symbols, and best-first search tries cheaper paths first. The frontier task is the newest macro plus one
  new primitive; the new primitive is the one step the policy has never seen, so its path is the most expensive one, and every cheaper path through the other
  macros is expanded before it. The evaluations a frontier task needs therefore grow with the library at least as fast as the square (n expansions of about
  n + 23 applications each); the five points above (35, 53, 58, 170, then budget-bound) are consistent with that and I did not fit a law. This is the utility
  problem of speed-up learning (Minton, Artificial Intelligence 42, 1990, on PRODIGY: the cost of using learned macros, as they become numerous, can outweigh what
  they save; his system tracked each learned rule's utility and filtered out the inefficient or redundant ones, as a 1991 review of his book describes it).
- One consequence for every earlier result: the 12-step wall of section 10 hid this one, and a world where the learner needs few macros (a short ladder, the cut world)
  never reached it.

**The fix tried, in the same live process, from cycle 89 (exploratory; the window of 8 cycles was chosen after seeing the stall).** A macro that no certified
*training* program used for 8 cycles is retired: taken out of the library and out of the search (its body stays, so a program that names it still expands). At cycle 97
the library went from 27 macros to 1. Depth 52 was reached at cycle 98 and depth 96, the end of this world, at cycle 156: 45 levels in 59 cycles, 793 thousand
evaluations, **17.6 thousand evaluations a level**, the price of the first 50. Nothing else changed.

**What it costs: forgetting.** The library at the end held one macro (97 steps). Fresh tasks at 16 depths, 4 each, budget 600: depths 2 and 4 (solved by search alone)
and 96 (the macro itself) were solved; every depth between 6 and 94 was not: 12 of 64. The system climbs the ladder and leaves the rungs behind it. Prefix-closed search
does not repair it here (a library cut to its single largest macro, prefix search on, solved depths 25, 50, 51, 52 and not 10, 40, 53, because a macro body is a canonical
re-writing of the lineage and the states along it are not the lineage's own intermediate states).

**Two from-scratch pilots of the built-in switch (`ladder-w1-hier-retire`; seeds 0 and 1; 160 cycles; exploratory; run 11:22 to 11:42 UTC; code as committed with this section).**
Both climbed the whole 96-step world: depth 96 at cycle 133 (seed 0) and 137 (seed 1), after 1.56 and 1.54 million search evaluations (16.3 and 16.0 thousand a level).
Price per level in search evaluations, 5-cycle windows over the climb: between 6.6 and 24.8 thousand, drifting up slowly (slope of ln price +0.006 per level, doubling
every 110 levels; two seeds, so the bootstrap interval is not meaningful); never above 3x its second window's price. Counting the admission tests as well (below): +0.008;
counting primitive steps: +0.022 (a program of d steps costs d primitive steps to run once, so this price must grow with the level; it grows about in proportion to it).
Retention, audited every 10 cycles on fresh tasks at 16 depths spread over 1 to the current level, 2 tasks each: 1.00 at cycle 10, 0.83 and 0.79 at cycle 20, 0.44 and 0.56 at
cycle 40, about 0.2 from cycle 100 to 130, and **0.12 at the end on both seeds (depth 1 and depth 96 solved, the 14 depths between them not)**. The library held 1 and 2 macros at the end;
44 and 45 macros had been retired by the end of the climb (46 and 49 by cycle 160). Two seeds, one setting of the retirement window.

**Where the compute goes (a finding about the instrument).** The registered price counts the search evaluations of the learning loop. The admission tests, which decide
whether a mined macro enters the library, are not in that count, and they cost 5.7 and 5.8 times as much as the search over the same climb (8.9 million against 1.56 million).
So the registered price understates what a level costs. From now on every report prints three prices: search evaluations (the registered one), search plus admission
(`--compute total`), and primitive steps applied (`--compute steps`). The headline below is stated for the registered measure and must also be stated for `total`.

**What this section does and does not show.** It shows that a loop whose price per level rises without bound at depth 51 can be made to climb a 96-step ladder at a roughly
constant price per level by removing macros that stopped earning their place in the library. It does not show the price stays flat beyond 96 (the world ends there), it does
not show the fix works on another seed or setting (one seed diagnosed, two seeds run), and it shows a cost the headline cannot hide: what was learned at the lower rungs is
not kept. It does not show unbounded improvement; "unbounded" cannot be shown by any finite run.

## 14. Registration of `confirm3`: use-based retirement, 20 fresh seeds, 100 cycles (written 11:53 UTC, before any confirm3 job has started)

**Order of events, so the predictions can be weighed.** (1) The retirement rule and its window of 8 cycles were derived from the stall of one seed (seed 0, local;
section 13). (2) Two from-scratch pilots of the built-in switch (seeds 0 and 1, `ladder-w1-hier-retire`, 160 cycles) were run and read before this section was written; their
results are in section 13 and are why several probabilities below are high. (3) The instrument gained `--compute` (search / total / steps) and the retention audit after
the confirm2 run began; confirm2 itself was read at 11:36 UTC (section 12) and its headline was not made. (4) Seeds 100 to 119: no arm with retirement has run on them. The arms
without retirement ran on them in confirm2; the `-audit` controls below are the same loop with the audit switched on, and one check was made before dispatch: `ladder-w1-hier-audit`
on seed 100, 40 cycles, local, reproduces the stored confirm2 run of `ladder-w1-hier-long` on seed 100 exactly (levels, evaluations, library sizes, every per-cycle record that
the audit does not add). The audit is observational.

**The study.** GitHub workflow `ladder`, tag `confirm3`, seeds 100 to 119 (20 per arm), 100 cycles, window 5, depth cap 96, `scripts/cost_per_level.py --max-depth 96 --fit`, every
comparison paired by seed. The cycle count is chosen so that runs do not reach the world's end (the pilots were at 70 and 71 at cycle 100): windows after the cap are floor-dominated
and would make the class CAPPED. Nine arms. The pairs that carry the headline differ in exactly one setting, which `tests/test_retire.py` checks on the full configurations: `-retire` against `-audit` (retirement), `-retire4` and
`-retire16` against `-audit` (the window), `ladder-w4-hier-retire` against `ladder-w4-hier-audit`; `-audit` against confirm2's `-hier-long` and `ladder-w1-nk` (the audit).

| arm | what it is |
|---|---|
| `ladder-w1-hier-retire` | the retirement arm: macros of macros (128 steps), a macro unused by certified training programs for more than 8 cycles is retired |
| `ladder-w1-hier-audit` | its control: identical, no retirement (equal to confirm2's `ladder-w1-hier-long`, audit on) |
| `ladder-w1-hier-retire4`, `ladder-w1-hier-retire16` | window of 4 and of 16 cycles (half and double; no other values were tried) |
| `ladder-w1-retire` | retirement without macros of macros (flat macros, 12 steps) |
| `ladder-w4-hier-retire`, `ladder-w4-hier-audit` | four lineages, with and without retirement |
| `iid-hier-retire` | negative control: random programs, nothing to reuse, retirement on |
| `ladder-w1-nk-audit` | negative control: no library |

All arms audit every 10 cycles: fresh tasks at 16 depths spread over 1 to the current level, 2 tasks each, solved by the deployed system at budget 600; the audit's evaluations are not charged.
Reports are printed in three units: search evaluations (the registered price), search plus admission tests (`total`), primitive steps applied (`steps`).

**The headline claim, and the conditions under which I will make it** (all required; fixed now):
(a') `ladder-w1-hier-retire` minus `ladder-w1-hier-audit`: final level at least +10, interval above 0 (retirement is what removes the stall);
(b') `ladder-w1-hier-retire` is class FLAT in search evaluations (slope interval's upper end at most +0.05, mean final level at least 12) and its mean final level is at least 60;
(c') its held-out fit is not BOUNDED;
(d') `iid-hier-retire` and `ladder-w1-nk-audit` each end at a mean level of at most 5 and are not FLAT (the result needs structure in the world and a library).
The retention audit is reported whatever it shows; it is not a condition on a value. If (a') to (d') hold the sentence I will write is: "in a 96-step cumulative ladder, the loop with macros of
macros and use-based retirement of macros kept the price per level flat in search evaluations over levels 1 to N (slope [a, b]; counting admission tests [c, d]) in 20 seeds, where the
same loop without retirement stalled at mean level M; it did so by discarding the lower rungs, and at the end it solved only F of the fresh tasks over the levels it had climbed." If the
class under `total` is not FLAT the sentence says "flat in search evaluations, rising when the admission tests are counted". It will not say the loop is unbounded (the world ends at 96 and
the price is for one chain-shaped world), it will not be extended to worlds without a ladder, and it will not omit the retention number. If any of (a') to (d') fails the headline is not made, and I
will not re-run an arm to rescue it; a different design gets a new registration and fresh seeds (120 onward).

**Predictions** (my probabilities now; judged on the confirmation):

| id | statement | P |
|---|---|---|
| R1 | (a'): retire minus hier-audit final level at least +10, interval above 0 | 88% |
| R2 | (b'): retire class FLAT in search evaluations / its mean final level at least 60 | 80% / 90% |
| R3 | (c'): retire's held-out fit is not BOUNDED | 93% |
| R4 | (d'): `iid-hier-retire` and `ladder-w1-nk-audit` each at most 5 and not FLAT | 88% |
| R5 | retire's last audit solves less than half of the audited tasks / the hier-audit control's shallower-half retention exceeds retire's by at least 0.2 | 97% / 80% |
| R6 | `ladder-w1-retire` (no macros of macros) ends at most 25 / `ladder-w1-hier-retire` minus `ladder-w1-retire` at least +20, interval above 0 | 80% / 95% |
| R7 | `ladder-w1-hier-retire4` and `-retire16` each end within 8 levels of `ladder-w1-hier-retire` | 60% |
| R8 | `ladder-w4-hier-retire` minus `ladder-w4-hier-audit` at least +5, interval above 0 | 60% |
| R9 | at cycle 100 the hier-audit control holds on average at least 20 macros and the retire arm at most 8 | 75% |
| R10 | retire's class under `total` is FLAT / under `steps` is FLAT | 70% / 80% |

**Forking paths, disclosed.** The retirement rule and R = 8 were chosen after seeing one stall; R = 4 and R = 16 were set at half and double and nothing else was tried; the two pilots were read
before the probabilities above were written; the audit's shape (16 depths, 2 tasks, every 10 cycles) was fixed before the pilots and has not been changed; the instrument's `total` and `steps`
units were added after confirm2 started, and the registered price stays the search evaluations of section 4. The world is version 2 (`ladder_len` defaults to 96, so nothing about the world changed).
The policy of the study is unchanged from section 11: every contrast is paired, every interval is a bootstrap over seeds, and every failure is reported.

## 15. Keeping every rung: finishing a routine with one step (13 Dec, written 12:50 UTC; two design iterations on the same two seeds, 0 and 1; exploratory, not registered)

**Why.** Retirement (section 13) keeps the price flat by forgetting: at the end of the two retirement pilots the library solved 0.12 of the audited tasks (0.34 averaged over the audits). Section 13's
diagnosis says the cost is not the library's size as such but what the search does with it: the child of a macro waits behind every cheaper node, so a task one step past a routine costs about n squared
evaluations in a library of n macros (35, 53, 58 and 170 evaluations for 1, 2, 4 and 8 macros). In this world the next level is "the newest routine plus one primitive". If that one step can be found without
queuing, a library of n macros costs about n to scan and nothing has to be thrown away.

**The mechanism** (`search_finish`; `conditioned.TopKSearch._finish`; off unless asked for). When the search applies a macro to the task's inputs at the root, it also asks whether some single primitive takes the
result to the goal. The 23 primitives are tried on the first example only and charged as 23 single-example applications, that is 23 / 4 rounded = **6 evaluations a macro** (an evaluation applies one symbol to all 4 examples), and a
primitive that survives on the first example is applied to all of them (one evaluation each, as always). A library of n macros costs about 7 n evaluations to scan at the root; nothing is free, the instrument counts
every evaluation. Nothing else in the search changes. It is a stronger search, and it is a search that knows the shape of this world (a level is the previous level plus one step): in a world whose levels add two or more
steps it would find nothing the old search does not. Section 12's rule applies: a change in the search is a different arm family, and these arms are never compared with the confirm2 or confirm3 arms without saying so.

**Iteration 1: `ladder-w1-hier-finish` (library cap 64, oldest first; seeds 0 and 1, 160 cycles).** The price (search evaluations a level, windows of five cycles, mean of the two seeds) was 5 to 17 thousand up to level 50,
31 thousand at level 59 and 29 thousand at level 67, and then the climb crawled: levels at cycles 100 / 140 / 160 were 68 / 71 / 71 and 66 / 70 / 70, and the window at level 70 cost 107 thousand a level. Both runs ended with
exactly 64 macros, which is `library_max`, the library's own cap (when it is full it evicts the least used macro). Everything learnt was kept: the audits solved 0.95 and 0.97 of the fresh tasks on average (worst audit 0.88
and 0.94; the last audit 1.00 on both). By the registered rule of section 4 the class is RISING (+0.081 per level, doubling every 8.6 levels; 9 of the 31 later windows gained under 0.05 levels), because of the crawl.
Search evaluations 2.24 and 2.12 million; admission tests 4.4 and 4.2 times that.

**Iteration 2: `ladder-w1-hier-finish-new` (same seeds, 160 cycles).** Two changes at once, both made after seeing the crawl at 64 macros: `library_max` 256, and `search_newest_first` (the macros the policy has no data on,
which is most of them, are applied newest first). The order is justified by the arithmetic of the lump, not by the crawl: a root scan of n macros costs about 7 n evaluations, which passes the budget of 600 at about 85
macros, and beyond that an oldest-first scan runs out of budget before it reaches the newest routine, the one a frontier task extends. The two changes were not separated on these seeds: the cap alone may have caused the
crawl at 64 macros (below 85 macros the order should not matter). `ladder-w1-hier-finish256`, in the study registered in section 16, separates them.
Result: levels at cycles 100 / 140 / 160 were 70 / 88 / 96 and 62 / 82 / 92; the library kept 93 and 87 macros; search evaluations 1.75 and 1.81 million, admission tests 4.5 times that; **the last audit solved 1.00 of the
fresh tasks on both seeds** (mean over the audits 0.98 and 0.98; worst audit 0.88 and 0.94). Price: 5 to 19 thousand a level over the windows at levels 8 to 52 and 19 to 52 thousand over the windows at levels 53 to 94;
the medians are 12.8 and 26.4 thousand, **a factor of 2.1**. The registered rule gives FLAT, slope +0.016 per level (price doubling every 42 levels; the interval [+0.014, +0.019] is a bootstrap over two seeds and means
nothing). In the two other units of section 13: with the admission tests counted the slope is +0.013 and the medians differ by a factor of 1.5; in primitive steps the slope is +0.042 and the medians differ by a factor of 6.0
(a program of depth d costs d steps to run, so the cost in steps has to rise with depth).

**Retirement on the same two seeds** (section 13): levels at cycles 100 / 140 were 71 / 96 and 70 / 96; the library ended with 1 and 2 macros; the last audit solved 0.12 on both (mean 0.34); window prices were 7 to 20 thousand
at levels 8 to 52 and 14 to 23 thousand at levels 53 to 94 (medians 13.6 and 19.0 thousand, a factor of 1.4). So the two ways of keeping the price down trade differently. Retirement is faster (depth 96 at cycles 133 and 137;
the finishing arm was 8 and 14 levels short of the end at cycle 140) and flatter (1.4 against 2.1), and keeps almost nothing; finishing keeps everything, is slower, and its price over the top of the climb is about twice its price
over the middle. An arm that combines the two (`ladder-w1-hier-finish-retire`) exists and has not been run.

**What this does and does not show.** Two seeds, two design iterations made on them (the cap and the order were found by looking), one world. It shows that in this world the price per level over 90 levels and the retention of
what was learnt were not a trade that had to be made: a library of about 90 macros, scanned at about 7 evaluations a macro, kept the price within a factor of about 2 of its early value and solved every audited task at the last audit.
It does not show that the price stays flat past depth 96, that the lookup survives a world whose levels are not one step apart, that a library of several hundred macros fits in a budget of 600 evaluations (7 n reaches 600 at about 85
macros, so the order of the scan is what keeps the frontier cheap), or anything about unbounded improvement. The next section registers the test on fresh seeds.

## 16. Registration of `confirm4`: finishing a routine with one step, 20 fresh seeds (120 to 139), 140 cycles (written 12:50 UTC, before any confirm4 job has started)

**Order of events.** Section 15's two design iterations were made on seeds 0 and 1 and read before this section was written; the finishing arms have not run on any other seed. `confirm3` (section 14) was dispatched at
11:53 UTC and had not finished when this was written: nothing from it has been read, nothing below depends on it, and its retirement arm is repeated here on the new seeds. Seeds 120 to 139 are fresh for every arm, the controls
included; they build 96-step ladders (checked before dispatch, for both generator offsets). The code is the code of the commit this section is in, and the whole suite passes on it.

**The study.** Workflow `ladder`, tag `confirm4`, seeds 120 to 139, **140 cycles** (the pilots were at 88 and 82 at cycle 140, so most runs should not reach the world's end; one of the two did at 160), window 5, depth cap 96,
`--max-depth 96 --fit`, every comparison paired by seed. Eight arms:

| arm | what it is |
|---|---|
| `ladder-w1-hier-finish-new` | the finishing arm: macros of macros (128 steps), library cap 256, a macro's child is also tried against every primitive (6 evaluations a macro, charged), macros without policy data applied newest first; no retirement |
| `ladder-w1-hier-audit256` | its control: the same without the finishing step and without the order (library cap 256, audit on) |
| `ladder-w1-hier-finish256` | finishing with the cap lifted and the old order (oldest first): separates the step from the order |
| `ladder-w1-hier-audit` | confirm3's control (library cap 64), repeated: the cap should never bind in it |
| `ladder-w1-hier-retire` | confirm3's retirement arm, repeated on the new seeds |
| `ladder-w4-hier-finish-new`, `ladder-w4-hier-audit256` | four lineages, with and without the finishing step (and its order) |
| `iid-hier-finish-new` | negative control: random programs, nothing to reuse |

The headline pair (`finish-new` against `audit256`) differs in two settings that belong together, the finishing step and the order in which the library is scanned; the arm `finish256` makes each of the two a pair on its own
(`finish256` minus `audit256` is the step alone, `finish-new` minus `finish256` the order alone), and `tests/test_finish.py` checks every one of these differences on the full configurations. All arms audit every 10 cycles as in
section 14 (16 depths, 2 fresh tasks each, budget 600, not charged). The report prints, for each pair, the paired difference of what the last audit solved with a bootstrap interval (added to the instrument in this commit, with a
test, before any confirm4 job; it has its own random stream, so no earlier interval moves). Reports in the three units of section 14; search evaluations is the registered price.

**The headline claim, and the conditions under which I will make it** (all required; fixed now):
(a'') `ladder-w1-hier-finish-new` minus `ladder-w1-hier-audit256`: final level at least +20, interval above 0;
(b'') `ladder-w1-hier-finish-new` is class FLAT in search evaluations (slope interval's upper end at most +0.05, mean final level at least 12) and its mean final level is at least 75;
(c'') its held-out fit is not BOUNDED;
(d'') its last audit solves at least 0.9 of the audited tasks (the mean over seeds);
(e'') `iid-hier-finish-new` ends at a mean level of at most 5 and is not FLAT.
If all five hold, the sentence I will write is: "in a 96-step cumulative ladder, the loop with macros of macros, a library that is never pruned and a charged one-step finishing lookup kept the price per level in search
evaluations flat by the section 4 rule (slope [a, b]) over levels 1 to N in 20 seeds, while solving F of the fresh tasks at every depth it had passed; the same loop without the lookup reached mean level M, and retirement of unused
macros kept the price flat by keeping only G of what it had learnt. The price per level over the top third of the climb was X times the price over the middle third (and Y times counting the admission tests)." The sentence will
add that the rule's upper bound of +0.05 also passes a price that grows linearly with the level (section 12), that the lookup assumes each level is the previous one plus one step, and that nothing is shown about unbounded
improvement (the world ends at 96, and one world is one world). If any of (a'') to (e'') fails the headline is not made and I will not re-run an arm to rescue it.

**Predictions** (my probabilities now; judged on the confirmation, failures reported):

| id | statement | P |
|---|---|---|
| F1 | (a''): `finish-new` minus `audit256`, final level at least +20, interval above 0 | 90% |
| F2 | (b''): `finish-new` class FLAT in search evaluations / its mean final level at least 75 | 70% / 80% |
| F3 | (c''): `finish-new`'s held-out fit is not BOUNDED | 90% |
| F4 | (d''): `finish-new`'s last audit solves at least 0.9 | 90% |
| F5 | `finish-new` minus `retire`, last audit: at least +0.5, interval above 0 | 95% |
| F6 | `finish-new` minus `retire`, final level: interval below 0 (retirement is faster at 140 cycles) | 85% |
| F7 | `finish-new`'s median price over windows at levels above 52 is between 1.5 and 6 times its median over windows at levels 8 to 52 | 75% |
| F8 | `finish-new` minus `finish256`, final level at least +5, interval above 0 (the newest-first order is needed once the library passes about 85 macros) | 55% |
| F9 | (e''): `iid-hier-finish-new` at most 5 and not FLAT | 90% |
| F10 | `ladder-w4-hier-finish-new` minus `ladder-w4-hier-audit256`, final level at least +5, interval above 0 | 70% |
| F11 | the cap never binds in the control: `ladder-w1-hier-audit` and `ladder-w1-hier-audit256` end within 1 level of each other, and the library of `ladder-w1-hier-audit` holds fewer than 64 macros at the end | 85% |
| F12 | `retire` minus `ladder-w1-hier-audit`, final level at least +10, interval above 0 (section 14's R1, on new seeds) | 90% |
| F13 | `finish-new`'s class under the `total` unit is FLAT | 70% |

**Forking paths, disclosed.** The finishing step, its charge (6 evaluations a macro: 23 primitives on one example of four), the library cap of 256 and the newest-first order were chosen on seeds 0 and 1 in two iterations, the
second after seeing the first crawl at 64 macros, and the two changes of the second iteration were made together (hence `finish256`); `cycles` = 140 was chosen after seeing the pilots' levels at cycle 140; the order of the macros
without policy data (newest first) was not compared with any order but oldest first; the library cap was tried at 64 and 256 and nothing else; no retirement window was tried with the finishing step (`ladder-w1-hier-finish-retire`
exists and is not in this study); the control for the four-lineage world is the one with the cap of 256 (`ladder-w4-hier-audit256`), chosen over confirm3's cap-64 control so that the pair differs only in the lookup and its order.
The headline's thresholds (+20, 75, 0.9) were set with the pilots' numbers in view. The world is unchanged from section 14. If confirm3 finishes before confirm4 does, I will read it; nothing registered here changes with it.

## 16b. The reading rules as code (13 Dec, 13:05 UTC; before confirm3 or confirm4 was read)

`scripts/judge_ladder.py` states every condition and prediction of sections 14 and 16 as a line of code and prints TRUE, FALSE or MISSING with the numbers behind it; it was committed before either study
was read, and is tested on made-up reports (`tests/test_judge_ladder.py`). Where the registration's words left a choice the code makes it as follows, so the choice is on record before the data: F7 compares
the median price of the windows at levels above 52 with that of the windows at levels 8 to 52 (the first window skipped, as in the registered slope) and also prints the ratio with the top windows cut at level 94;
F11 is TRUE when the two controls end within 1 level of each other and the cap-64 control holds fewer than 64 macros on average at the end (the maximum over seeds is printed beside it); R7 uses the paired difference
of the mean final levels; R9 uses the mean library size at the end of cycle 100; a statement whose data are missing is MISSING, never TRUE, and a missing headline condition means the headline is not made.

## 17. Results: the registered retirement confirmation (`confirm3`: 20 fresh seeds, 100 to 119, 100 cycles, depth cap 96; run 49106258662, read 13 Dec, 13:52 UTC with `scripts/judge_ladder.py`)

**The headline of section 14 is made: all four conditions hold.** (a') `ladder-w1-hier-retire` minus `ladder-w1-hier-audit`, final level **+16.75 [+14.35, +19.20]**; (b') the retirement arm is class FLAT in search
evaluations, slope **+0.007 [+0.006, +0.008]** per level (the price doubles every 101 levels), mean final level **73.7** (per seed 66 to 81; no run reached the cap of 96); (c') its held-out fit is UNBOUNDED, not BOUNDED
(a power law predicts the second half of the cycles better than the saturating hyperbola: +84% RMSE, interval of the difference [+3.52, +9.17]); (d') the negative controls end at mean level 4.0 (`iid-hier-retire`, class RISING)
and 4.0 (`ladder-w1-nk-audit`, class INCONCLUSIVE). The registered sentence, with one word changed (below):

> In a 96-step cumulative ladder, the loop with macros of macros and use-based retirement of macros kept the price per level flat in search evaluations over levels 1 to 73.7 (slope +0.007 [+0.006, +0.008]; counting the
> admission tests +0.010 [+0.008, +0.013]) in 20 seeds, where the same loop without retirement **reached** 56.9; it did so by discarding the lower rungs, and at the end it solved only 0.20 of the fresh tasks over the levels it had climbed.

The registered text said the control "stalled at mean level M". It did not stall on average: it reached 56.9 (per seed 47 to 67) and is itself class FLAT by the section 4 rule (slope +0.029 [+0.025, +0.034], the
price doubling every 24 levels), because that rule passes any slope up to +0.05. What retirement changed is how fast the price rises: the windowed price (search evaluations a level) went from 10.4 thousand at level 7.5 to
**18.3 thousand at level 73.7** with retirement (median over the windows above level 52 divided by the median over the windows at levels 8 to 52: 1.12) and from 10.4 thousand to **49.0 thousand at level 56.9** without it
(ratio 1.97); in primitive steps the control's class is RISING (+0.065 [+0.061, +0.071]) and the retirement arm's FLAT (+0.026 [+0.024, +0.028]). The registered top-third over middle-third ratio of the price is 1.08 (search)
and 1.02 (counting the admission tests). Retirement is what makes the climb flat; it is not what makes it climb: the library effect, `ladder-w1-hier-audit` minus `ladder-w1-nk-audit`, is +52.90 [+51.15, +54.75] levels. Window sensitivity (exploratory, on the stored data): windows of 3 and of 10 cycles instead of 5 give the same classes and nearly the same slopes
(retirement +0.006 [+0.005, +0.007] and +0.006 [+0.004, +0.008]; control +0.027 [+0.024, +0.032] and +0.030 [+0.025, +0.036]).

**Everything else the registration asked for** (`scripts/judge_ladder.py` reads each line; all fourteen statements are true, and the probabilities I gave them add up to 11.4, so I expected about eleven):

| id | statement | observed | |
|---|---|---|---|
| R1 | (a') retire minus hier-audit at least +10, interval above 0 | +16.75 [+14.35, +19.20] | true |
| R2 | (b') class FLAT / mean final at least 60 | FLAT / 73.7 | true / true |
| R3 | (c') fit not BOUNDED | UNBOUNDED (power) | true |
| R4 | (d') both negative controls at most 5 and not FLAT | 4.0 RISING; 4.0 INCONCLUSIVE | true |
| R5 | retire's last audit under 0.5 / control's shallower-half retention higher by at least 0.2 | 0.20 / 0.92 against 0.12 (+0.80) | true / true |
| R6 | no macros of macros (`ladder-w1-retire`) at most 25 / hier-retire minus it at least +20 | 16.1 (RISING, slope +0.705) / +57.55 [+54.90, +59.65] | true / true |
| R7 | window 4 and 16 each within 8 levels of window 8 | +1.40 [-1.10, +3.35]; -6.25 [-7.80, -4.60] | true |
| R8 | four lineages, retire minus audit at least +5, interval above 0 | +8.65 [+4.95, +12.50] | true |
| R9 | control holds at least 20 macros at cycle 100, retire at most 8 | 30.3 (never above 39: the cap of 64 never bound); 4.4 | true |
| R10 | retire's class under `total` / under `steps` is FLAT | FLAT (+0.010 [+0.008, +0.013]) / FLAT (+0.026 [+0.024, +0.028]) | true / true |

**The rest of the table.** Final levels: `ladder-w1-hier-retire` 73.7, `-retire4` 75.0, `-retire16` 67.4, `ladder-w1-hier-audit` 56.9, `ladder-w4-hier-retire` 33.0 (INCONCLUSIVE, +0.038 [+0.019, +0.068]), `ladder-w4-hier-audit` 24.3
(RISING, +0.114 [+0.096, +0.143]), `ladder-w1-retire` 16.1, `iid-hier-retire` 4.0, `ladder-w1-nk-audit` 4.0. Four lineages cost 40.70 [36.65, 44.80] levels against one (`ladder-w4-hier-retire` minus `ladder-w1-hier-retire`):
width is still expensive, and retirement helps there too but does not remove the cost. Retention at the last audit: control 0.92, `-retire` 0.20 (shallower half 0.12, deeper half 0.27), `-retire4` 0.17, `-retire16` 0.27,
`ladder-w1-retire` 0.51, `ladder-w4-hier-audit` 0.72, `ladder-w4-hier-retire` 0.39, `iid-hier-retire` 0.80, `ladder-w1-nk-audit` 1.00 (a library of nothing solves the 4 levels it ever reached). The library of the retirement arm
held 4.4 macros at the end (peak 8.0 on average; 30.7 macros retired over the run); the control's held 30.3. The admission tests cost 5.8 times the search evaluations in the retirement arm and 5.1 times in the control (`total`
over `search`: 6.82 and 6.05); the primitive steps run were 3.4 and 4.5 times the search evaluations.

**What this shows and does not show.** In this ladder, and for 20 seeds at 100 cycles, the loop with macros of macros and use-based retirement bought levels at a price that rose by a factor of 1.8 between level 7.5 and
level 73.7, against a factor of 4.7 between level 7.5 and level 56.9 without retirement, and ended 16.75 levels higher; it did so by keeping a library of about four routines and solving 0.20 of what it had once learnt
(depths 1 to the current level, fresh tasks). It clears the headline rule of section 14. It is not a result about unbounded improvement: the world ends at 96 and one world is one world;
the rule's upper bound of +0.05 per level admits a price growing linearly with the level (section 12), and the observed upper end, +0.008, is far below it but is an interval over 20 seeds of one generator; the fit's extrapolations
(124 levels at twice the compute, 416 at ten times) are the extrapolations of a power law, not measurements, and a world with 96 steps cannot test them; the retention (0.20) is the price of the flat price. Whether the
price can stay flat without forgetting is what section 16 asks.

## 18. Past the old end: the finishing arm in a 160-step world (13 Dec, written 13:53 UTC; two seeds, exploratory, not registered; run locally while confirm3 and confirm4 ran)

**What was run.** `ladder160-w1-hier-finish-new`: the arm of section 16's headline (`ladder-w1-hier-finish-new`) with `ladder_len` 160, `hier_max_steps` 320 and `max_depth` 160 (`tests/test_finish.py` checks that these three
are the only differences), seeds 1 and 2 (of the seeds that build 160-step ladders), 320 cycles, audit every 10 cycles. The point is to look past the 96 steps at which every earlier run was stopped by the world.

**Result.** Both runs reached depth 160, the end of the world, at cycles 307 and 312. Levels at cycles 100 / 200 / 300: 61 / 106 / 156 and 68 / 107 / 154. The library kept 155 and 161 macros. Search evaluations 4.21 and 4.74 million;
the admission tests cost 3.8 and 3.4 times that. The price per level (search evaluations, windows of 5 cycles, both seeds together): medians **16.5 thousand over the windows at levels 8 to 52, 25.8 thousand at 53 to 94 and
36.7 thousand at 95 to 150**, close to a straight line in the level (12.8 + 0.22 per level, in thousands of evaluations, fitted to the 59 windows with gains), so the price rose by a factor of 2.2 over the climb and the compute for the
whole climb grew with about the square of the depth reached. The slope of ln(price) on the level is +0.011 per level (price doubling every 64 levels; the interval [+0.008, +0.014] is a bootstrap over two seeds and means
nothing); the registered class would read CAPPED, because both runs ended at the cap.

**What was kept, and where it stops.** The audit (16 fresh tasks per audit over depths 1 to the current level, budget 600) solved 0.95 and 0.94 of the tasks on average over the audits and **1.00 at nearly every audit until
the library passed about 110 to 130 macros (cycles 220 to 250)**; after that the shallow depths began to fail (depths 12 to 54 in the last audit), and the last audit solved **0.78 and 0.62** of the fresh tasks (averaged over
the two runs, the shallower half 0.47 and the deeper half 0.94). A scan of the whole library at the root costs about 7 evaluations a macro, 1,100 for 155 macros against a budget of 600 for the task, so a limit of this
kind is what I would expect, but the onset was later than that arithmetic gives and I did not test the cause. It means that the finishing arm's retention of about 1.00 in the 96-step world (section 15 and the registered
test) does not carry over unchanged to a library of 155 macros under the same per-task budget: from about 140 macros on it forgets, not by throwing anything away but by no longer being able to find it in time.

**What this does and does not show.** Two seeds, one world (now 160 steps), no control run at this length, and the arm's design was fixed on the 96-step pilots, not on these runs. It shows that the loop with the finishing
lookup went past the old end of the world at a price that rose about 2.2-fold over 150 levels, and that its retention is complete only while the library is small enough for the budget. It does not show that the price stays
flat past 160 (it was rising roughly linearly), or anything about unbounded improvement; the budget limit above is the first thing a longer ladder would run into.

## 19. Results: the registered finishing confirmation (`confirm4`: 20 fresh seeds, 120 to 139, 140 cycles, depth cap 96; run 49112559494, read 14 Dec with `scripts/judge_ladder.py`)

**Verdict: the headline is MADE.** All five conditions of section 16 hold. Of the 13 predictions, 11 held and two failed (F6, F8). The judge's
output, verbatim (`python scripts/judge_ladder.py results/confirm4 --study confirm4 --seeds 120 139`, on the report the workflow committed to
`ladder-results`):

```
F1    TRUE    (a'') finish-new minus audit256 final level +22.20 [+17.90, +26.50]; needs >= +20 and interval above 0
F2a   TRUE    (b'') finish-new class in search evaluations: FLAT (slope +0.018 [+0.015, +0.021])
F2b   TRUE    finish-new mean final level 84.7; needs >= 75
F3    TRUE    (c'') finish-new held-out fit: UNBOUNDED
F4    TRUE    (d'') finish-new last audit solves 0.97; needs >= 0.9
F5    TRUE    finish-new minus retire, last audit +0.81 [+0.77, +0.84]; needs >= +0.5 and interval above 0
F6    FALSE   finish-new minus retire final level -5.10 [-10.45, +2.15]; needs the interval below 0
F7    TRUE    finish-new median price, windows above level 52 over windows at 8 to 52: 1.69 (windows up to 94 only: 1.69); needs 1.5 to 6
F8    FALSE   finish-new minus finish256 +2.45 [-0.35, +6.55]; needs >= +5 and interval above 0
F9    TRUE    (e'') iid-hier-finish-new final 4.0, class RISING; needs <= 5 and not FLAT
F10   TRUE    w4 finish-new minus w4 audit256 +12.70 [+7.45, +17.95]; needs >= +5 and interval above 0
F11   TRUE    audit256 minus audit +0.00 [+0.00, +0.00] (needs |diff| <= 1); macros of the cap-64 control at the end: mean 36.8, max 62 (needs mean < 64; max < 64 would mean the cap never bound in any seed)
F12   TRUE    retire minus audit +27.30 [+21.25, +32.75]; needs >= +10 and interval above 0
F13   TRUE    finish-new class under total: FLAT

HEADLINE conditions (a''), (b'') class, (b'') level, (c''), (d''), (e''): MADE

Numbers for the registered sentence (ladder-w1-hier-finish-new):
  slope per level in search evaluations +0.018 [+0.015, +0.021], mean final level N = 84.7
  counting the admission tests: slope +0.014 [+0.012, +0.016] class FLAT
  last audit solves 0.97 of the fresh tasks (shallower half 0.97, deeper half 0.98)
  price over the top third of the climb over the middle third: 1.56 in search evaluations, 1.23 counting the admission tests
  the same loop without it (ladder-w1-hier-audit256): mean final level M = 62.5
  retirement (repeated here) kept the price at CAPPED and solved only G = 0.16 at the last audit; final level 89.8
```

**The registered sentence, with the numbers.** In a 96-step cumulative ladder, the loop with macros of macros, a library that is never pruned
and a charged one-step finishing lookup kept the price per level in search evaluations flat by the section 4 rule (slope +0.018 [+0.015,
+0.021] per level) over levels 1 to 84.7 (the mean final level) in 20 seeds, while solving 0.97 of the fresh tasks at every depth it had passed
(shallower half 0.97, deeper half 0.98); the same loop without the lookup reached mean level 62.5. Retirement of unused macros, repeated on these
seeds, reached a mean level of 89.8 at a slope of +0.007 [+0.005, +0.011] (its family is classed CAPPED: most of its runs reached the end of the
world) by keeping only 0.16 of what it had learnt. The price per level over the top third of the climb was 1.56 times the price over the middle
third (1.23 times counting the admission tests). As registered: the rule's upper bound of +0.05 also passes a price that grows linearly with the
level, and here the price still doubles about every 39 levels (section 4's own unit); the lookup assumes each level is the previous one plus one
step, which is how this world is built; nothing is shown about unbounded improvement: the world ends at 96, and one world is one world.

**The two failed predictions.**
- F6, retirement faster at 140 cycles: `finish-new` minus `retire`, final level -5.10 [-10.45, +2.15]. Not shown.
- F8, the newest-first order needed: `finish-new` minus `finish256`, +2.45 [-0.35, +6.55]. The order adds little; the finishing step carries the
  effect (`finish256` minus `audit256`, +19.75 [+15.90, +23.45]).

**Read beside the registered claims (descriptions, not claims).**
- Four lineages: the step still helps (`w4 finish-new` minus `w4 audit256`, +12.70 [+7.45, +17.95]; F10), but that family's slope, +0.051
  [+0.039, +0.071] (doubling every ~13.5 levels), is INCONCLUSIVE, against RISING without the step (+0.132 [+0.110, +0.172]). When the next level
  is not always the previous one plus one step of a single lineage, the lookup is not enough to keep the price down.
- Random programs (`iid-hier-finish-new`) stall at level 4, as registered: there is nothing to reuse.
- The controls with library caps 64 and 256 are identical to the last digit (the cap never bound; at most 62 macros).

**Checks made before writing this (14 Dec, after merging `main` with the 11 Dec thinking-gate work).**
- The search-unit report was recomputed from the 160 per-seed files with `scripts/cost_per_level.py` at the merged commit, for `finish-new`,
  `audit256`, `retire` and `iid-hier-finish-new`: identical to the stored report on every field (final level, slope and interval, class, every
  window).
- The finishing lookup (`conditioned.TopKSearch._finish`) reads only the task's shown examples (state and goal), at the first expansion only,
  and every evaluation it spends (a lump of round(23 primitives / 4 examples) = 6, plus one per surviving candidate) is added both to the search's
  evaluations and to the task's budget.
- The merge kept every registered configuration as it ran: the 11 Dec option of 8 examples per task is opt-in (`Config.n_examples`, default 4;
  set only by the paired thinking gates), so `configure(..., open_ended=True)` builds the same worlds as before.

**What this does and does not establish.** It establishes, at 20 seeds and by rules written before the run, that in this world a library that
keeps everything plus a cheap "known routine, then one step" lookup climbs about 22 levels further than the same loop without the lookup, at a
price that grows slowly (doubling about every 39 levels) while remembering almost everything (0.97). It does not establish a flat price in plain
terms, behaviour past level 96, or anything about worlds whose structure the lookup does not match (the four-lineage arm is the first sign that it
weakens there); the 160-step runs of section 18 (two seeds, exploratory) saw the price rise about 2.2 times over 150 levels and retention fall to
0.62-0.78 past ~110-130 routines.

## 20. Routines with parameters: the oracle, the mechanism, and the registration (14 Dec; written before any template run)

**Why.** Every library so far holds fixed step sequences. A fixed routine helps only a task that contains exactly that
sequence, which is why width costs so much (`ladder-w8-hier` ends 17.6 levels below `ladder-w1-hier`, section 12) and why
the iid control never climbs. DreamCoder's abstractions take arguments; these do not.

**The oracle first (`scripts/template_oracle.py`, ground truth from the generators, 5 grammar seeds each).** The share of
a lineage's (or routine's) windows that recur in ANOTHER one, exactly / with the same operations and different constants
only / with one whole step different:

| world | 6-step windows | 8-step windows |
|---|---|---|
| ladder, 2 lineages | 0.0% / 2.2% / 1.6% | 0.0% / 0.4% / 0.0% |
| ladder, 4 lineages | 0.1% / 11.9% / 5.3% | 0.0% / 3.4% / 0.1% |
| ladder, 8 lineages | 1.6% / 30.2% / 8.8% | 0.3% / 20.2% / 0.6% |
| growing world, 40 grows | 96.6% / 0.1% / 2.3% | 94.2% / 0.1% / 3.2% |

At 8 steps a chance match of the operations is about one in 430 million, so the wide ladders share structure up to
constants that no fixed routine can use, and the growing world shares it exactly (macros of macros already take it).

**The mechanism (`symbolic.mine_templates`, `SearchChannel.add_template`, `Config.templates`).** Windows of 3 to 12 steps with
the same operations in at least 3 certified programs and at least 2 constant settings are anti-unified into a template
(a hole where the constants differ). Score: support x (length - 1 - log2 versions) - length, versions at most 15. Each
filled-in version is a search symbol; the policy (bigram and conditioned) sees the template as one unit; naming the
constants costs log(versions) in the search's ranking. Admission is the macro test unchanged: at the same budget, the
search with all versions must solve more validation tasks or the same with fewer evaluations, and use it. A template is
also a helper with one argument per hole for the LLM. Off by default; every earlier study is unchanged (tested).

**Arms (`medha/compounding/leads.py`, each the confirm4 finishing arm plus `templates`, against itself without):**
`ladder-w8-hier-finish-new(-tpl)`, `ladder-w4-hier-finish-new(-tpl)`, `ladder-w1-hier-finish-new(-tpl)`,
`iid-hier-finish-new(-tpl)`, and the cut world's `cond-topk(-tpl)`.

**Pilot:** seeds 0-2, 40 cycles, exploratory; it may change nothing below except to stop the study if templates break
the loop. **Confirmation:** fresh seeds 140-159, 140 cycles, depth cap 96, read with `scripts/cost_per_level.py` (paired by
seed, bootstrap intervals), as confirm4 was.

**Predictions for the confirmation (probabilities are mine, written now):**

| | statement | p |
|---|---|---|
| T1 | `ladder-w8-hier-finish-new-tpl` minus `ladder-w8-hier-finish-new`, final level: at least +2, interval above 0 | 45% |
| T2 | the same for 4 lineages: at least +1, interval above 0 | 35% |
| T3 | one lineage: the difference's interval includes 0 or lies within [-2, +2] (no harm where nothing is shared) | 70% |
| T4 | `iid-hier-finish-new-tpl` ends at or below 5 (no structure, no climb) | 90% |
| T5 | `cond-topk-tpl` minus `cond-topk` (cut world): interval includes 0 (the world shares exactly, not up to constants) | 75% |
| T6 | in `ladder-w8-...-tpl`, a template is admitted and used by certified programs in at least 15 of 20 seeds | 60% |

**Headline, if and only if T1, T3 and T4 hold:** "in a world whose programs share structure up to constants, routines
with parameters let what was learnt on one lineage transfer to others, at no cost where nothing is shared." If T1 fails
the headline is not made, and the oracle's 20% is structure this mechanism does not reach. Either way it says nothing
about worlds without such structure, and the ladder generator, not nature, put it there.

### 20b. Amendment after the pilot (14 Dec, written before any confirmation job): the premise is false at the depth the loop reaches

**Pilot (seeds 0-2, 40 cycles, exploratory).** Every `-tpl` arm equals its control record for record: final levels
w8 11/13/9, w4 10/19/19, w1 30/30/30 with and without templates, and the same search evaluations to the last one. Not one
template was mined in any of the nine runs, so none was ever put to the admission test.

**Why: the oracle above measured the wrong thing.** It compared windows anywhere in the full 96-step lineages. The loop sees
only what it has certified, the first ~10-20 steps of each lineage, and there the shared structure is absent
(`scripts/template_oracle.py`, restricted to the first D steps of each lineage, 5 grammar seeds):

| 6-step windows recurring in another lineage up to constants | D = 12 | D = 24 | D = 48 | D = 96 |
|---|---|---|---|---|
| 4 lineages | 0.0% | 1.1% | 1.6% | 11.9% |
| 8 lineages | 0.0% | 0.8% | 4.1% | 30.2% |

In the last 60 certified programs of a w8 run there is no window of 3 or more steps that occurs with two constant settings.
To see the structure a template could share, the loop must already have climbed past the depth where it stalls: the same
wall the 13 Dec investigation found from the other side ("what limits the miners is what a solved program shows").

**Consequence for the registration.** The confirmation (seeds 140-159) is not run: its premise, shared structure up to
constants at the frontier, is false in these worlds, so T1, T2 and T6 are recorded as **not tested (premise false)**,
neither passed nor failed. T3-T5 would be trivially true (the mechanism is inert). The mechanism stays in the code, off by
default, tested; it is the right tool only for a world, or a real task distribution, whose shallow programs share
operations with different constants.

**What it says about the programme.** Two independent routes (miners over solved programs, 13 Dec; abstraction with
arguments, 14 Dec) stop at the same place: a learner that only abstracts what it has already solved cannot reach structure
that first appears deeper than it can solve. The systems that escape this get their structure from outside the frontier:
a model pretrained on human code (which already writes `x + k` for any k: the compile-pilot student solved 11 of 36
tasks no corpus program computed), a human task corpus (AlphaProof's auto-formalised problems), or proposals by a model
that reads the whole world (the oracle's +0.26, 13 Dec). That is the argument for making the model-level study
(`research/FRONTIER_REVIEW.md`, section 4, step 1) the main line.

## 21. Registration of the self-play study: the model proposes, the verifier rewards, the weights learn (14 Dec; written before any self-play run)

**Why.** `research/FRONTIER_REVIEW.md` lists what every system that worked has and Medha lacked: a learner that generalises
inside the loop (3), a task supply that does not run out (4), learning from the verifier's reward rather than from
successes only, and test-time training (5), and studies powered and replicated enough to mean something (6). Section 20b
showed why the symbolic route stalls (it cannot abstract structure beyond its own frontier); a pretrained model carries
structure from outside the frontier, so here the learning goes into its weights.

**The mechanism (code and tests in the repository before this section was written).**
- `medha/compounding/proposer.py`: the model proposes `solve(xs)` programs. The sandbox runs them, so each task is correct by construction. A proposal is refused if it is trivial, unsafe or a behavioural duplicate of anything seen or of the yardstick, and kept only if the current solver passes it 10-60% of the time.
- `medha/compounding/rl.py`: GRPO on the graded verdict (the share of examples and hidden tests passed), with a k3 KL to the base (adapters off). A group whose answers all score the same is skipped.
- `medha/compounding/selfplay.py`: the loop, with arms differing by one switch each, and the frozen yardstick.
- `medha/compounding/ttt.py` with `scripts/eval/judge_ttt.py`: test-time training against plain sampling at matched samples.
- `scripts/eval/selfplay_report.py`: the judge below, as code. `medha/stats.py` has the power analysis.

**Arms** (same updates per round, same rollouts per update):
- `sft-world`: rejection-sampling fine-tuning on the world's frontier tasks (expert iteration, the learner Medha had).
- `grpo-world`: GRPO on the same tasks.
- `grpo-library`: GRPO plus tasks recombined from the library.
- `grpo-selfplay`: GRPO plus tasks the model proposes.

**Yardstick**, frozen before round 1 (`selfplay.yardstick`): 80 fresh world tasks (depths 1-8, a stream training never draws) and BIG-bench `list_functions` (250 human-written functions). It is scored pass@4 with no library and no search, on the base (round 0) and on each arm's final adapter, in one batched pass (`scripts/eval/judge_selfplay.py`).

**Replicates.** Qwen3-4B, seeds 1-3, all four arms (`selfplay-4b-s1..s3`). Then Qwen3-14B, Qwen2.5-Coder-14B and Phi-4 (NF4 on 2 T4s), two arms each (`selfplay-<family>-s1`: `grpo-world`, `grpo-selfplay`). The `selfplay-canary` rung runs first, and nothing else is launched until it passes.

**Hypotheses, decided on `list_functions`** (the held-out world tasks are reported, not decided on). Each test is an exact two-sided sign test on tasks exactly one side solves, pooled over the replicates of a model size, with Holm across H1-H4. A hypothesis is significant if its Holm p < 0.05, wins exceed losses, and it is ahead in at least 2 of 3 replicates:
- H1 (learner): `grpo-world` beats `sft-world`.
- H2 (supply): `grpo-selfplay` beats `grpo-world`.
- H3 (beyond the library): `grpo-selfplay` beats `grpo-library`.
- H4 (growth): `grpo-selfplay` beats its base.
- H5 (test-time training, `ttt-4b`, a pilot): TTT beats plain sampling at matched samples on 60 functions (p < 0.05, more wins). It has power 0.31 for a 0.75 win share at 20% discordance, so a null here is uninformative by design.

**HEADLINE**, if and only if H2 and H4 are significant on `list_functions` for the 4B seeds: "a model that proposes its own tasks and learns from the verifier improves on a benchmark it was not built for, beyond what our world gives." The replication sentence ("…and it holds across three 14B families") needs H2 and H4 significant again over the 14B families. A missing arm or replicate fails whatever needs it, and no arm is re-run to rescue a result.

**Power (exact, `medha.stats.sign_test_power`; 750 pooled tasks, Holm over 4).** The first number in each cell is the discordance (the share of tasks exactly one side solves); the second is the win share among those tasks.

| discordance \ win share | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
|---|---|---|---|---|---|
| 0.05 | 0.07 | 0.20 | 0.43 | 0.68 | 0.88 |
| 0.10 | 0.19 | 0.50 | 0.82 | 0.97 | 1.00 |
| 0.20 | 0.45 | 0.87 | 0.99 | 1.00 | 1.00 |

So the design detects a 70/30 split of discordant tasks once one task in ten is discordant, and misses anything smaller.
For comparison, the 12 Dec self-teaching run had power 0.33 for its own compounding comparison and 0.15 for growth: "not significant" there was close to uninformative.

**Predictions (probabilities mine, written now):**

| | statement | p |
|---|---|---|
| P1 | the canary passes every path (NF4 not involved at 4B; vLLM's LoRA kernels on a T4 are the risk) | 70% |
| P2 | the proposer keeps at least 3 learnable new tasks per round on average in `grpo-selfplay` (4B) | 50% |
| P3 | H4 (growth on list_functions, 4B) | 45% |
| P4 | H1 (GRPO beats expert iteration) | 40% |
| P5 | H2 (own tasks beat world-only) | 25% |
| P6 | H3 (beyond the library) | 20% |
| P7 | the headline (H2 and H4) | 15% |
| P8 | the held-out world tasks improve more than list_functions for every arm (training is closer to them) | 75% |

**A known issue found while building this (not fixed, because fixing it changes every registered world).**
`dsl._VIABILITY_INPUTS` makes each probe list with a fresh random generator per element, so all 12 lists are constant
(for example `[6, 6, 6, 6, 6]`). The world's viability filter (outputs must be varied and non-empty) has therefore been testing
routines on constant inputs, where sort, reverse and dedupe all act like the identity. The worlds stay valid, since tasks are
still checked on real random inputs, but the filter is weaker than its docstring says. Any new world should build these
inputs with one generator, as `proposer.PROBES` now does.

### 21b. Amendment before any self-play data (14 Dec): what the papers changed

Read in `research/paper/` (Absolute Zero; STP; DeepSeek-R1; ReST, i.e. Gulcehre et al. 2023, not ReST-EM; a 2026 DeepMind
AlphaProof follow-up; a 2026 controlled ARC test-time-training study). No self-play arm has run; the canaries measure nothing.

| finding (source) | change |
|---|---|
| RL from a verifier trained for 500 steps x 384 tasks (Absolute Zero) and 10,400 x 512 (R1-Zero); the v1 arms took ~24 updates x 64 rollouts, about 1/1000 of Absolute Zero | the v1 arms (`selfplay-4b-*`, `selfplay-<14B>-*`) are **withdrawn unrun**. The new arms take **250 updates x 64 rollouts**, sampled by a local vLLM server that loads each new adapter (`rollout_server.py`). That is half Absolute Zero's steps at a sixth of its batch, the most a free Kaggle session holds (~8.4 h). Colab A100: ~2.2 h |
| conjectures generated from unproved targets, kept at pass rate (0, 1/4]; the gain is dense signal: 47% provable against 131 of 2.5M frontier proofs (STP) | self-play proposals are **anchored**: stepping stones towards world tasks the policy still fails (`grpo-anchored`); band (0.1, 0.5] |
| training the proposer: +1.4 points; conditioning it on references: +5 (Absolute Zero) | no proposer training in the registered arms |
| KL 0.001 (R1-Zero), none (Absolute Zero) | beta 0.001 (was 0.04) |
| gains grow with size (Absolute Zero: 3B +5.7 and plateaus, 7B +10.2, 14B +13.2); RL alone loses to distillation at 32B (R1) | 4B is the registered study (affordable, replicable); a positive 4B result is the go for Qwen2.5-Coder-14B on Colab A100. A null at 4B is weak evidence against larger models |
| the test-time training budget is the one factor that helped every model (ARC study); the v1 pilot's budget was tiny | `ttt-4b` **withdrawn unrun** |

**Arms (amended):** `grpo-world-v2` (GRPO on the world's frontier tasks) and `grpo-anchored` (the same, plus anchored
self-proposed tasks), each with 250 updates. Rungs: `selfplay2-4b-s{1,2,3}-{world,anchored}` (one arm per rung, so an
overrun cannot lose the comparison arm). Run `selfplay2-canary` first; it checks the rollout server's adapter loads and the
entropy record too.

**Decision rule (unchanged in form):**
- H2: `grpo-anchored` beats `grpo-world-v2`.
- H4: `grpo-anchored` beats its base.
- Both are decided on `list_functions`, pooled over the three seeds: exact sign test, Holm over the two, ahead in at least 2 of 3 seeds.
- HEADLINE if and only if both H2 and H4 hold.
- H1 and H3 are no longer tested: their arms are not run.
- `scripts/eval/selfplay_report.py` reads `grpo-anchored` and `grpo-world-v2` through `--amended`.

**Contamination.** BIG-bench `list_functions` is public. Every comparison is paired against the same base, so memorisation
by the base raises both sides and cannot by itself create a difference between arms. Absolute levels are not claimed.

**Learning curves (added 15 Dec, before any study data; reported, not decided on).** Seeds 2 and 3 also save the adapter
after round 5 of 10, and the same batched judge scores it with the base and the final adapter. That gives three points per
arm, and the second half's gain (final against half-way, pooled sign test on `list_functions`) answers "is it still
improving?". Every 3 or 4 rounds would not fit a 12-hour Kaggle session. Seed 1 was launched without checkpoints and is
unchanged. Nothing about training changes, so the decision (H2, H4 on base against final) is exactly as registered.

**Monitoring.** Every update records the policy's entropy. Five updates in a row below a tenth of the starting entropy
(the median of the first five updates) stop the run (recorded as `stopped`), and it is scored where it stopped.
*Amended after the second canary, before any study data:* the first version used a fixed floor of 0.02 nats, which sat
next to the canary's starting entropy of 0.05-0.10 nats, so ordinary RL sharpening would have stopped healthy runs.
The same canary also showed the judges' 16k vLLM context leaving too little KV cache on a T4 beside LoRA; they now use 4k.

**Predictions (mine, revised for the larger training):**
- H4: 55%.
- H2: 30%.
- Headline (H2 and H4): 20%.
- The proposer keeps at least 3 anchored, learnable tasks per round: 55%.
- No entropy collapse in any arm: 80%.

### 21c. Pre-launch fixes (15 Dec, before any study data): what an adversarial pre-mortem found

A read-only agent that had not seen my reasoning audited the 8.5-hour run against the papers and against first principles. I verified
each claim in the code before acting. Nothing below touches the reward, the learning rate, KL, the group size, the number of updates or
the yardstick, so H2 and H4 and their rule are exactly as registered in 21 and 21b. The study code is re-frozen at the tag
`selfplay2-study-v2` (the v1 tag was never used by any run).

| defect (verified) | fix | effect on the study |
|---|---|---|
| a failed server call killed the run and skipped the adapter save; SIGTERM at the job's deadline skipped `finally`; the script never read `MEDHA_DEADLINE`, so an overrun lost the result | retries with backoff (a dead server fails fast); the loop stops `reserve` (55 min) before the deadline so the judge runs; a SIGTERM saves the adapter at once; any crash still saves the adapter and the records; a health line every 10 updates | none on the training math; an overrun now ends in a judged adapter, not a lost run |
| one inf gradient through `clip_grad_norm_` and AdamW makes every weight NaN, and fp16 on a T4 has no loss scaling | the step is skipped on a non-finite norm or loss; 5 in a row stop the run; a NaN entropy counts as collapse; 40 updates with no informative group stop it | none unless a step would have poisoned the adapter |
| the anchored arm trained on 4 tasks per update when its pool was empty, the world arm on 8: H2 would have compared batch sizes | proposed slots a short pool cannot fill go to world tasks: every update has 8 tasks in both arms | implements "the same rollouts per update", as registered in 21 |
| 25-45% of training draws repeated a held-out world task's behaviour (depth 1 has ~20 behaviours) | world draws never repeat a held-out behaviour | the held-out world reading becomes a generalisation reading (still reported, not decided on) |
| dead proposed tasks (fair chance, almost never solved) never left the pool and a small pool was revisited ~100 times | a task leaves after 3 groups of answers at under half the band floor; its rate is cumulative over visits; visits per round are recorded | the proposed-task share of training is now measurable |

**Known and left alone (written down so it cannot be a surprise):** the trainer appends EOS after answers cut at the token cap; fresh proposal
samples are reused for up to 6 updates without an importance ratio (KL after 3 updates was 2e-5, so the drift is negligible); the judge samples at
T=0.8 where training samples at T=1.0; with ~25 DSL-solvable functions of 250 a paired pass@4 difference has an SD near 1.4 points per seed.
**Statistic (deferred, not launch-blocking):** the same 250 functions repeat across seeds, so the effective n is about 250 and pass@4 detects
only gains of about 4-6 points. A per-sample accuracy statistic (k = 16, a paired permutation over functions) is far more sensitive. Because every
arm saves its adapter, it can be applied afterwards by re-judging the saved adapters; any change will be registered before it is read.

### 21d. The debate (15 Dec, before any study data): what is registered and what is dropped

**Process** (records in `research/debate/`, `research/digests/`): six readers each read one paper end to end and wrote a digest; four proposers (verified
knowledge, policy learning under scarce signal, amplification then distillation, recency and unboundedness) each built a CPU tool; four critics attacked them and four
verifiers independently re-ran the tools; an improver rebuilt one plan; a judge checked the plan and ranked it. The round produced no new idea that is not already an archive
entry (the improver says so), and it removed four.

**Dropped, with the evidence** (details in `reviews.md`): pair-mask credit (the "nearest passing sibling" is the target, an oracle; a random cut gets +0.019 against its +0.023;
plain successes-only beats it at 97% per-token accuracy); flip-ledger distillation (its 1.4x is the injected parameter ke; the repair tree solves .501 against .539 for plain
pass@8 in its own simulator; "GRPO never matches" is a step-size artifact; DPO on near-identical pairs can displace both answers); the coverage ledger and rating (a count-based
bonus STP already has; the gain falls to +0.009 in a 10x larger task space; its deceleration test used the wrong tail); the invariant-mask memory (it is depth-limited
enumeration: it drops 13.3% of execute-all's hits, its 60-probe hash merges 10.7% distinct programs, and 42% of its shown-pair fits are wrong on list_functions against 22%
for plain enumeration). Parked until the first arm shows the problem: sequential sampling, output-distance credit. E3 (negative-weight replay) is killed: its gate cannot gate.

**Registered now (nothing below changes training):**
1. *Primary statistic.* H2 and H4 are decided by the per-sample re-judge (`scripts/eval/rejudge_persample.py`: k = 16 samples a task, the unit is the FUNCTION, seeds averaged per
   function, a paired sign-flip permutation, Holm over H2 and H4), not by the in-run pass@4 sign test: for a +1 point gain the first has power 0.61 and the second 0.08 (measured in
   the tool's own test). The headline still needs H2 and H4 both significant and each ahead on the per-seed means in at least 2 of 3 seeds. The in-run pass@4 is reported as a secondary reading.
2. *Hollow-positive guards (the judge's largest unnamed risk).* H4 alone is never a headline. The re-judge reports, per arm, the parse rate (the share of samples with an extractable
   `solve()`) and the pass rate among parsed answers. A gain that appears equally in the world arm is reported as "shared sharpening or format", not as an effect of self-proposed tasks.
   Training samples at T = 1.0 and the judge at T = 0.8; both arms share that, so it cancels in H2 and cannot be claimed in H4.
3. *Dev and test split of list_functions.* Odd-numbered functions (c001, c003, ...) are DEV, even-numbered are TEST. Any experiment that chooses a method (E1, any study-2 design
   choice) reads DEV only; study-2 decisions read TEST only. Study 1's decision uses all 250 as registered, because no method was chosen on them.
4. *Descriptive log analyses A1-A4* (`research/debate/plan.md`): flat-group share, failed-token tail (descriptive only: it cannot gate anything), proposal duplicates and band share,
   first-visit reward against the held-out reading. A flat share of at least 0.70 in rounds 6-10 means the run was starved and its null is uninformative: it will be said so.
5. *GPU experiments:* E1 (repair against resampling at equal calls; shown-pair precision, E1b, read from its resample arm) waits for seed 1 and runs only on a spare Colab slot, on DEV only.

**Erratum (15 Dec, from the independent direction review, `research/debate/direction_review.md`):** the power table in section 21 treated the three seeds as 750 independent tasks. The same
250 functions repeat across seeds, so the effective n is about 250; recomputed with `medha.stats`, the pass@4 sign test at discordance 0.10, win share 0.70, Holm over 2, has power 0.34, not 0.82.
That is part of why the per-sample re-judge (power 0.61 at +1 point on 250 functions) is the primary statistic in 21d.

**Odds, revised before data.** My 21b prediction for the headline was 20%. The judge, who had the debate's evidence (pass@4 power 0.08 at +1 point, 60-80% flat groups, KL 2e-5, a
three-seed budget of about 50 GPU hours against 18 on Kaggle), put it at 5%; any improvement of the anchored arm that the re-judge can detect at 40%; anything that deserves the word
"breakthrough" within two weeks at 2%. I adopt 5-10% for the headline.

### 21e. First arm read, and the signal census registered (15 Dec)

**The seed-1 world arm** (`selfplay2-4b-s1-world-20261215-084133`, Kaggle 2×T4, 181 min, exit 0) launched at 08:41 UTC, *before* the 21c fixes were tagged (`selfplay2-study-v2`,
11:23 UTC): it ran the `selfplay2-study-v1` code. So it has no rollout logs and no `ended` field, and its world draws were not filtered against held-out behaviours. It is
**a pilot, not the registered seed-1 world arm**. For the world arm, the only training change in v2 is that filter (it has no proposed tasks, so the batch-shortfall fix does not apply).
- *Signal.* The vLLM adapter is reloaded only after an update with at least one informative group. There were 95 reloads in 250 updates, so **155 updates (62%) had all 8 groups flat** and
  produced no gradient. If groups are independent, (1 - q)^8 = 0.62 gives about 6% informative groups. That is far past the 21d starved line (flat share 0.70), and these are the
  first-round depths, where the census predicts the most signal.
- *Curriculum.* The loop trained on depths [1, 2] in rounds 1-9 and never climbed. Rollout reward by round: 0.43, 0.66, 0.69, 0.62, 0.55, 0.55, 0.43, 0.64, 0.74, 0.71.
- *Yardstick, base → adapter (pass@4).* World held-out: 8/80 → 9/80 (contaminated, see above). list_functions: 42/250 → 50/250 (16.8% → 20.0%; 19 gained, 11 lost; one-sided sign
  test p = 0.10; DEV gained 10, lost 6). list_functions is never trained on, so that reading is clean but not significant. The per-sample re-judge of the saved adapter is the test that counts.
- *Cost.* 3.0 h, not the 8.5 h estimate, because flat updates skip the backward pass and the reload.

**Signal census (`scripts/eval/census.py`, rungs `census-4b` and `census`), thresholds fixed before any census data.** No training. The base answers k = 16 times per task at T = 1.0,
and every answer is scored with the study's graded reward. The 16 answers form two groups of 8. World: 32 tasks at each depth 1-10 (16 per depth in the four-base `census` rung).
Then all 250 list_functions. Readings:
- I_loop is the informative-group share over the depths the loop would choose (the `SelfPlay._depths` rule, tested equal).
  - STARVED if I_loop < 0.30: a self-play arm on that base is not launched.
  - MARGINAL if I_loop < 0.50: launched only with a stated reason.
  - OK otherwise.
- Headroom is LOW if under 10% of DEV list_functions have a pass rate in 0.1-0.5. The yardstick then has little room for that base, and the base is not used for study 1's
  list_functions claim.
- Bases measured: Qwen3-4B, Qwen3-8B, Qwen3-14B, Qwen2.5-Coder-14B. A base is ranked for any further RL arm by I_loop first, then DEV headroom.
- The census writes every per-task reward, so it also serves as the base measurement for later runs.

## Sources (read 13 Dec 2026; claims above are paraphrased from these)

- AlphaProof: Hubert et al., Nature 2025, https://research.google/pubs/olympiad-level-formal-mathematical-reasoning-with-reinforcement-learning/ ; DeepMind blog, 25 Jul 2024, https://deepmind.google/blog/ai-solves-imo-problems-at-silver-medal-level/
- AlphaGeometry: Trinh et al., Nature 625, 2024, https://deepmind.google/blog/alphageometry-an-olympiad-level-ai-system-for-geometry/ ; AlphaGeometry 2, https://arxiv.org/abs/2502.03544
- AlphaEvolve: Novikov et al. 2025, https://arxiv.org/abs/2506.13131 ; https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/
- Scaling Scaling Laws with Board Games (Jones 2021), https://arxiv.org/abs/2104.03113 ; Neumann and Gros, https://arxiv.org/abs/2210.00849
- STP: Dong and Ma 2025, https://arxiv.org/abs/2502.00212 ; a theory of self-play theorem proving, https://arxiv.org/abs/2606.01861
- Absolute Zero: Zhao et al. 2025, https://arxiv.org/abs/2505.03335
- Darwin Godel Machine: Zhang et al., ICLR 2026, https://arxiv.org/abs/2505.22954
- DreamCoder: Ellis et al., https://arxiv.org/abs/2006.08381 ; Stitch, https://arxiv.org/abs/2211.16605 ; LILO, https://arxiv.org/abs/2310.19791
- POET: https://arxiv.org/abs/1901.01753 ; Enhanced POET: https://arxiv.org/abs/2003.08536
- OOPS: Schmidhuber, https://arxiv.org/abs/cs/0207097
- Open-endedness: Hughes et al. 2024, https://arxiv.org/abs/2406.04268
- Self-improvement limits: Mind the Gap, https://arxiv.org/abs/2412.02674 ; the sharpening mechanism, https://arxiv.org/abs/2412.01951 ; replace versus accumulate, https://arxiv.org/abs/2404.01413

### Sources, second reading (13 Dec 2026; paraphrased; "snippet" = only a search snippet or an abstract was read)

- Wiser, Ribeck & Lenski, Long-term dynamics of adaptation in asexual populations, Science 342, 2013 (snippet and the later paper's account of it)
- Lenski et al., Sustained fitness gains and variability in fitness trajectories in the long-term evolution experiment with Escherichia coli, Proc R Soc B 2015, https://pmc.ncbi.nlm.nih.gov/articles/PMC4707762
- Bloom, Jones, Van Reenen & Webb, Are Ideas Getting Harder to Find?, American Economic Review 110(4), 2020 (snippet)
- Romer, Endogenous Technological Change, JPE 1990; Jones, R&D-Based Models of Economic Growth, JPE 103(4), 1995; Jones, The Past and Future of Economic Growth: A Semi-Endogenous Perspective, Annual Review of Economics 2022 (snippets)
- Anthropic Institute working paper 2026-04, Recursive Self-Improvement and the Pace of AI Progress, https://www.anthropic.com/research/working-papers/2026-04/recursive-self-improvement-and-the-pace-of-ai-progress.pdf
- Hugging Face paper page 2609.00137 (recursive reproduction number; abstract only), https://huggingface.co/papers/2609.00137 ; Epoch AI, Do the returns to software R&D point towards a singularity? (snippet)
- Bedau & Packard, Measurement of evolutionary activity, teleology, and life, Artificial Life II, 1992; Bedau and co-authors 1998-2000; Channon 2001, 2006; Maley 1999 (snippets)
- Romera-Paredes et al., Mathematical discoveries from program search with large language models (FunSearch), Nature 625, 2023, https://doi.org/10.1038/s41586-023-06924-6
- Li et al., Competition-level code generation with AlphaCode, Science 378, 2022 (snippet)
- Hubert et al., Olympiad-level formal mathematical reasoning with reinforcement learning (AlphaProof), Nature 2025, https://doi.org/10.1038/s41586-025-09833-y (the article page could not be fetched)
- Ellis et al., DreamCoder, Phil Trans R Soc A 381:20220050, 2023; PLDI 2021, https://arxiv.org/abs/2006.08381
- Wang et al., Voyager, TMLR 2024, https://arxiv.org/abs/2305.16291 (read to Table 1; the page was cut before the ablation section)
- Minton, Quantitative results concerning the utility of explanation-based learning, Artificial Intelligence 42(2-3):363-391, 1990 (abstract and a 1991 review of his book read; the paper itself was not)
