# Unbounded self-improvement: what can be tested, what the literature shows, and the pre-registered test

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
