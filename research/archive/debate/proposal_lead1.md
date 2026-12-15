# Lead 1 proposal (verified knowledge): an invariant-mask behaviour index
Proposer tool: /tmp/lead1/bmem.py (CPU, ~4 min). The proposer did no paper lookups.

**Bottleneck.** Text-keyed retrieval gets WORSE as memory grows: on held-out latent-DSL tasks text top-50 falls from 0.78 (N=1000) to 0.58 (N=9989),
while behaviour-keyed retrieval keeps rising, and a 4B model never sees an entry it cannot use.

**Abstraction.** An entry = a whole verified function, stored once per distinct behaviour (admission = hidden-test pass + a NEW behaviour by a
60-probe hash; nothing is overwritten). Key = a 23-bit mask of universal invariants: 12 output-only (sorted, all even, length <= 3, all > 4, ...),
11 input-to-output (subsequence, permutation, length <= input, ...). Retrieval is a NECESSARY-CONDITION filter: an entry survives only if every
invariant it holds also holds on all shown pairs; the harness then EXECUTES the survivors on the shown inputs. Edits = one prepended or appended step;
composition = m2 after m1 with m2 filtered by output bits. The 4B model consumes it as a pre-solver the harness calls (an exact hit skips generation);
for misses the prompt shows the nearest program with its output next to the target output (a residual). Closest archive entries: exemplars (note under
15) and entry 1 (macros); proposer's overlap estimate < 50%.

**Evidence** (latent grammar, 400 routines; memory built from the GENERATOR'S ground-truth programs = an upper bound on what a real searcher would store;
memory from one stream (seed 1, 9,989 distinct behaviours, 79 s), 100 held-out tasks from another (seed 2); success verified on hidden tests):
| N | mask | sig (nearest neighbour on pair-feature signatures) | text (char-3-gram TF-IDF) | mask execs/task | wrong fits (mask) |
|---|---|---|---|---|---|
| 10 | .21 | .21 | .21 | 121 | 0 |
| 100 | .66 | .58 | .61 | 1157 | 11 |
| 1000 | .89 | .80 | .78 | 2317 | 10 |
| 3000 | .90 | .78 | .72 | 1859 | 9 |
| 9989 | .92 | .68 | .58 | 1487 | 8 |
At N=3000 the execute-all baseline costs 4221 execs/task and scores .90, so the mask saves 2.3x. The mask wrongly pruned the true program in 1 of 100 tasks.
**list_functions at N=9989:** mask solves 26 of 250 (17 exact, 9 one-edit) = 67% of the 39 that DSL search solves, ~1.5k execs/task; sig solves 23, text 8.
**19 further mask answers fit the shown pairs but FAIL the hidden tests: 19 of 45 fits (42%) are wrong**, above archive 13's 30% falsification line.
The 224 unsolved functions need: 69 a filter by predicate or position; 66 aggregate/window/count; 46 position-dependent same-length ops; 27 longer output;
9 a value map; 7 a constant. Only ~4% (9 of 250) would be fixed by value-map primitives.
**Where it breaks [measured]:** (1) wrong fits at 4 shown pairs; (2) iid tasks of depth 4-6 at N=9989: mask .75 vs oracle ceiling .97, composition costs ~22.7k
execs/task and the caps (first 400 forward entries, 150 second-stage) lose answers; (3) the memory covers 93 of 100 tasks EXACTLY at N=9989: growth helps
through coverage, not through a smarter key. Incidental: the proposer's own first probe set was constant lists (a bug it fixed) and notes dsl._VIABILITY_INPUTS
uses the same idiom (known and registered in UNBOUNDED 21).

**Falsification.** (1) run the mask against execute-all on list_functions (negative values, empty inputs): if it drops > 2% of execute-all's hits, "sound
filter" fails (NOT run). (2) redo dedupe with 600 probes (lengths 0-12, values -5..30): if > 1% of merged entries are distinct, "nothing is forgotten" fails.
(3) a task whose m1 and m2 both sit above memory index 5000: the mask returns nothing while the ceiling says composable (expected to fail; sizes the cap loss).

**GPU test (~2.5 T4 h, vLLM, no training).** 250 list_functions + 150 held-out DSL tasks, k=4. Arms: (a) base; (b) text-retrieved top-3 exemplars; (c)
mask-retrieved top-3 exemplars + the residual display. Primary: union of model pass@4 and the harness pre-solver minus the model alone on the 250.
Confirmed if union gain >= +4 points (>= 10 tasks) AND (c) minus (b) >= +8 points on DSL tasks whose ceiling is edit or composition (paired sign test).
Falsified if memory-solved tasks are mostly ones the base already solves, or if (c) < (a) on tasks with no memory hit (distractor damage). Memory adds at most
~10% on list_functions; beyond that it needs non-DSL primitives the memory cannot supply.
