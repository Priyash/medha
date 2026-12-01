# Leads from the sweep, ranked, with what was implemented and what was found

| # | Lead | Targets | Status (1 Dec 2026) |
|---|---|---|---|
| 1 | Orphan-driven parent abduction | C4 | **Implemented and tested; falsified against its compute-matched control** |
| 2 | Schema-consistency routing (two-speed consolidation) | C4, C3 | **Implemented and tested; falsified on its pre-registered combined score** |
| 3 | Ledger-accumulated compile, targeted KL, gated reference resets | C2, C3 | **Implemented** (`compounding/compile.py`); its 2×2 factorial needs a GPU (Rung 1) |
| 4 | Function-preserving sparse-memory growth on absorption saturation | C4 capacity | Not implemented. Run only once Lead 2 shows saturation |
| 5 | Partially connected archive of students | C1, C4 | Not implemented. It costs K× compute and must beat one student trained K× longer |

## Lead 1: orphan-driven parent abduction

**Mechanism.** Unsolved tasks (orphans) are evidence for a missing parent concept. Candidates are short compositions of the current symbols. A candidate is kept only if it makes orphans solvable within the deployed search budget, on orphans held out from the ones that proposed it (reuse ≥ 2). Code: `medha/compounding/abduction.py` (`BoundedSearch`, `ParentAbductor`).

**Pre-registered test.** `research/absorption_experiment.py`: a growing hierarchical world, 5 seeds, 12 generations, 30 tasks per generation, deployed search depth 2. Abduction was predicted to extend the absorption horizon (the generation at which the share of the oracle first falls below 0.5) by ≥ 1 generation over the compute-matched control.

**Result.**

| Arm | Share of the oracle, g0 → g11 | Mean horizon (max 12) | Symbol applications |
|---|---|---|---|
| mine | 0.75 → 0.54 (g5) → 0.73 | 6.2 | 29k |
| mine-wide (3× candidates) | identical to mine | 6.2 | 30k |
| amp1 (wake depth +1) | 0.83–0.89 | 10.4 | 159k |
| **amp2 (wake depth +2)** | **0.84–0.94** | **12** | **385k** |
| abduct (400 candidates) | 0.83–0.96 | 12 | 2,763k |
| abduct-lite (40 candidates) | 0.71–0.89 | 10.2 | 542k |

**Verdict.** At equal or greater compute, abduction never beats deeper wake search. The falsification criterion is met: the gain over the matched control is < 1 generation, and negative for the lite arm.

**Interpretation.** In this world, a missing parent is a short composition, so two more levels of search reach the children directly, and mining the solutions recovers the parent for free. Abduction could still win where the parents are too deep for any affordable wake search, which is where amplification cost explodes. That is the regime to test next, by raising the concept depth or the branching factor, before discarding the idea.

**Kept as code:** yes. It is correct, tested and cheap to keep. It is not wired into `CACRun`.

## Lead 2: schema-consistency routing

**Mechanism.** Score each verified item by the fraction of its description length the current library explains (`schema.consistency`).
- High consistency takes the fast route into the compile corpus.
- Low consistency takes the slow route: held exactly in a side store, replayed interleaved with its nearest consolidated items for `replay_cycles` cycles, then graduated.
- Absorption compute scales with the arrival rate plus the backlog of low-consistency items (`SchemaRouter.absorption_budget`).

**Test.** `research/schema_experiment.py`, in the McClelland–McNaughton–Lampinen setting:
- A network learns a 3-level attribute hierarchy.
- 16 new items then arrive, half consistent with the schema (a new leaf) and half inconsistent (a new combination that contradicts its branch).
- Every arm gets equal compute per item.
- 10 seeds, with bootstrap CIs.

**Deviations, logged before judging.**
1. The first consistency score (mean BCE over all bits) was diluted by inactive bits and could not separate the two kinds of item (routing accuracy 0.5). It now counts mispredicted active bits.
2. The old schema was under-fit by plain SGD, so it is now fit with Adam to 100% before the stream.

After both fixes, routing accuracy is 0.94.

| Arm | New-item error | Interference on old items | Combined (lower is better) |
|---|---|---|---|
| fast (focused) | 0.267 | 0.0120 | **0.279** |
| slow (interleaved) | 0.513 | 0.0000 | 0.513 |
| random routing | 0.375 | 0.0029 | 0.378 |
| schema routing | 0.422 | 0.0017 | 0.424 |
| schema + compute reallocation (exploratory) | 0.458 | 0.0002 | 0.458 |

**Verdict.** Schema routing is **worse than random routing** on the pre-registered combined score: the difference is +0.046 [+0.020, +0.067]. **Falsified.**

The mechanism behaves as the theory says:
- Consistent items are learned almost as well on the fast route (0.186 vs 0.167).
- Routing cuts interference about 7× relative to fast.

But at matched compute, inconsistent items learned through interleaving lag badly (0.66 vs 0.37 error).

**What this means for Medha.** Interference is cheap to avoid *exactly* in Medha: CPS side slots are bit-identical elsewhere at zero replay cost. So a CLS-style slow route through interleaved replay buys little that CPS does not already give. Route new-dimension items to CPS slots and leave them there. Compile into weights only what consolidates cleanly. That is today's design.

`SchemaRouter` stays in the code as a tested utility. It is not wired into the loop.

## Lead 3: compile without collapse

**Code:** `compile.py`.
- `CompileCorpus(window=None)` accumulates over the whole certified ledger, with ReST-EM's per-task cap.
- `ReachPreservingDistiller(kl_top=…)` applies KL only on the tokens where the student has risen most above the anchor.
- `ReferenceReset` moves the anchor forward only when a sealed A/B shows the new anchor has more pass@k coverage.

**Test (Rung 1, Qwen3-4B).**
- A 2×2 factorial: accumulate vs replace × global vs targeted KL, run for ≥ 6 compile generations.
- Metrics: η lower bound per generation, pass@64 coverage relative to base, and sealed solve rate.
- Falsified if accumulate + targeted shows coverage shrinkage indistinguishable from replace + global.

## Lead 4: growth on saturation

**Mechanism.** Insert a product-key memory layer with zero-initialised output (function-preserving), and write sparsely, ranking slots by specificity against a background corpus.

**Trigger.** Measured absorption saturation, i.e. two plateaued cycles. Run only after Lead 2 demonstrates saturation; otherwise it cannot be told apart from adding parameters.

## Lead 5: partially connected archive

K students share certified items through sparse, rotating links, and parents are chosen by novelty plus sealed score. It is ranked last because of its K× compute.

## Killed by the sweep

- Self-consistency or majority-vote labels.
- In-context library learning without a reuse audit.
- Replace-the-data iterative SFT.
- A global entropy bonus as the main anti-collapse tool.
- Growth from an untrained seed.
- More RL steps alone on a frozen 4B base.

## Killed by our own test

- **Mining more candidates as an absorption fix:** no effect (the mine-wide arm).
- **Abduction in shallow hierarchies:** see above.
- **CLS-style interleaved replay as a route into weights, at matched compute:** see Lead 2. CPS slots already give exact non-interference.
