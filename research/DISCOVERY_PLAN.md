# Discovery track: design and registration draft (15 Dec 2026, before any code)

Sources: `research/digests/{alphaevolve,math_discovery_at_scale,shinka_evolve,funsearch}.md`. Every number cited below
is from those digests and carries their line references. `funsearch.md` digests Ellenberg et al. 2025, a re-implementation
of FunSearch. The Nature paper is still needed.

## The question (what the paper would claim)

**Can open 4-32B models on free GPUs reproduce AlphaEvolve-style discoveries, and at what sample cost?** Small models
can work: Ellenberg et al. found that tiny models matched GPT-4o at an equal token budget. AlphaEvolve and its maths
follow-up use Gemini, report almost no compute, and say small-model-only runs did worse. ShinkaEvolve never tried an
open model.

Planned contributions:
1. A compute-accounted, multi-seed study. For each problem it reports samples to the record, tokens, GPU-hours and
   dollars, with seeded ablations of every component. None of the three papers reports this.
2. How yield scales with model size from 4B to 32B, and whether a cheap+strong ensemble beats either model alone.
3. At least one matched or improved record on a problem from the maths catalogue.

## The agent loop, as an explicit graph

Each node reads and writes one shared, typed run state: the archive, the scratchpad and the budget ledger. Every
transition is logged, so any run can be replayed and its parts ablated. There is no external framework; the reasons
are below.

```
 select ──> prompt ──> propose ──> check ──> evaluate ──> archive ──┐
   ^      (parent,   (LLM pool:  (applies?  (cascade:   (islands +  │
   │       inspira-   bandit over  novel?    smoke ->    MAP-Elites │
   │       tions,     model x temp  embedding  full, time-  cells,     │
   │       scores,    x patch type) < 0.95)   budgeted)   offspring  │
   │       notes)                                          counts)   │
   └──────────── reflect (every N generations: scratchpad of what worked) <─┘
```

| node | what it does | source |
|---|---|---|
| select | parent ∝ sigmoid(10·(F − median F)) × 1/(1 + offspring), within an island; resets the worst islands | Shinka (L151-158), FunSearch islands |
| prompt | the parent, 2-4 scored inspirations, rendered evaluation feedback, the scratchpad, optional expert hints | AlphaEvolve (L258-274); maths paper: hints matter a lot (L357-367) |
| propose | LLM pool served by vLLM: a fast model (Qwen3-4B/8B) for volume, a strong one (Qwen3-14B/32B or Coder-14B, NF4) for occasional proposals; UCB bandit over (model, temperature, diff/full/crossover), with reward per GPU-second | AlphaEvolve Flash+Pro (L390-398); Shinka bandit (L257-264); per-cost reward is ours |
| check | does the diff apply (full-block fallback), static sandbox check, and novelty rejection when embedding cosine to the island is > 0.95 (small local embedder) | AlphaEvolve (L381-387); Shinka (L732-735) |
| evaluate | the program is a **time-budgeted search heuristic** that starts from the best construction so far; scoring runs as a cascade (smoke test, then full budget); scorers are exact; secondary metrics are kept for diversity | AlphaEvolve (L1067-1080, L408-446); maths paper on cheating (L352-355, L893-895) |
| archive | islands plus MAP-Elites cells on secondary metrics, every program with its lineage | AlphaEvolve (L456-457, underspecified: our ablation) |
| reflect | every ~10 generations the strong model writes at most 5 recommendations into the scratchpad | Shinka meta-scratchpad (never ablated there: we ablate it) |

**Why our own graph and not LangChain/LangGraph.** The graph structure is the same idea as LangGraph: nodes, a typed
state and conditional edges. Writing it ourselves in a few hundred lines keeps five properties a research system needs:
- it runs offline on Kaggle against a local vLLM server, with no API keys;
- every node is a pure, logged function, so a run is replayable;
- each node can be switched off for an ablation;
- it adds no dependency that can break a 10-hour GPU job;
- the cost ledger is exact.

LangGraph would bring abstractions for chat agents and tool calling that this loop does not use. If a node later needs
real tool use, for example a SAT solver or a literature lookup, it is one more node.

## Targets (feasibility from the maths digest; record values as stated there)

0. **Calibration: 6.2, the autocorrelation sup (upper bound).** The bound was 1.50992 before AlphaEvolve, and the paper
   reached 1.5032 "with the cheapest model for a few USD". **Pass:** we get below 1.50992. This tests the loop before any
   target spend.
1. **6.6, the minimum-over-shifts correlation (lower bound).** Best is 0.37 from a closed form; the upper bound is
   0.411. The authors never ran their standard search mode on it and name that as the setup that "improved all the
   previous bounds in this section" (L897-898). The scorer is a few milliseconds, but it must be exact, because a
   numerical-integration cheat is documented (L893-895).
2. **6.59, the largest isosceles-free subset of the 100×100 grid.** Best is 164 points, which the authors "believe is
   still not optimal" (L3456). The scorer is exact integer arithmetic. AlphaEvolve needed symmetry hints and "a few
   days" (L3451-3455).

Reserves: 6.42 (an exponent of 1.1219, scored in under a millisecond), 6.61 (1.119 with m = 15), Heilbronn (n = 11, 13 and 14).

**Literature check needed before targeting.** The maths paper is arXiv 2511.02864 (November 2025), and records may have
moved since: one already did (6.44, L2877-2879). We cannot browse from here. Before a target run, check the problem
repository the paper links, and arXiv, for each chosen problem.

## Budget and stop rules (to be fixed before any run)

- Calibration: at most 2 Kaggle sessions. If 6.2 is not below 1.50992 after 2 sessions with the full graph, the loop is
  not yet competitive. Debug on calibration only; do not spend on targets.
- Each target: at most 3 sessions per seed and 3 seeds. Report the best score found and the samples it took, whatever
  they are. A non-improvement is still a result (an "AlphaEvolve-hard for small open models" label).
- Ablations, on calibration plus one target, with 3 seeds each:
  - no evolution
  - no context
  - no novelty rejection
  - no bandit (uniform)
  - no scratchpad
  - fast model only, strong model only, and the ensemble

## Build order (each step tested before the next)

1. The problem interface: scorer, best-known value and exactness tests. Then 6.2's exact scorer, checked against the
   published 1.50992 and 1.5032 constructions where they are given.
2. The graph with a scripted LLM, run end to end on CPU: archive, selection, cascade and ledger.
3. vLLM proposer pool, the diff/full fallback and novelty rejection (local embedder). A canary rung on Kaggle.
4. The calibration rung, then the decision.

Open decisions for the user:
- approve the targets;
- approve the budget;
- whether to add expert hints from the paper's text (AlphaEvolve used them, and reporting runs with and without hints is fair).
