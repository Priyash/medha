# Paper B, version 2: plan (22 Dec 2026)

Supersedes the framing of `draft_system.md` ("Sketch and Fit: How Small Language Models Help Mathematical Discovery").
The draft's sections 3-5 and 7 stay; its abstract, Section 6 conclusion and title change, because a later experiment
(the 32B run with in-loop refinement, docs/results.html §3.2.1) qualifies the "LLM-credited gain" of Section 6.

## Working title

**"Who gets the credit? Controlled attribution in LLM-guided mathematical discovery"**
(alternative: "When the refiner erases the model: attribution in LLM-guided construction search")

## Thesis in one paragraph

LLM-guided search systems (FunSearch, AlphaEvolve and their successors) report new constructions, but rarely measure how
much of a gain comes from the language model rather than the scaffold and its numerical optimiser. With exact
certification and matched no-LLM controls on an open-model system, we find three regimes. (1) When the model must improve
a strong local-search heuristic, it does not help, and we show why (benchmark saturation; an ideation / implementation /
selection decomposition). (2) When the model writes structure and a fixed optimiser fits it, the model's structures are
clearly better than random ones (replicated, Qwen3-14B and -32B), but a strong in-loop refiner that re-optimises every
free variable erases that advantage: random structures reach the same final values. (3) What then matters is the search
strategy between basins. In a search-program mode with a units-counted budget, a random-strategy control drew a strategy
that, after classical basin hunting, certified a value below the live Einstein Arena record for Tao et al.'s problem
6.4(b). Whether an LLM writes better strategies than three matched controls is tested in a pre-registered experiment.

## Abstract, two versions (choose after the pre-registered run)

- **If the LLM arm passes H1** (below all three no-model arms in 3 of 3 seed pairs at matched programs): "...an open 32B
  model's strategies beat matched seed-only, mutation and random-strategy controls in 3 of 3 seeds, [and the pushed best
  certifies ...]. Credit for a gain depends on where in the pipeline the model acts: on structure it is erased by
  refinement; on the search strategy it survives."
- **If it fails:** "...in no setting where a strong optimiser was present did the model's contribution survive matched
  controls; a random-strategy control found the record-setting strategy. We argue that attribution, not the number,
  should be the headline result of LLM-discovery papers, and give a protocol."
Either version is publishable as a controlled attribution study; the second is the more surprising one.

## Structure

1. Introduction: the attribution gap; contributions (protocol; three regimes; a certified result below the live record;
   negative results explained).
2. Problems and certification (exact verifiers; units budgets).
3. The system (draft §3) + search-program mode (problems/signed_search.py) + the control family (seed-only, mutation,
   random-structure, random-strategy).
4. Regime 1: improving a local-search heuristic (draft §4-5: 8B/14B on 6.60, saturation, decomposition).
5. Regime 2: structure, then refinement (draft §6 + the 32B run): before refinement 18/36 and 19/42 children beat the seed
   against at most 1 for random families; after in-loop refinement the random-family control reaches 1.4548561 against
   the LLM's 1.45448-1.45483 (equal wall-clock; ~2x the generations). Per-refinement curves.
6. Regime 3: search strategy (6.4bp): design, calibration, the pre-registered comparison (PREREG_64bp.md) and the
   exploratory basin-hunt result (1.4484682786 certified, 3.4e-4 below the live 1.44881), with the credit chain stated
   step by step.
7. Lessons and a protocol for attribution (draft §7, extended: matched controls at matched optimiser compute; report
   before/after refinement; pre-register; check the live leaderboard).
8. Related work (from the novelty check in progress), threats, reproducibility, AI-assistance disclosure.

## Evidence status

| claim | evidence now | still needed |
|---|---|---|
| Regime 1 (no help on strong heuristics) | registered 14B run; headroom; decomposition; 5-arm ablation | nothing essential |
| Regime 2a (LLM structure is better before refinement) | 14B: 19/96, 9/92 vs 0/260 random; 32B: 18, 19 (1 of 3 seeds weak: 1) vs <= 1 | a 32B random-family control under the same protocol without refine-k (optional) |
| Regime 2b (refinement erases it) | ONE random-family control seed (1.4548561 vs 1.45448-1.45483); n = 2400 pushes: LLM seeds 1.4539-1.4544 vs control 1.4544561 (the control is behind there) | **2 more control seeds** (Mac, ~3 h each); per-refinement matched curves; state the n = 2400 nuance honestly |
| Regime 3 (strategy matters; random strategy found the record) | R arm seed 21 escape; hunts; 1.4484682786 certified | **the L arm (Kaggle)** and **S/M/R seeds 22-23 (Mac)**; the pre-registered analysis |
| The system is at the frontier | certified below the live Einstein Arena record | user's screenshot of the live leaderboard at submission time |
| Novelty | — | the related-work check (running; local PDFs) |
| Robustness of the reading | — | adversarial reviews of the v2 draft (2-3 reviewer agents given only the draft) |

## Risks to flag in the paper

- Compute matching across Kaggle (L) and the Mac (controls) relies on units; the strategy's own numpy work is uncharged
  (bounded by a 120 s cap).
- The record path used Claude Code agents (a closed frontier model) as research engineers; the open-model claim must not
  be confused with it.
- One non-replaying seeded run (same basin, different value): diagnose before submission.
- The literature standing was corrected twice during the work (snapshot vs live leaderboard); report the dates.

## Novelty check (22 Dec 2026; local PDFs only; texts in /tmp/rw/)

Result: the CONTROLLED protocol and the before/after-refinement measurement appear new; the qualitative insight
("optimisers carry late gains") is already conceded in prior work.

- **C1 matched no-LLM controls.** Every published ablation removes a component but keeps the LLM: AlphaEvolve §4 "no
  evolution" re-prompts the seed program; ShinkaEvolve §5 Best-of-N mutates the initial program; TTT-Discover §4 matches
  Best-of-N in LLM samples. The only no-LLM baselines found: Ellenberg et al.'s random-priority greedy proxy and
  Georgiev et al. §44.1's oracle puzzle. Our seed-only / parametric-mutation / random-grammar suite, matched in optimiser
  evaluations, is new for construction search.
- **C2 refiner erases structure.** Anecdotal prior signals only: Georgiev et al. abstract ("could likely also have been
  matched by more traditional computational or theoretical methods") and §6.3 (Boyer and Li's gradient methods);
  TTT-Discover §4.1.2 (Adam + LP did the work; p. 8 "Surprisingly, the Best-of-25600 baseline also improved upon the
  AlphaEvolve construction"); ShinkaEvolve (SLSQP + SA). Nobody measured structure quality before vs after refinement
  against random-structure controls: new, but needs more than one problem.
- **C3 search-program mode.** Same as AlphaEvolve's search mode (Georgiev et al. §1.3), which must be credited; ours
  budgets evaluations, not wall-clock, and adds a random-strategy control. The 6.4(b) number is new; the LLM-vs-random
  comparison is not yet run.
- **C4 saturation / failure decomposition.** Saturation is noted qualitatively (Georgiev §6.36, Ellenberg, ThetaEvolve);
  the noise-floor quantification and the ideation/implementation/selection decomposition were not found. ShinkaEvolve
  reports embedding-based novelty rejection HELPS: our text-filter failure is a counterpoint to discuss.
- **C5 small models, cheap hardware.** Established (ThetaEvolve: 8B to new bounds on 4 A6000; Ellenberg: $4 runs).
  Laptop/free-Kaggle + exact NTT certificates is engineering, not a scientific claim.

**Actions from the check:**
1. Report compute in BOTH metrics: optimiser evaluations (units) and LLM inference (tokens, GPU-seconds), so neither
   direction is hidden.
2. Before claiming "first": check the original FunSearch (Romera-Paredes et al., Nature 2024; the local PDF is Ellenberg
   et al.'s reimplementation) and ELM (Lehman et al., "Evolution through Large Models") for random or GP baselines.
   PDFs needed (network blocked here).
3. C2 on at least one more problem: the 6.5 structured mode (6.5s/6.5h) with a random-family control, and/or 6.2/6.3.
4. Frame the record as evidence the system is at the frontier, not as the paper's contribution; cite the live
   leaderboard with its date and the Arena paper's 1.4523.
5. Credit Georgiev et al.'s search mode explicitly in Section 3.
