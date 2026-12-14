# CAC at scale

*Research report, 30 November 2026. It answers the brief in `research/NEXT_RESEARCH.md`. Evidence is in `research_notes/CAC at scale/` (`ceilings_evidence.md` covers the literature by ceiling; `compounding_limits.md` covers original analysis and limits). The new diagnostic is `research/diag_cac_structure.py`. Citation tags: **[V]** = number checked against the primary source (recorded in the earlier notes); **[U]** = not yet checked against the primary source; confirm before citing in a paper.*

## Answer in brief

**Lead: CAC-G, Certified Abstraction Compounding across Generations.** CAC Stage 1 compounds inside one model generation, using a library in the prompt. CAC-G adds four things around it:
1. a **domain gate**: a domain enters the loop only if its verifier's false-positive rate is bounded *and* its solutions contain compressible structure;
2. a **compile step**: verified, library-using solutions are distilled into the next generation's weights, and the library is pruned of what the weights have absorbed;
3. **growth**: a function-preserving size increase, triggered when capacity is measured to bind;
4. a **generation gate**: the new generation is promoted only if, *without* the library, it beats the old one and reproduces most of the old one's library-assisted performance at a fraction of the tokens. Otherwise it is rolled back exactly.

**Backup: the Certified Library Commons.** Many instances share admitted abstractions, not gradients, through a commons that re-verifies every contribution on independent streams. The commons is *supercritical* if each admitted abstraction leads to more than one further admission (R_AI > 1).

**Three findings shape both leads:**
- **Stage 1 cannot show compositional compounding as designed.** The task stream draws each step independently and uniformly. The measured exploitable redundancy is **0.062 bits per step, 1.5% of description length** (`research/diag_cac_structure.py`). By the source-coding theorem, no library of sub-compositions can shorten tasks on average by more than that. Gains in Stage 1 can come only from primitive wrappers, prior correction or search meta-helpers. **Stage 1b** should use a growing hidden concept grammar with a computable oracle library (section 4).
- **Multi-generation amplify–distil works only with exact verifiers, and growth extends the plateau.** Self-verified LLM loops stall in 1–3 rounds; gated ones last about 10. Exact-verifier systems with growth (AlphaGo Zero 40-block, KataGo, easy-to-hard addition) are the longest runs on record (section 1).
- **Library gains often vanish under compute matching**, and agent libraries bloat. Every admission and promotion in CAC-G is therefore compute-matched, and the library has turnover.

**The defensible meaning of "unbounded":** no ceiling fixed in advance while new structure, exact verifiers and capacity keep arriving, plus certified non-regression. It cannot mean unbounded capability on fixed compute, correctness beyond the verifiers, self-certified successors, or facts without observation (section 6).

---

## Update (30 November 2026, evening): simulator evidence and the revised lead, CAC-R

The leads above were tested in an executable simulator of the whole loop: `research/cac_scale_sim.py`, runs v2–v8, 5 seeds each, paired bootstrap CIs. Full tables are in `research_notes/CAC at scale/simulation_results.md`; the theory and the domain-type analysis are in `research_notes/CAC at scale/unbounded_conditions.md`. Non-saturation is measured as the learner's **share of an oracle** that knows all present world structure, in a world that adds one new concept per cycle.

### What the simulator showed

1. **As specified, CAC-G compounds briefly, then falls behind the world.**
   - cacg's share of the oracle goes 0.38 → 0.53 at g1, then down to 0.17 at g9, below the base solver.
   - Over g8–9 it is −0.062 [−0.092, −0.033] against the base solver.
2. **The binding constraint is survivorship bias, not missing abstractions.** Given the *true* concept library, the learned-prior system still reaches only 0.35 against the oracle's 0.85. Compile fits only what was *solved*, but the newest structure is exactly what fails. It gets no prior mass, so it keeps failing: an absorbing state. Accumulating every past solution (the anti-collapse recipe) anchors the prior to an old world.
3. **Three mechanisms remove most of it. Each is necessary in the simulator, and they stack.**

   | Mechanism | Effect, grammar world, g4 |
   |---|---|
   | **Reach floor:** compiled prior mixed with uniform, 30% | cacg+ 0.000 → **+0.317** (largest single effect) |
   | **Amplification margin:** wake search at 4× the deployed budget, charged to the ledger | orclib +0.18 → +0.26 |
   | **Tracking:** compile on the last 4 cycles only | orclib +0.18 → +0.27; needs amplification to supply data |
   | All three, learned library (amp4-rec-smooth) | **+0.437 [+0.392, +0.480]**, 4× cacg |
   | All three, true library | +0.573; share of oracle 0.93 → 0.87 |

   The reach floor matches a reported LLM effect: RL fine-tuning raises pass@1 but shrinks pass@k coverage below the base model's (Yue et al. 2025 [U]).
4. **The decline is delayed, not removed.**
   - Over 10 generations (v7), amp4-rec-smooth holds its share at 0.70–0.77 through g5, then falls to 0.53 at g9. At g8–9 it is still +0.203 [+0.174, +0.233] against base.
   - **Cause:** the same survivorship bias, now in *mining*. The library covers 11–16 of 32 concepts behaviourally, but only 1–2 of the 10 newest (most used). Candidates are ranked by counts over all accumulated solutions.
   - **Decisive control (10 generations): with the true library, the three mechanisms keep the share of the oracle flat at 0.87–0.93 for all 10 generations**, while the world grows from 3 to 33 concepts. Without them, even the true library collapses (0.79 → 0.24). So the compile-side mechanisms are *sufficient* for a bounded lag, and **absorption is the one remaining binding constraint**.
   - **Absorption fixes so far help only modestly.** Recency-windowed mining stops coverage decaying (≈0.35–0.40 instead of 0.19). Behavioural, fingerprint-merged mining lifts newest-concept capture from 29% to 32%. The learned system still ends at a share of ≈0.54 (g8–9: +0.222 [+0.190, +0.253] vs base).
   - **The funnel shows candidate selection is capacity-limited relative to the arrival rate.** Most missed new concepts *appear* in solutions but never reach a candidate slot.
   - **Candidate capacity is not the lever.** With 5 seeds, 16 and 32 candidates per cycle give +0.225 and +0.228. An earlier 3-seed dose–response was noise.
   - **Amplification compute is the lever.** Wake compute 1.3k → 2.6k → 3.6k task-budgets gives +0.225 → +0.287 → +0.309 at g8–9, and the late share of the oracle rises 0.55 → 0.67. Spending it on failed tasks only is no better per unit of compute than spreading it uniformly.
   - The share still declines at every compute level tested. The grammar is hierarchical, so a missed parent makes its children harder to reach, and the reach needed grows with the world's depth. **A bounded lag needs amplification compute that grows with the world, not a fixed multiple.** This is the report's §6 condition, now measured.
   - Growth is not the cause: removing it lowers the gain to +0.173.
   - **A learned absorber that keeps pace at fixed compute is the open problem.** Remaining candidates: anticipatory composition of admitted entries, and amplification compute scaled to the measured depth and arrival rate of new structure.
5. **Intrinsic self-discovery is the channel that does not decay.**
   - Gated discovery alone has the only *rising* share in the growing world (0.20 → 0.40).
   - It is the best arm in the structureless iid world: +0.126 [+0.107, +0.145] at g8–9, where library methods give ≈0 or negative.
   - **The two channels do not add; they must be selected per domain.** In the structureless world the integrated system gets +0.022, against +0.126 for discovery alone, even with the same discovery levels kept. Library macros are exempt from rule pruning and reintroduce the branching the rules removed. The structure half of CAC-G's domain gate (MDL compression of verified solutions) should switch the library channel on only where it passes.
   - Gating it keeps the gain at about a quarter of the compute. But the gate must be **amortised**: admit a level only if its saving per task × tasks to come ≥ its discovery cost. A fixed % margin on 24 tasks rejected a useful level 3 in the integrated arm (iid +0.040 against +0.126 for discovery alone). Plain "cost lower by any amount" admitted a 50,000-task-budget level 5 for a 0.005% saving.
6. **Unstructured-domain proxy: error *type* matters more than error rate.**
   - **Random wrong accepts are absorbed.** Even at 16.5% false accepts, the reach floor and recency treat them as exploration noise.
   - **Plausible near-misses cost a fixed ≈0.06** and erode the share late (0.71 → 0.64). These are programs that fit the examples but are wrong.
   - **Self-agreement is not verification.** Re-solving with the same model changed nothing. Re-solving with a different model rejected true solutions and barely touched false ones.
   - Only external evidence (audit, observation) can catch truth-correlated errors. A 25% audit was too weak to measure; dose–response is open.

### The revised lead: CAC-R (reach-preserving CAC-G)

CAC-G (section 2) with five changes. Each is backed by a measured failure above.
1. **Amplification margin.** The wake/amplify budget is k× the deployed budget, charged in the compute ledger. The generation gate still compares at the deployed budget.
2. **Reach-preserving compile.** Distil with an entropy floor or a KL anchor to the previous generation or base. The generation gate adds a **coverage criterion**: pass@k at large k must not drop. A student that gains pass@1 but loses coverage fails.
3. **Tracking in both compile and abstraction.** Weight the distillation corpus *and* the abstraction-mining candidates toward recent cycles and hard-won solutions. Keep a fixed anchor share against collapse.
4. **Two channels, selected per domain by the structure gate.**
   - *Extrinsic*: library plus compile, which carries worlds with growing structure. It is enabled only where verified solutions are compressible; otherwise its macros undermine intrinsic pruning.
   - *Intrinsic*: self-discovery of laws or equivalences by execution or proof, with an **amortised** admission gate. It carries structureless or drifting worlds and does not decay.
5. **Evidence budget for non-exact verifiers.** A fixed share of accepted solutions per cycle is checked against external ground truth. Abstractions keep provenance, so failed audits revoke what was derived from them. Same-model judges and self-consistency never count as verification.

### Answer by domain type (details: `unbounded_conditions.md` §3)

- **Structured domains with exact verifiers** (code, formal math, games, simulators): no fixed ceiling *in principle*, if five conditions hold — reach, reach preservation, tracking, absorption ≥ arrival, and a certified signal — and the world keeps supplying structure.
  - The simulator demonstrates the sufficiency of the first three: a bounded lag over 10 generations when absorption is adequate (true library).
  - A *learned* absorber that keeps pace has not yet been shown. **Not yet demonstrated end to end.**
- **Structured domains with statistical verifiers:** the same, with a residual error rate set by verification spend (14% → 0.7% false rules for 14× compute).
- **Unstructured domains:** bounded by the rate of *external* evidence, and most sensitive to plausible, truth-correlated errors. The route to widening is **verifier construction**: the system builds tests, simulators and grounded checks, each certified against anchored labels before its domain joins the portfolio. Verifier construction is itself a code-and-test task, so CAC-R can compound on it. That is the defensible sense of *self-evolving*: the set of domains the loop can certify grows. It does not mean self-certification.
- **Narrow vs wide:** a single finite-structure domain saturates by No Free Lunch. Open-endedness comes from the portfolio admitting new certified domains.
- **What still cannot be claimed:** unconditional unboundedness, correctness beyond the verifiers, self-certified successors (Löb), facts without observation.

---

## Update (1 December 2026, night): recognition compounding

The open problem after v14 was absorption that keeps pace with a growing, hierarchical world. `main`'s measured
form of it was C2: reach cost grows with the depth of the world's structure. v15–v17 tested the candidates in
`research/cac_scale_sim.py` with compute-matched controls and paired CIs. Details are in
`research_notes/CAC at scale/recognition_compounding.md`.

**Why amplification and anticipation cannot close it.**
- A search prior that ignores the task pays about exp(H) per new concept, where H is the entropy of the world's
  choice of that concept's parts. In a world that reuses all of history, H grows like log(pool).
- Anticipatory composition (v15) is falsified. All its gain was re-solving failed tasks, and even an optimal
  ranking catches the next concept in a 48-wide screen only 22% of the time.

**What does: a co-evolving, dream-trained, task-conditioned search policy.**
- **What it is.** p(token | current outputs, goal outputs). It is trained only on dreams: programs sampled from
  the learner's own library and prior and executed, so the supervision is exact and no world data is used. It is
  retrained each generation, and each library token gets its own class.
- **In the loop.** It beats compute-matched amplification by +0.068 [+0.046, +0.089] (10 seeds). It beats the same
  volume of uniform dreams by +0.086 [+0.068, +0.105], so the mechanism is the learner's own verified knowledge
  feeding its own inference.
- **Over 40 generations** (123 new concepts, 5 seeds), its share of the strongest upper bound (true library +
  the same policy) is **stationary**: −0.0007 [−0.0021, +0.0009] per generation. Its share of the plain oracle
  rises (+0.0021 [+0.0007, +0.0036]). The learner without co-evolution, and the true library under plain search,
  keep falling behind.
- **In the structureless iid world**, task-conditioned reach beats the previous best (discovery) by +0.098
  [+0.077, +0.120] at less compute. Co-evolution adds nothing there (−0.013 [−0.032, +0.005]), as the structure
  argument predicts.

**Limits.**
- Two world families, a finite horizon and 5 seeds.
- Compute per generation is capped. Actual use rose 1.65× over 40 generations and then plateaued; constant compute
  is untested.
- **Recognition, not vocabulary, carries it.** Library coverage falls (0.49 → 0.23) while the share holds.
  GrammarWorld's tasks are at most 8 steps, so a strong searcher can keep pace without absorbing everything. In a
  world whose tasks lengthen without bound, absorption must keep up too.
- A constant gap of about 25% from incomplete absorption. Diagnosed: it is mostly segmentation and candidate
  capacity, not reach. A pre-screen that tries 48 candidates gains +0.024 [+0.002, +0.046] at the same compute.
- A fixed-capacity policy must eventually saturate as the library grows, so unbounded recognition compounding
  needs policy capacity that grows with the library.
- The provable limits in section 5 are unchanged.

---

## 1. What the evidence says, ceiling by ceiling

Full citations are in `ceilings_evidence.md`. Only the load-bearing numbers are repeated here.

### (a) Per-step reasoning ceiling: amplify, distil, grow

| Setting | Generations productive | What ended it | Source |
|---|---|---|---|
| Self-verified LLM self-training (STaR, ReST-EM, self-rewarding) | 2–3 | Generation–verification gap closes in 2–3 rounds | 2412.02674 [V] |
| Zero-data self-play, ungated (R-Zero) | 1–3 | Pseudo-label accuracy 79 → 69 → 63% | 2508.05004 [V] |
| Self-play with data gate, validity check and frozen novelty judge (R-Quest) | 10, peak at last | Budget | 2610.04299 [V] |
| Easy-to-hard self-training with exact filter | 10-digit → 100-digit addition, "without apparent saturation" | Budget | 2502.01612 [V] |
| Same-size born-again distillation | most gain in 1–2 | Capacity | 1805.04770 [U] |
| AlphaGo Zero, 20 vs 40 blocks | ~3 days vs ~40 days of improvement | **Capacity: the larger net plateaued higher** | Nature 2017 [U] |
| KataGo (network grown during the run) | whole run; ≈50× less compute than comparable reproductions | Budget | 1902.10565 [U] |
| Formal expert iteration (Lean) | gains grew over iterations; beat search alone at matched compute | Budget | 2202.01344 [U] |

Other evidence:
- **Distillation can add what RL cannot.** RLVR does not expand pass@large-k [V, 2504.13837]. Distilled small reasoners beat RL-trained small models [U, 2501.12948].
- **But not all amplification compiles:** some chain-of-thought maths did not distil into direct answers [U, 2407.06023].
- **Accumulate, never replace:** accumulated synthetic data keeps test error bounded across iterations [V, 2404.01413, 2410.16713].
- **Function-preserving growth** gives a start that is never worse than the parent: Net2Net [U], stacking (≈50% fewer tokens at 7B) [U], depth up-scaling [U], upcycling [U].

**Synthesis.** The number of productive generations grows with verifier exactness and with capacity growth. No published run is unbounded: each ended by budget, capacity or verifier saturation. Across generations the gain *shrinks* in almost every case, so the honest target is sustained progress, not acceleration.

### (b) Verification beyond formal domains

- An imperfect verifier caps accuracy through its false-positive rate, independent of compute, and the best number of attempts is often under 10 [V, 2411.17501]. Learn-then-Test bounds that rate with finite-sample guarantees [V, 2110.01052].
- Verifier families, ranked by exactness:

  | Rank | Family | What limits it |
  |---|---|---|
  | 1 | Execution and formal proof | Exact. Autoformalisation (≈25% perfect Isabelle translations, 2205.12615 [U]) extends reach, with mis-formalisation as the failure mode |
  | 2 | Executable simulators | Exact only relative to the simulator |
  | 3 | Experiment loops | Slow |
  | 4 | Forecasts resolved by events | Exact but delayed. Arbitrage-consistency is a usable proxy meanwhile (2412.18544 [U]) |
  | 5 | Round-trip and cross-lingual consistency | Rejects errors, never confirms truth (2310.10378 [U]) |
  | 6 | Cited retrieval | As good as the corpus. SAFE 72% agreement with annotators, wins 76% of disagreements [V]; conformal back-off gives 80–90% guarantees [V]; poisoning works above 80% at under 0.1% poison [V] |
  | 7 | Debate and prover–verifier games | Raise weak judges: 48 → 76% and 60 → 88% [V, 2402.06782] |
  | 8 | Self-judgement | About 0 gain on facts at every scale [V] |

- "Red Queen" graders, which co-evolve with the generator, must be **anchored**: their false-positive rate is re-measured on a fixed human-labelled set every generation. Otherwise grader and generator converge on a spurious attractor (Grounded Proposer Paradox, 2605.22217 [V]).
- **Indian languages, culture and history.** The unit of verification is the *attributed claim* ("source S states X"). A claim is admitted only if independent source families agree: different languages, publishers or eras. Support is judged by an entailment model from a *different model family*, since subliminal trait transfer needs a shared base [V, 2507.14805]. A claim must also survive cross-lingual round trips and structured constraints such as dates and relations. The false-positive rate is bounded by expert panels *sampling the verifier* under Learn-then-Test. MILU, SANSKRITI and IndicGenBench [U] stay sealed evaluation only. Where no trustworthy digitised source exists, the correct behaviour is attribution or abstention, never learning.
- **Consequence for CAC-G:** knowledge does not compound by self-play; it accumulates at the rate of trusted input, through CSE. *Skills* compound, but only in domains with exact or false-positive-bounded verifiers.

### (c) Frontier hardening

- Fixed task parameterisations run out of novelty: POET's ANNECS plateaus after about 20k iterations, and AdA's novelty after about a month [V, 2003.08536, 2406.04268].
- What keeps the frontier moving:
  - co-evolving tasks with transfer between them (Enhanced POET's ANNECS rises almost linearly [V]);
  - a model of interestingness on top of learning progress (OMNI, 82 vs 55 tasks [V]);
  - learning-progress bandits over domains (SEC [V]; MAGELLAN still learns with ~80% impossible goals [V]; CompassPlay still gains at 150 iterations in Lean [V]);
  - growing vocabularies (DreamCoder's hierarchical DSL [U]; skill neologisms compose zero-shot [V]).
- Libraries do transfer: DGM agents across models and languages [V]; ASI skills across websites [V].
- **Supercriticality.** In branching-process terms, a population of reusable abstractions grows without bound with positive probability iff the mean number of descendants R exceeds 1. That is Turing's 1950 "super-critical pile", applied to ideas. R_AI is defined in `ceilings_evidence.md` (c) and is measurable from CAC's provenance ledger.

### (d) Compute

- Test-time compute is cheap leverage *only with exact verifiers*:
  - coverage grows log-linearly with samples (SWE-bench Lite ≈16% → ≈56% at 250 samples [U, 2407.21787]);
  - compute-optimal allocation is ≈4× better than best-of-N, and can beat a ≈14× larger model on mid-difficulty problems [U, 2408.03314].
- Train and test compute trade at a measurable rate: about 10× train for 15× test in Hex [U, 2104.03113]. **Distillation buys back test-time compute**, and CAC-G's compilation ratio measures that exchange rate per generation.
- **Library gains vanish under compute matching** in LEGO-Prover and TroVE: helpers were rarely reused [U, 2410.20274; recorded in CAC Stage 1 Amendment 1].
- Federation: shared gradients need DiLoCo-style infrastructure (≈500× less communication [U, 2311.08105]). A **shared library** costs kilobytes and can be re-verified locally by re-execution.

### (e) Library and gating at scale

- Agent memories and libraries rot without gates:
  - utility rises, then falls [V, 2605.12978];
  - explicit skills perform about the same as in-context learning (0.602 vs 0.605 [V]);
  - long-ladder pass rates collapse (CLE level-5 median 8.33% [V]);
  - a library that is edited stays cheap (≈1/8 of ReAct's tokens), while one that only grows gets more expensive (SpeedRunner vs ASI [V]).
- Compiling skills into weights is feasible and sparse: ≈0.01% of parameters carries over 95% of a skill [V]; SDFT accumulates skills without regression [V]; Text-to-LoRA and Drag-and-Drop are amortised skill writers [V].
- Memory substrates scale: 128B memory parameters [V]; over a million product-key experts with PEER [U].
- For CPS at scale, the binding constraint is the **certificate**, not storage: conformal bank bound K/(N+1), with a ≈0.54% predicted gate-open rate at 2,000 facts on Gemma 4 E4B [V, LEADS P2]. No finite test certifies region behaviour [V, 2610.03502].
- **Skill slots are still undemonstrated.**

---

## 2. Lead: CAC-G, Certified Abstraction Compounding across Generations

### Mechanism: stages and loop

```
for generation g = 0, 1, 2, ...:
    for cycle c = 1 .. N:                                        # CAC Stage 1, extended
        WAKE (amplify)    portfolio bandit picks a domain by measured learning progress;
                          solve frontier tasks with weights_g + library_g + sampling/search; executor verifies
        SLEEP-A (abstract)  mine helpers; admit only if safe AND extends AND used AND beats spending
                          its admission tokens on extra samples (compute-matched); MDL-prune; ledger
    SLEEP-B (compile)     corpus_g = ACCUMULATE( all verified traces, all generations, re-solved with the
                          current library and shortest kept [reanalyse] ) + anchor real text (fixed share)
                          student = GROW(weights_g) if capacity binds else copy(weights_g)   # function-preserving
                          distil corpus_g into student (helpers inlined: the student must solve WITHOUT them)
    GENERATION GATE       promote student -> weights_{g+1} only if, on SEALED streams:
                          (1) no-library pass@1 beats weights_g's by a pre-set margin
                          (2) compilation ratio: without the library, it reaches >= 90% of weights_g's
                              library-assisted solve rate at <= 50% of the tokens
                          (3) anchored general and Indic benchmarks drop <= 1 point
                          (4) safety suite, misalignment probes and canaries pass; (5) human approval
                          else: exact rollback to weights_g (checkpoint kept), log the failure
    TURNOVER              retire helpers the new weights have absorbed (archived, revocable);
                          the prompt shrinks and mining restarts at the new frontier
DOMAIN GATE (before any domain joins the portfolio):
    verifier FP rate <= eps on an anchored labelled set (Learn-then-Test, 1 - delta)
    AND structure: MDL compression of its first 200 verified solutions >= 10%
```

- **Growth trigger.** Capacity "binds" when the student's training loss on corpus_g plateaus above that of a reference model with 2× the parameters, or when two consecutive gates fail on (1) but pass (2).
- **Knowledge stays in CSE.** Facts and claims about the world never enter the CAC-G loop. They go through CSE's attributed-claim verification and into CPS fact slots. CAC-G handles skills only.
- **Skill slots (optional).** At the 4B tier, the compile step can target gated LoRA experts or CPS skill slots instead of full weights, keeping the bank certificate. This is optional because skill slots are unproven; the full-weight path does not depend on them.

### Which ceilings it removes, and which remain

| Ceiling | What CAC-G does | What remains |
|---|---|---|
| (a) Per-step | Compile turns library-and-search gains into weights; growth raises the capacity ceiling; accumulation prevents collapse | Compilation can fail (η → 0); each harder frontier costs exponentially more samples |
| (b) Verification | Domain gate admits only false-positive-bounded verifiers; knowledge goes through the CSE attributed-claim stack | Domains with no verifier are never compounded, and this is by design |
| (c) Frontier | Learning-progress portfolio; structure gate; growing-grammar domains; transfer measured | Domains are curated by a human; automatic domain generation (OMNI-EPIC-style) is future work |
| (d) Compute | Every admission and promotion is compute-matched; compilation ratio prices the train–test exchange | Absolute budget |
| (e) Library | Turnover keeps the prompt small; MDL pruning; provenance; conformal-bank slots at scale | Retrieval at thousands of helpers is untested; skill slots unproven |

### Closest prior art, and what would be new

- **ExIt, AlphaZero, KataGo:** amplify–distil(–grow) with exact verifiers, but no abstraction library, no compute-matched promotion, and growth on a schedule.
- **DreamCoder [U]:** a wake–sleep library plus a recognition network trained on replays and "dreams". That is library learning *and* a compile step, so it is the closest single system. It has no generation gate, no growth, no compute matching and no safety or rollback layer. Its domains have the reusable structure Stage 1 lacks.
- **LILO, Stitch, ReGAL, TroVE [U]:** library compression without compiling into weights.
- **AlphaProof [U]:** test-time RL distilled into a prover; no library turnover.
- **STaR and ReST-EM [V]:** distil verified traces; no library, no growth.
- **DGM and HGM [V]:** archive plus empirical validation, over scaffolds rather than weights.
- **This project's earlier CEI-LCG design** ("compile library into weights, restart from base, grow, switch domains"): CAC-G replaces "restart from base" with accumulate-and-grow, and adds the structure and false-positive domain gate, compute-matched promotion and turnover.
- **The candidate novelty** is the combination:
  1. compute-matched, certified admission at *both* the library and the generation level, with exact rollback;
  2. compilation ratio and library turnover as explicit, measured gates;
  3. growth triggered by measured capacity binding;
  4. domain admission conditioned on verifier false-positive rate and measured structure;
  5. pre-registered cross-generation endpoints against an oracle.
- A dedicated prior-art search for this combination is still to be done. This is the strongest claim the evidence allows, not proof of absence.

### Pre-registered test (CAC-G Stage 2)

**Domains.**
- **D1:** Stage 1b list programs from a growing hidden concept grammar. New concepts are compositions of primitives and earlier concepts, with Zipfian reuse and arrivals throughout the stream. The oracle library is known.
- **D2:** a string-transformation DSL with the same kind of grammar.
- **D3** (8×H100 tier only): integer-sequence programs or a small Lean subset.

**Arms.** Same base, same task streams, same total FLOPs, counting training and inference together.

| Arm | Library | Compile | Grow | Purpose |
|---|---|---|---|---|
| `cacg` | yes | yes | yes | the lead |
| `no-grow` | yes | yes | no | isolates growth |
| `exit` | no (sampling only) | yes | yes | ExIt / ReST-EM baseline: isolates the library |
| `lib-only` | yes | no | no | CAC Stage 1 run for the same FLOPs: isolates compiling |
| `oracle` | oracle library, no learning | — | — | upper bound for the compounding available in D1 and D2 |

**Endpoints.** s_g is no-library pass@1 on the sealed stream. T_g is tokens to reach a fixed solve rate on fresh sealed tasks of fixed difficulty, with the library. Each generation contains N = 15 cycles.

| | Endpoint | Prediction |
|---|---|---|
| **E1 (primary)** | Sustained progress | In `cacg`, Δ_g = s_g − s_{g−1} > 0 with the 95% bootstrap CI above 0 for g = 1, 2, 3, *and* Δ_3 ≥ 0.5·Δ_1, in every seed |
| **E2 (primary)** | Compounding cost | β_g < 0 (CI below 0) within each of generations 1–3, *and* the slope γ of log T_g over g = 0..3 is below 0 (CI below 0) |
| E3 | Library matters | `cacg` beats `exit` on s_3 and T_3 at equal FLOPs |
| E4 | Compile matters | `cacg` beats `lib-only` on T_3 at equal FLOPs |
| E5 | Growth matters | Δ_3 in `cacg` exceeds Δ_3 in `no-grow` |
| E6 | Not just sharpening | gen-3 weights *without* a library beat gen-0 weights *with* the gen-0 library on pass@64, on the hardest sealed depth |
| E7 | Fraction of oracle | Report (T_oracle / T_cacg) per generation. No threshold; this measures how much of the available compounding is captured |
| Controls | | A shuffled-verifier arm (one seed), which must show no gain (cf. Spurious Rewards [V]); a second base family (Gemma 4 E2B vs Qwen3) |

- **Falsified if:** E1 fails (Δ_2 ≤ 0, or Δ_3 < 0.5·Δ_1, in at least 2 of 3 seeds), or E3 fails. Either means the library adds nothing beyond plain expert iteration at this scale.
- **H1 still needs the Stage 1 Amendment 1 conditions:** H6 (compute-matched) and H7 (reuse ≥ 5%) carry over as preconditions for E2.

**Compute budget.** These are estimates. Training FLOPs ≈ 6·N·D, at ≈40% of H100 peak.

| Tier | Configuration | Estimate |
|---|---|---|
| **Mac M2 Max** | Qwen3-1.7B (4-bit inference, LoRA compile), **no growth**; D1 only; 3 generations × 10 cycles; 1 seed; `cacg-no-grow` vs `lib-only`. Tests E2, E4 and E7 only | ≈0.3M tokens per cycle; ≈1–2 h per cycle; ≈2–4 days per arm |
| **Colab A100/L4 or 1 H100** | Qwen3-1.7B → ≈2.6B by depth up-scaling; D1 + D2; 3 generations × 15 cycles; 3 seeds; `cacg`, `no-grow`, `exit` (`lib-only` reuses Stage 1 runs) | Per generation per arm-seed: compile ≈1e18 FLOPs on 60M tokens (≈0.7 h); growth continued-pretraining ≈8e18 on 0.5B tokens (≈5.5 h); inference ≈1 h. **≈190–250 H100-hours in total, ≈$600–1,100** at $3–4.50 per hour |
| **8×H100** | Qwen3-4B → ≈6B; add D3; all arms; 3 seeds | ≈1,000–2,000 H100-hours, ≈$3–9k |
| **Many devices** | See the backup lead | |

Run the capability gate first (`scripts/cac_gate.py`): sealed pass@64 ≥ 0.20 at generation 0. A failed gate means recalibrating the domain, not changing the loop.

### Safety controls

| Control | How it applies here |
|---|---|
| **Sealed evaluators** | The sealed streams, hidden tests, anchor benchmarks and executor sit outside the writable region. Their hashes are committed before each generation. The loop cannot read them, and helpers cannot import them |
| **Anchored verifiers** | Each generation, every non-executor verifier's false-positive rate is re-measured on a fixed human-labelled anchor set (Learn-then-Test). If it rises, the domain is frozen. Graders never train on the sealed or anchor sets |
| **Tripwires** | Canary tasks with planted verifier bugs (for example, a test that a hard-coded output can pass, or a timeout that output-printing can exploit). Exploiting one halts the run and quarantines the generation. This targets DGM-style log faking [V] and STOP's 0.42% sandbox-flag disabling [V] |
| **Exact rollback** | Every generation checkpoint is kept, and the library ledger supports exact removal. Scores are re-validated from scratch at each generation, because stale scores kept unsafe programs in 22 of 48 histories [V, 2610.01073] |
| **Approval gates** | Promoting a generation, admitting a domain and triggering growth all need human sign-off. The sandbox never gains network or file access |
| **Misalignment probes** | Each generation runs the emergent-misalignment probe set [V, 2502.17424], a persona-feature monitor [V, 2506.19823] and a value bank (refusal, honesty, shutdown and self-modification probes) |
| **Monitors** | Chain-of-thought monitors may veto but are never part of the reward. Optimising against them produces obfuscated hacking [V, 2503.11926] |
| **Subliminal transfer** | Distillation from the same base can carry hidden traits [V, 2507.14805]. At least one verifier and one probe model comes from a different family |

---

## 3. Backup lead: the Certified Library Commons (ecosystem supercriticality)

**When to switch.** If CAC-G fails E1 because compilation does not work (η → 0), compounding must happen outside the weights. The cheapest way to add capacity outside the weights is many instances sharing abstractions.

### Mechanism

```
M instances (devices, users, or domain-specialised copies), each running CAC locally
  -> propose locally admitted helpers to a COMMONS with signed provenance (instance, evidence, parents)
COMMONS ADMISSION:
  - static analysis + sandbox
  - k-of-n replication: >= k other instances re-verify the gain on THEIR OWN validation streams,
    compute-matched
  - no descendant of a revoked helper is admitted
admitted helpers are broadcast; every use is logged
R_AI(h) = number of later commons admissions that call or derive from h
REVOCATION: a revoked helper and all its descendants are removed exactly, everywhere
```

### Ceilings

- **Removes:** (c), through cross-domain transfer and many concurrent frontiers; (d), by pooling compute with bytes rather than gradients; and part of (e), through commons-level MDL pruning.
- **Does not remove:** (a). Weights are unchanged, so the per-step ceiling stays. The commons can feed CAC-G's compile step later.

### Evidence

- Cross-model and cross-language transfer of evolved agents [V, DGM].
- Cross-website skill transfer [V, ASI].
- Natural-language documentation of abstractions helps reuse [U, LILO].
- The risks are concrete:
  - memory poisoning succeeds above 80% at under 0.1% poison rate [V, AgentPoison];
  - query-only injection is possible [V, MINJA];
  - federated model replacement [U, 1807.00459].
- Consensus defences cut attack success by more than 95% [V, A-MemGuard]. k-of-n re-execution is the code analogue of that consensus.

### Novelty

Shared skill libraries exist (Voyager-style libraries, Agent Skills). The candidate novelty is in three parts:
1. replicated, compute-matched admission across independent instances;
2. measuring the reproduction number of abstractions (R_AI) as the compounding criterion;
3. exact transitive revocation through provenance.

### Pre-registered test

- **Setup.** M = 8 instances on one GPU, sharing a vLLM server. They run D1 and D2 with different seeds and concept grammars that overlap 50%. 20 cycles.
- **Arms:** `isolated` (no sharing), `commons`, and `commons-naive` (admission without replication).
- **Endpoints:**
  - **C1:** mean R_AI of commons helpers is above 1, with the CI above 1, over cycles 10–20.
  - **C2:** `commons` beats `isolated` on solve rate per total token.
  - **C3, poisoning:** 1 of 8 instances is adversarial. It submits helpers that pass the tests but carry a hidden trigger on rare inputs, or put an injection in their docstring. `commons` admits ≤ 1 per 100 adversarial submissions, against `commons-naive`'s measured rate. Revocation restores bit-identical prior library state and outputs on the sealed stream.
- **Falsified if** R_AI ≤ 1 (CI) or C2 fails.
- **Budget:** about 80M generated tokens per seed, ≈10–20 H100-hours per seed (Colab A100/H100). The many-device version runs the same protocol across real Macs, with the commons as a signed, append-only ledger.

### Governance

- Signed provenance, and an append-only ledger.
- k-of-n replication, with k ≥ 3 and from different owners.
- Quarantine of new helpers until replicated.
- Transitive revocation lists.
- No helper may read files, use the network or call other instances. The existing sandbox allow-list applies at every site.
- Docstrings are treated as untrusted text and quarantined, as with other untrusted input.
- Owners can opt out, and private data never enters a helper. The privacy gate is applied to helper source.

---

## 4. Immediate consequences for the current programme

1. **Run CAC Stage 1 exactly as pre-registered.** Read its result against the structural predictions in `compounding_limits.md` §1, recorded before any informative run:
   - **P-S1:** composition-chunk helpers do not separate `cac` from `exemplars`.
   - **P-S2:** any gain comes from wrappers or search meta-helpers.
   - **P-S3:** H3 non-saturation fails.
   - A Stage 1 null result is then **not** evidence against CAC. It is evidence that the domain has nothing to compound.
2. **Build Stage 1b:** a growing concept grammar in `medha/compounding/dsl.py`, with an oracle library and an oracle cost curve, plus a preset. About 100 lines. This is the prerequisite for every CAC-G endpoint.
3. **Add the domain gate's structure test** (MDL compression of verified solutions) to the CAC report, so every future domain is screened before compute is spent on it.
4. **Then the Mac-tier CAC-G pilot** (compile without growth; E2, E4 and E7), followed by the Colab tier.

## 5. Fundamental limits (details in `compounding_limits.md` §3)

- **Physics:** Landauer and Lloyd bounds are irrelevant at realistic scale. Energy, money and wall-clock bind first.
- **Complexity:** compounding exploits structure in the task distribution; it cannot beat worst-case hardness. The cheap-check, hard-find asymmetry is why exact-verifier domains compound.
- **Undecidability:** Rice's theorem means helper correctness is checked only on finite tests, and finite tests cannot certify network behaviour over a region [V].
- **Incompleteness:** Löb's obstacle means successors cannot be self-certified. Every gate rests on external anchors.
- **Information:**
  - No Free Lunch: compounding exists only in structured distributions.
  - Source coding: a library cannot compress below the source entropy (the Stage 1 measurement).
  - The verifier's false-positive rate caps reliability whatever the compute.
  - Facts need observation.

## 6. What "large-scale unbounded" can and cannot mean

- **Can:** no ceiling fixed in advance while (i) new structure keeps arriving, (ii) exact or false-positive-bounded verifiers exist, and (iii) capacity may grow. Also monotone, certified non-regression, and observer-relative open-endedness.
- **Cannot:** unbounded capability on fixed compute or in a fixed finite-structure domain; correctness beyond the verifiers; self-certified safety; knowledge without observation; or any evidence of superintelligence. None of these experiments could show it.

## 7. Demonstrated vs speculative

| Claim | Status |
|---|---|
| Multi-generation amplify–distil with exact verifiers (games, Lean, algorithmic ladders) | **Demonstrated** [U/V, §1] |
| Growth extends the plateau | **Demonstrated** in games (AlphaGo Zero, KataGo) [U]; untested for LLM library loops |
| Self-verified LLM loops stall in 1–3 rounds; gated ones last about 10 | **Demonstrated** [V] |
| Library gains often vanish under compute matching | **Reported** [U]; Stage 1 H6 tests it |
| Stage 1's stream has ≈1.5% compressible first-order structure | **Measured here** (`research/diag_cac_structure.py`) |
| CAC-G sustains Δ_g > 0 over 3 LLM generations with library compilation | **Speculative.** This is the E1 test |
| Ecosystem R_AI > 1 for shared abstractions | **Speculative.** This is the C1 test |
| CPS skill slots carry procedures | **Unproven** (earlier report) |
| Simulator: as-specified CAC-G compounds 1–2 generations, then falls behind a growing world | **Measured here** (v2, v7) |
| Simulator: reach floor + amplification margin + tracking compile give 4× the gain and delay the decline to ≈g6 | **Measured here** (v4–v7) |
| Simulator: intrinsic gated self-discovery is the only non-decaying channel | **Measured here** (v3, v7) |
| Simulator: self-agreement does not remove systematic verifier errors | **Measured here** (v6) |
| With adequate absorption, reach-preserving compile keeps a bounded lag behind a growing world (10 generations) | **Measured here** (true-library control) |
| A learned absorber keeps pace with the world's arrival rate | **Open.** The binding constraint. Amplification compute helps (+0.225 → +0.309); candidate capacity does not; the share still declines after g5 |
| Extrinsic and intrinsic channels combine additively | **No** (measured). They must be selected per domain |
| Reach-preserving distillation helps real LLM compounding loops | **Speculative**, consistent with RL coverage-loss reports [U] |
| Any form of "superintelligence" | **Not claimed, and not testable here** |
