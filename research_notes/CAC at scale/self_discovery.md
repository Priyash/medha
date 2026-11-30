# Self-discovery at scale: what compounds without data

*Research notes, 30 November 2026. Tags as in `ceilings_evidence.md`: [V] = checked against the primary source, [U] = not yet checked. Measurements marked **[M]** were made here and are reproducible with the named script.*

## The distinction that decides "unbounded"

A self-improving system can compound on two different kinds of structure.

| | Extrinsic structure | Intrinsic structure |
|---|---|---|
| What it is | Regularities in what the world presents: which programs, facts and tasks recur | Truths about the system's own language and domain: equivalences, identities, invariants, theorems |
| How it is found | From data: mined from verified solutions (the CAC library) | By self-play with exact execution or proof. **No external data needed** |
| Bounded by | The world's redundancy rate. A library cannot compress below the source entropy | The cost of exploring one's own language, which grows with depth |
| Stage 1 value | ≈0.06 bits/step, 1.5% [M, `diag_cac_structure.py`] | 37% of 2-step, 69% of 3-step, 87% of 4-step, 95% of 5-step and 98.3% of 6-step programs are behaviourally redundant [M, below] |
| "Unbounded"? | Only if the world keeps presenting new structure | In rich domains, yes in principle: there is always a next level of equivalences or theorems. Each level costs more to explore |

## Measured: intrinsic structure grows faster than geometrically with depth [M]

`research/cac_scale_sim.py` (`Discovery`) runs the 23 CAC primitive steps on 32 reachable states, the outputs of random 0–2-step programs on task inputs. Programs are enumerated in shortlex order, extending only canonical (behaviourally new) programs.

| Program length L | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Canonical (distinct-behaviour) programs | 23 | 331 | 3,783 | 37,177 | 319,977 | 2,477,279 |
| All programs, 23^L | 23 | 529 | 12,167 | 279,841 | 6,436,343 | 148,035,889 |
| **Canonical fraction** | 1.00 | **0.626** | **0.311** | **0.133** | **0.050** | **0.0167** |
| Effective branching factor b_eff = canonical^(1/L) | 23 | 18.2 | 15.6 | 13.9 | 12.6 | 11.6 |
| Share kept per extra level | — | 0.63 | 0.50 | 0.43 | 0.37 | 0.34 |

- Seeds 0 and 1 agree to 3 decimals. L = 6 was counted with the cheap probes only (no confirmation pass); at L = 4 confirmation changed the fraction by only 0.005.
- **No plateau through six levels.** The share kept per level itself falls, roughly as 0.94·L^−0.56, so the search-space saving grows faster than geometrically: 20× by length 5, **60× by length 6**.
- **Discovery is cheaper than brute force on one deep task.** Finding every length-6 rule costs about canonical(5) × 23 ≈ 7.4M executions on 32 states. Exhaustively searching one length-6 task costs up to 148M programs on 4 examples (≈74M on average). In state-steps that is ≈237M for all of discovery against ≈296M for *one* average brute-force search, so discovery breaks even in under one deep task, and every later task reuses the rules for free.
- **The structure is a property of the operator algebra, not of vocabulary size** [M, `research/diag_selfdiscovery_scaling.py`]. Over random subsets of 10–23 primitives, the canonical fraction at L = 4 is 0.13–0.16 and b_eff/vocabulary ≈ 0.6. Only very small vocabularies (6 primitives: 0.27) are less redundant.

## Measured: self-discovery hits the verification ceiling, and confirmation buys it back [M]

Equivalences found by execution are statistical: they agree on finitely many states.

| Confirmation states (second pass) | 0 | 128 | 512 |
|---|---|---|---|
| False-rule rate on 1,000 fresh reachable states | 14.1% | 2.3% | **0.7%** |
| Canonical fraction at L = 4 | 0.133 | 0.137 | 0.138 |
| Discovery compute (units) | 0.38M | 1.6M | 5.4M |

(L ≤ 4, seed 0.) This is the false-positive ceiling (Stroebl et al. [V]) in miniature: a cheap verifier admits wrong laws, and **checking only the collisions** cuts false positives 20× for 14× the compute while barely changing the structure found. Ruler-style systems do the same thing at scale: enumerate, fingerprint by execution, then validate candidates with more inputs or SMT (see prior art below).

## Prior art for self-discovered structure [U unless marked]

- **Superoptimisation.** Massalin 1987 enumerated machine-code sequences for the shortest equivalent. STOKE (Schkufza, Sharma & Aiken 2013) used stochastic search with test-then-verify. Souper (LLVM) synthesises peephole optimisations. *Lesson:* enumerate, fingerprint, then verify formally scales to real instruction sets, and the rules found are reused across all programs.
- **Rewrite-rule inference.** Ruler (Nandi et al., OOPSLA 2021) and Enumo (Pal et al. 2023) enumerate terms, group them by characteristic vectors on sample inputs, and validate by SMT or fuzzing. They produced smaller, more general rulesets than some hand-written ones. egg / equality saturation (Willsey et al., POPL 2021) applies such rules efficiently. *This is the closest prior art to the `Discovery` mechanism.*
- **Observational equivalence in program synthesis.** TRANSIT (Udupa et al., PLDI 2013) and EUSolver (Alur et al. 2017) prune enumeration by behaviour on examples. It is per-task and unsound with respect to hidden tests. The global, confirmed rules here are task-independent, so they transfer across tasks.
- **AlphaCode** (Li et al., Science 2022): clusters about a million samples by behaviour on generated inputs to pick 10 submissions. This is evidence that *LLM samples are highly redundant behaviourally*, and that behaviour fingerprints are the right deduplication key.
- **Automated discovery systems.**
  - AM and Eurisko (Lenat 1976–83) rediscovered concepts such as primes, then stalled. Lenat & Brown 1984, "Why AM and EURISKO appear to work", attribute both the success and the stall to the representation (Lisp) matching arithmetic but not later domains. **Representation growth is the bottleneck for self-discovery.**
  - Graffiti (Fajtlowicz) generated conjectures in graph theory. The Ramanujan Machine (Raayoni et al., Nature 2021) generated continued-fraction conjectures.
  - FunSearch (Romera-Paredes et al., Nature 2023) and AlphaEvolve [V] use LLMs with exact evaluators. AlphaTensor and AlphaDev (Nature 2022, 2023) are RL with exact correctness.
  - All succeed where an **exact evaluator** exists.
- **Library learning with refactoring.** DreamCoder's version-space refactoring finds equivalent rewrites of solutions before compressing. LILO and Stitch handle compression. Lean's `simp` sets and Mathlib are a human-built, compounding body of rewrite lemmas. LEGO-Prover's lemma library was rarely reused (Berlot-Attwell et al. 2024).
- **Intrinsic motivation.** Schmidhuber's compression progress [V, `open_endedness_curiosity.md`] treats discovered regularities as intrinsic reward, and learning progress ignores both the trivial and the unlearnable [V]. In the measurement above, the canonical fraction is a direct, exact compression-progress signal for the agent's own language.

## What this implies for an LLM-based Medha

1. **Sample deduplication.** An LLM sampler wastes samples on behaviourally equivalent programs (AlphaCode). Confirmed rules plus behaviour fingerprints give dedup before verification, saving verify compute, and a *canonicalisation target*. Distilling "emit the canonical form" into the generator lowers sample redundancy in the same way b_eff falls in enumeration.
2. **Library canonicalisation.** Mining chunks from canonicalised solutions stops one reusable abstraction from being split across equivalent surface forms. That raises reuse counts, which the Berlot-Attwell failure mode lacks.
3. **Domains where this is unbounded in principle:**
   - mathematics (Lean: lemmas are rules, and `simp` is the pruning);
   - code (refactorings, peephole rules, API equivalences);
   - algebraic or physical simulators (conservation laws and symmetries as invariants).
   - In each, an exact checker exists, and deeper levels keep yielding new laws.
4. **Where it does not apply:** facts about the world. Self-play cannot discover which historical claim is true. That remains CSE's job, through attributed, multi-source verification.
