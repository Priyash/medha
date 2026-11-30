# When can CAC-G compound without a fixed ceiling? Conditions by domain type

*Research notes, 30 November 2026. They build on the simulator results in `simulation_results.md` (v2–v7). [M] = measured here; [U] = literature claim not yet checked against the primary source.*

## 1. The question, made precise

"Unbounded" cannot mean unbounded capability on a fixed task distribution with fixed compute. No Free Lunch, source coding and the verifier false-positive floor rule that out (`compounding_limits.md` §3).

The testable meaning is relative to the world. The world keeps presenting new structure at some rate λ (new concepts per cycle). An oracle that knows all present structure achieves c*_t. The learner achieves c_t. Compounding is **non-saturating** if the learner's *share of the oracle*, s_t = c_t / c*_t, does not trend down while the world keeps growing. Absolute capability then rises with the world's structure, and no ceiling is fixed in advance.

Measured in the simulator's growing-grammar world:
- Every v2 learner has falling s_t. cacg goes 0.38 → 0.53 → 0.52 → 0.42 → 0.33.
- v6 amp4-rec-smooth has flat s_t ≈ 0.71–0.77 over 5 generations [M].
- **But over 10 generations (v7) it is not flat.** s_t falls to 0.59 at g6 and 0.53 at g9 [M]. The decline is delayed, not removed.
- **The v7 cause is the same survivorship bias, this time in *mining*.** The learned library covers 11–16 of 32 concepts behaviourally, but only 1–2 of the 10 newest, the most used, so usage-weighted coverage is 0.13–0.29. Candidates are ranked by counts over all accumulated solutions, so old concepts always outrank new ones. v8 tests recency-windowed mining.

## 2. Five conditions for a non-saturating loop

The simulator decomposed the gap to the oracle into pieces. Each piece is a condition; each condition has a mechanism, and each mechanism was tested.

| # | Condition | Failure if violated | Mechanism | Evidence [M] |
|---|---|---|---|---|
| C1 | **Reach.** The amplifier can reach solutions that use the newest structure | The learner learns only from what it already solves, so new structure is never seen | Wake/amplify budget > deployed budget (amplification margin) | orclib → orclib-amp4: +0.18 → +0.26 |
| C2 | **Reach preservation.** Compile must not remove probability mass from what it has not yet seen | Survivorship-biased prior: the newest concepts get no mass, so they are never solved, so they never get mass (absorbing state) | A reach floor: mix the compiled prior with the base or uniform distribution (an entropy floor or KL anchor in LLM terms) | cacg+ → cacg+smooth: +0.00 → +0.32; the largest single effect |
| C3 | **Tracking.** Compile follows the present distribution, not the historical one | Accumulate-everything compile lags a drifting world | Recency window, or importance weights on recent and hard-won solutions | orclib → orclib-rec: +0.18 → +0.27; needs C1 to supply data (cacg+rec alone −0.00) |
| C4 | **Absorption ≥ arrival.** New abstractions are admitted at least as fast as the world creates them | The library falls behind (7–8 entries against 18 concepts in v2) | Compute-matched admission with enough candidates per cycle; turnover. Intrinsic discovery adds structure that needs no world data | With C1–C3 fixed, the learned library reaches s ≈ 0.75 against the true library's 0.93; this is the remaining gap |
| C5 | **Certified learning signal.** Accepted training solutions are correct, or errors are removed faster than they accumulate | Systematic errors are reinforced, and s_t decays (best-nm: 0.78 → 0.64) | Exact verifiers; otherwise *external* evidence (audit, observation). Not self-agreement | Same-prior agreement had zero effect; diverse re-solving rejected true solutions (v6). Audit: v7b |

**Proposition (informal).** If C1–C5 hold at every generation, and the per-generation compute grows at least as fast as the amortised cost of absorbing the new structure, then s_t is bounded below. Capability grows without a ceiling fixed in advance. Each condition is necessary in the simulator: removing any one makes s_t fall.

C2 is the least obvious and the most important. A maximum-likelihood compile step is the wrong objective for a compounding loop. It optimises the likelihood of *past successes*, but a compounding system needs low *search cost on future tasks*, and that requires mass on things not yet solved. The same effect is reported for LLMs: RL fine-tuning raises pass@1 but shrinks pass@k coverage below the base model's (Yue et al. 2025 [U]). For samplers there is also a classic guesswork result (Arıkan 1996 [U]): if the target is drawn from q and candidates are sampled from p, the expected number of samples Σ q_i/p_i is minimised by p ∝ √q, not by p = q. The search-optimal sampler is *flatter* than the data distribution.

### Status after simulator runs v2–v13

- **C1–C3 are sufficient when C4 holds.** With the true library, the share of the oracle is flat at 0.87–0.93 for 10 generations [M].
- **C4 is the open, binding condition for a learned system.**
  - Candidate capacity is *not* the lever: 16 and 32 candidates per cycle give +0.225 and +0.228 (5 seeds). An earlier 3-seed dose–response was noise.
  - **Amplification compute is the lever.** Wake compute 1.3k → 2.6k → 3.6k task-budgets gives +0.225 → +0.287 → +0.309, and the late share rises 0.55 → 0.67. Targeting failed tasks adds nothing per unit of compute.
  - Recency-windowed and behaviourally merged mining each help.
  - But coverage of a *hierarchical* growing world still decays after ≈g5: missed parents make their children unreachable.
- **The channels interfere where the world has no structure.** The integrated system gets +0.022 against +0.126 for discovery alone in iid. So channel selection by the structure gate is part of the method, not an option.

## 3. By domain type

| Domain | C5 status | What compounds | What the loop can claim |
|---|---|---|---|
| **Structured, exact verifier** (code with tests, formal math, games, simulators, puzzles) | Satisfied by construction (false-positive rate ≈ 0) | Extrinsic abstractions (library), intrinsic laws (self-discovery), compiled priors | No fixed ceiling, provided C1–C4 hold and the world keeps supplying new structure. Pure intrinsic discovery keeps yielding new laws in rich domains (98% of length-6 programs are redundant, no plateau) |
| **Structured, statistical verifier** (behavioural equivalence on finite samples, property tests) | Bounded false-positive rate, tunable by spending verification compute (0 → 512 confirmation states: 14% → 0.7% false rules) | Same, with error control | Same, with a residual error rate set by verification spend; certify with Learn-then-Test |
| **Unstructured, noisy verifier** (LLM judges, reward models, open-ended text) | Violated in general. Errors are systematic and correlated with the learner, so self-consistency does not remove them | Only what passes external evidence | Compounding is bounded by the *external-evidence rate*: the share of accepted solutions checked against ground truth (audit, user outcomes, real-world observation). v7b measures the trade-off |
| **Facts about the world** | No internal verifier exists | Nothing, without observation | Handled outside CAC-G (CSE attributed-claim verification). Self-play cannot discover which historical claim is true |
| **Narrow** (one domain) | – | Bounded by that domain's structure | A finite-structure domain saturates; this is not a failure of the loop |
| **Wide** (portfolio of domains) | Per domain | Shared abstractions transfer; a learning-progress bandit allocates compute | Non-saturating while the portfolio keeps admitting new domains whose verifiers pass the domain gate |

### What makes it *self-evolving* across domain types

The table has one moving boundary: the set of domains whose verifier satisfies C5. A system that only compounds inside fixed exact-verifier domains is powerful but narrow.

The step that widens it is **verifier construction as a skill in its own right**. The system builds executable checks that convert unstructured tasks into structured ones: unit tests, simulators, retrieval-grounded claim checks, invariants. Each constructed verifier is itself certified against an anchored, labelled set (false-positive rate ≤ ε, Learn-then-Test) before its domain joins the portfolio. Verifier construction is a code-and-test task, so it lives in the exact-verifier regime where CAC-G compounds. The loop can therefore improve its own ability to admit new domains.

Even then, the limits do not move:
- **External grounding.** Every verifier's certificate rests on external labels or observations. Their rate bounds how fast the frontier of *unstructured* domains can move.
- **No self-certification.** Löb's obstacle: no successor certifies itself.
- **Coverage.** Domains with no checkable structure stay outside.

## 4. The improved lead: CAC-R (reach-preserving CAC-G)

CAC-G as specified in `reports/CAC at scale.md` §2, with four changes from the simulator evidence:
1. **Amplification margin.** Wake uses k× the deployed budget (k = 4 in the simulator), charged in the compute ledger. The generation gate still compares at deployed budget.
2. **Reach-preserving compile.** Distil with a floor: mix with the previous generation or base model (an entropy floor or KL anchor), and measure *pass@k coverage*, not just pass@1, in the generation gate. A student that gains pass@1 but loses coverage at large k fails the gate.
3. **Tracking compile.** Weight the distillation corpus toward recent cycles and toward hard-won solutions, instead of accumulating everything uniformly. Keep an anchor share against collapse.
4. **Evidence budget.** In domains whose verifier is not exact, a fixed share of accepted solutions is audited against external ground truth every cycle. Admitted abstractions keep provenance, so audit failures revoke what was derived from them. Self-consistency and same-model judges never count as verification.

Plus, from v3: intrinsic discovery is admitted only through a gate with a **margin** that charges the level's own discovery compute. A gate of "cost lower by any amount" admitted a level costing 50,000 task-budgets for a 0.005% saving.
