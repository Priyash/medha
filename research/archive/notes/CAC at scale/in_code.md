# From research notes to code (1 December 2026)

This file records which mechanisms from `reports/CAC at scale.md`, `unbounded_conditions.md`, `simulation_results.md`, the WACS report and the CAC-SEI audit now run in the real loop (`medha/`), as opposed to the simulator (`research/cac_scale_sim.py`).

## The self-evolution loop as code

Each step lists the module and class that implement it.

1. **Domain gate.** `curriculum/domain_gate.py` `DomainGate`. A domain joins only with a verifier whose false-positive rate is certified against external labels. A structure probe decides whether the library channel is on; the intrinsic channel is always on.
2. **Learning-progress bandit.** `curriculum/lp_bandit.py`. It picks the cell, and only cells with an oracle tier can exist.
3. **Wake / amplify.** `compounding/loop.py`, `Config.amp_margin` (C1). Solving runs at k× the deployed samples, charged in tokens. Sealed evaluation stays at the deployed budget.
4. **Sleep A, abstract (the extrinsic channel).**
   - Mining uses only a recent window, `Config.mine_window`, and can rank hard-won solutions first (`mine_hard_won`) (C3).
   - Candidates per cycle are set by `Config.mine_k` (C4 absorption capacity).
   - `Config.structure_gate` (channel selection) mines only if the verified programs, canonicalised by discovered laws, compress beyond a shuffled null.
   - Admission requires all of the following:
     - executor-verified;
     - extends feasibility or cuts cost;
     - used;
     - not a behavioural alias (`compounding/equivalence.py`);
     - compute-matched, through the `matched` arm.
   - Held-out MDL and reuse are measured (`compounding/mdl.py`).
5. **Sleep A, the intrinsic channel.** `compounding/discovery.py`. It discovers laws by execution, confirms them on fresh inputs (a statistical verifier) and admits them through an amortised gate.
6. **Facts.** `grounding` + `evolution.GroundedPolicy` + CPS/CSE. Tiers are A (execution), B (time) and C (independent source clusters).
7. **Evidence budget.** `autonomy/cycle.py`, `auditor` and `audit_share` (CAC-R rule 5). An external audit runs each cycle. A failure revokes the write and every write that shares a source with it, exactly.
8. **Sentinel.** `safety/sentinel.py`. Sealed and hash-protected; it rolls back exactly and halts on tampering.
9. **Sleep B, compile.** `compounding/compile.py` (C2 and C3).
   - `CompileCorpus`: recency window, hard-won weights, anchor share, helpers inlined.
   - `ReachPreservingDistiller`: restart from base, CE + KL(base‖student) + an entropy floor.
   - `GenerationGate`: pass@1 margin, compilation ratio, anchor drop, and `CollapseGuard` (η, diversity, capability, pass@k coverage).
10. **Heuristics.** `autonomy/heuristics.py`. Changes are proposed only inside bounded knobs, and adopted only by a sealed, compute-matched A/B test (Holm).

The CLI switch is `scripts/run_cac.py --cac-r`. It sets amp_margin 4, mine_k 8, hard-won recency mining and the structure gate.

## Still open, and why

- **C4, a learned absorber that keeps pace with arrival.**
  - The simulator's best fixes (recency, behavioural merging, more candidates) help only modestly.
  - The next candidates are not yet in code:
    - anticipatory composition (compose admitted entries before the world needs them);
    - frontier-targeted amplification (spend the amplification margin on the depths just above the solve band);
    - absorption compute scaled to the measured arrival rate.
- **Real compile runs.** The distiller is tested on tiny models only. Running it on 4B–31B is claim C5 in `docs/VALIDATION_AT_SCALE.md`.
- **Accumulate-and-grow vs restart-from-base.** CAC-G proposes accumulate-and-grow; CEI-LCG proposes restart-from-base. The code implements restart-from-base with an anchor share and a recency window, which is the CAC-R tracking rule. Growth (function-preserving widening when capacity binds) is not implemented.
- **Verifier construction as a skill.** `DomainGate` certifies a verifier, but no code yet builds verifiers.

## CAC-G and the Commons (1 December 2026)

**CAC-G's generation loop is now in code.**
- `compounding/generations.py`:
  - **Reanalyse.** Re-solve every stored trace with the current library, keep the shortest, and never drop a trace.
  - **Promote or roll back.** Promotion uses the generation gate plus safety and optional human approval. A rejected student leaves weights_g untouched, so rollback is exact.
  - **Turnover.** Helpers the new weights have absorbed are archived, and can be restored.
  - **Growth trigger.** It fires only when capacity binds: either compile loss plateaus above a 2×-parameter reference model, or two gates fail on the margin while passing the compilation ratio.
- **Stage 1b.** `TaskGenerator(grammar="growing")` adds hierarchical routines every cycle, shared across the train, validation and sealed streams. Run it with `run_cac.py --grammar growing`.
- **The Certified Library Commons (the backup lead)** is in `compounding/commons.py`.
  - A contribution needs k independent re-verifications.
  - Revoking one removes all its descendants.
  - R_AI and supercriticality are computed.

**Still not implemented:** the function-preserving widening operator itself, and the Commons running across real instances. Both need GPUs or several machines.
