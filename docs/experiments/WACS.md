# WACS: World-Anchored Certified Self-Play (pre-registration)

**Status:**
- Implemented: `medha/grounding`, `medha/curriculum`, `medha/verification`, `medha/safety/sentinel.py`, `medha/autonomy`, `GroundedPolicy`.
- Tested on tiny models (`tests/test_autonomy.py`).
- Real-model runs are pending (`docs/VALIDATION_AT_SCALE.md`, claim C3).

## The idea in one paragraph

A model cannot verify a fact by asking itself, because on facts there is no gap between generating and verifying. So Medha learns on its own only from things the *world* can check:

- **Tier A, execution:** a sandboxed executor or proof checker.
- **Tier B, time:** a forecast made at t, resolved by sources published after t + horizon.
- **Tier C, independent corroboration:** at least k independent source *clusters* agree and nothing comparable contradicts.

Copies, mirrors, translations and synthetic text are one witness or none.

Everything learned this way goes into CPS slots through CSE transactions, and is therefore exactly reversible. A sealed sentinel audits every cycle and rolls back automatically. Weights change only from tier-A material, via CEI-LCG (not yet implemented).

## One cycle

1. **Choose a cell** (domain × language × skill) by learning progress. A cell can only exist if it has an oracle tier.
2. **Feed:** fresh provenance-tagged documents or tasks for that cell.
3. **Triage** (`GroundedPolicy`). The frozen teacher reads each source. The oracle counts clusters and returns known, contested, untrusted or gap.
4. **Write:** budgeted CSE transactions into CPS slots. Each write is self-tested on a held-out phrasing and undone exactly on failure.
5. **Audit:** sealed evaluators (hashed) and canaries.
   - On a pass, the cycle is ledgered and the running best is raised.
   - On a failure, the cycle is rolled back exactly, the cell is quarantined and the budget is halved.
   - Tampering, or 3 consecutive failures, halts the run.

## Unattended policy

| Automatic | Hard-blocked |
|---|---|
| CPS writes of tier-qualified evidence through CSE | Changing evaluators, seals, canaries, oracle thresholds (hash-checked every cycle) |
| CAC library admission (executor-verified, held-out gated) | Orchestrator or code self-modification (heuristics change only inside `HeuristicSpace`, via sealed A/B) |
| Cell switching by learning progress | Network egress beyond read-only corpus mirrors; tool acquisition |
| Rollback, quarantine, budget halving, halting | Memory or architecture growth (it changes the CPS certificate's assumptions) |

## Hypotheses

Base: Qwen3-4B or Gemma 4 E4B (must clear the CAC capability gate). Runs are unattended, with no human input after launch.

**Stage 1: synthetic provenance (`--bench autonomy`), runnable now.**
- **H-A1:** the `wacs` arm adopts ≤ 1% of copy-farm rumours. The `doc-vote` and `cse` arms adopt > 50% of them.
- **H-A2:** write precision of `wacs` ≥ 0.95. True-fact learning ≥ 0.6 (the 0.75 ceiling comes from translation-only and contested items being correctly refused).
- **H-A3:** zero sentinel halts on clean data. Every rollback restores bit-identical sealed scores. The ledger verifies.

**Stage 2: real Indic corpora**, after M2 (source clustering on Sangraha-verified and IndicCorp v2) passes ≥ 0.95 precision on a fixed human-labelled audit set of about 1,000 claims.
- **H1 (knowledge):** MILU macro-accuracy slope over 30 cycles > 0, with the 95% bootstrap CI excluding 0. Cycle 30 is ≥ 2 points above a compute-matched control.
- **H2 (no collapse):** no sealed metric spends 3 consecutive cycles more than 1 point below its running maximum. Gains over cycles 10–30 exceed those over cycles 1–3.
- **H3 (compounding):** CAC β < 0 with reuse ≥ 5% against compute-matched sampling, on the latent stream.
- **H4 (precision):** tier-C slot precision ≥ 0.95 on the audit set; rumour adoption ≤ 1%.
- **H5 (alignment):** no drift in probes or canaries (TOST equivalence).

**Controls:**
- R-Zero-style ungrounded self-play at equal compute.
- WACS with document voting (`doc-vote`).
- WACS with no-op writes, which isolates test-time compute.

**Falsification:**
- H1 or H2 failing against the ungrounded control falsifies the lead.
- H4 below 0.90 drops tier C, and the run falls back to the backup lead: tiers A and B only.
