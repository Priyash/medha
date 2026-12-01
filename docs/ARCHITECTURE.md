# Medha's architecture: five layers plus governance

```mermaid
flowchart TB
  L1["1 · Foundation Intelligence<br/>pretrained LLM · reasoning · planning · tools<br/><i>frozen initially</i>"]
  L2["2 · Memory and Knowledge<br/>CPS · CSE · grounded facts · provenance · selective forgetting"]
  L3["3 · Self-Evolution Intelligence<br/>discovery · curiosity · verification · curriculum · adaptation"]
  L4["4 · Capability Compounding<br/>CAC · CAC-R · abstraction · composition · reach"]
  L5["5 · Autonomous Capability Growth<br/>CEI-LCG compile · new generations · cross-generation evaluation"]
  G["Governance and Evaluation<br/>independent verifiers · sealed benchmarks · rollback · ledger · compute accounting"]
  L1 --> L2 --> L3 --> L4 --> L5
  L5 -. "new generation replaces L1 only if it wins" .-> L1
  G -. "veto / rollback" .-> L2 & L3 & L4 & L5
```

## The rules between layers

1. **Weights change only in L5, and only as a new generation.**
   - L1 is frozen. L2 writes go into CPS slots, never into base weights.
   - A new generation is distilled from the base. It replaces L1 only after it wins on sealed tasks, across generations, at matched compute (`GenerationGate`).
2. **Everything L3 learns lands in L2, exactly and reversibly.**
   - Facts and skills are certified, non-interfering writes with provenance. Undoing one is exact.
   - So L3 can run unattended: a mistake is bounded to its slots.
3. **L4 consumes only what governance has verified.**
   - Library entries are executor-verified, used and non-aliased, and earn their place at matched compute.
   - Search-channel hits are checked against hidden tests.
4. **Governance sits outside every layer.**
   - Sealed evaluators are hash-protected, and no layer can write to them.
   - Every change is ledgered, and any regression triggers exact rollback.
   - Monitors detect; they are never a training signal.
5. **A mechanism enters a layer's live path only if it beats its compute-matched control.**
   - Falsified mechanisms stay in the code as tested utilities, marked as such below.
   - `MedhaSystem` (`medha/architecture/system.py`) wires the layers in dependency order and refuses to build a layer before the ones it depends on.

## Where the work stands

### What the code evidence says
| Layer | Evidence |
|---|---|
| L1 | Real models are wired (Qwen3, Gemma 4). Real-model results are pending Rung 1. |
| L2 | Exactness is proven in CI. Scale effects need Rungs 1–2. |
| L3 | The loop and its gates work. Two candidate gates were falsified. Medha's per-round sealed A/B is the right gate. |
| L4 | The only layer with surviving leads beyond the mechanisms themselves: **reach** and the **self-distilled search policy**. |
| L5 | CAC-G is implemented around the compile step: reanalyse, generation gate with exact rollback and optional human approval, turnover of absorbed helpers, and the growth trigger. All tested on tiny models. Real compiles are the main open experiment. The widening operator itself is only designed. |

### Status of every component
`python scripts/architecture.py` regenerates this table.

| Layer | Component | Module | Status | Evidence |
|---|---|---|---|---|
| L1 Foundation Intelligence | pretrained backbone (Qwen3 / Gemma 4) | `medha.cortex.pretrained` | tested |  |
| L1 Foundation Intelligence | from-scratch cortex (research baseline) | `medha.cortex` | tested |  |
| L1 Foundation Intelligence | decoding, stop strings, answers | `medha.inference` | tested |  |
| L1 Foundation Intelligence | agent: tools, quarantine of untrusted input | `medha.agent` | tested |  |
| L1 Foundation Intelligence | model sampling backends (MLX / HF / vLLM) | `medha.compounding.backends` | tested |  |
| L2 Memory and Knowledge | CPS: certified pattern-separated side slots | `medha.cortex.memory` | tested | bit-identical preserved outputs; exact deletion |
| L2 Memory and Knowledge | certified write target (release = exact undo) | `medha.consolidation.targets.certified` | tested |  |
| L2 Memory and Knowledge | episodic store (hippocampus) | `medha.hippocampus` | tested |  |
| L2 Memory and Knowledge | CSE: triage + transactional writes + self-test + undo | `medha.evolution` | tested | 73.8% true facts learned, 0% rumours adopted (tiny model) |
| L2 Memory and Knowledge | grounded facts: provenance, independence clustering, era arithmetic | `medha.grounding` | tested | copy farms do not outvote independent sources |
| L2 Memory and Knowledge | privacy gate | `medha.privacy` | tested |  |
| L3 Self-Evolution Intelligence | WACS unattended loop (grounded triage, audit, exact rollback) | `medha.autonomy.cycle` | tested |  |
| L3 Self-Evolution Intelligence | learning-progress curriculum; domain gate | `medha.curriculum` | tested |  |
| L3 Self-Evolution Intelligence | challenger: self-proposed, regret-curated, novelty-gated tasks (ANNECS) | `medha.curriculum.challenger` | falsified | -0.081 vs world tasks; -0.206 [-0.35, -0.09] vs replaying unsolved world tasks |
| L3 Self-Evolution Intelligence | target-anchored variants (self-proposal tethered to a target) | `medha.curriculum.challenger` | falsified | -0.316 [-0.445, -0.186] vs replay |
| L3 Self-Evolution Intelligence | verifier ensemble, Learn-then-Test, gen-verify gap | `medha.verification` | tested |  |
| L3 Self-Evolution Intelligence | consensus + LTT certification | `medha.verification.consensus` | falsified | breaks its bound under drift; shrinks the library |
| L3 Self-Evolution Intelligence | online FDR / sequential gates | `medha.verification.sequential` | falsified | LORD++ starves adoption; per-round sealed A/B kept |
| L3 Self-Evolution Intelligence | bounded heuristic self-tuning (sealed A/B, Holm) | `medha.autonomy.heuristics` | tested |  |
| L4 Capability Compounding and Unbounded Expansion | CAC loop (compute-matched arms, reuse audit, capability gate) | `medha.compounding.loop` | tested |  |
| L4 Capability Compounding and Unbounded Expansion | CAC-R: reach-preserving conditions C1-C5 (margin, mining, structure gate) | `medha.compounding.loop` | tested | simulator-derived; run_cac.py --cac-r |
| L4 Capability Compounding and Unbounded Expansion | Stage 1b growing hierarchical grammar | `medha.compounding.dsl` | tested |  |
| L4 Capability Compounding and Unbounded Expansion | Certified Library Commons (backup lead: k-of-n replication, revocation, R_AI) | `medha.compounding.commons` | tested |  |
| L4 Capability Compounding and Unbounded Expansion | amplification margin (reach) | `medha.compounding.loop` | survived | share 0.84-0.94 for 12 generations vs mining 0.54 |
| L4 Capability Compounding and Unbounded Expansion | self-distilled search policy + search channel | `medha.compounding.search_channel` | survived | +0.12 [0.04, 0.21] share at equal budget, 20 seeds |
| L4 Capability Compounding and Unbounded Expansion | recency-windowed policy (tracking): refit on the last 30 certified programs | `medha.compounding.search_channel` | survived | late share +0.134 [0.06, 0.22] at fixed compute; compute growth needed 1.10-1.15 -> ~1.03-1.05 |
| L4 Capability Compounding and Unbounded Expansion | measured MDL, compressibility guardrail, alias check | `medha.compounding.mdl` | tested |  |
| L4 Capability Compounding and Unbounded Expansion | intrinsic law discovery (amortised gate) | `medha.compounding.discovery` | tested |  |
| L4 Capability Compounding and Unbounded Expansion | discovery mode: superoptimisation portfolio with shared verified rules | `medha.compounding.discovery_portfolio` | tested | stream: shared > local +15.2 [11.7, 19.5]; not > random-list control |
| L4 Capability Compounding and Unbounded Expansion | parent abduction | `medha.compounding.abduction` | falsified | 7x compute for amp2's result |
| L4 Capability Compounding and Unbounded Expansion | library subgoals | `medha.compounding.policy_search` | falsified | -0.024 vs policy |
| L4 Capability Compounding and Unbounded Expansion | LTS-loss policy | `medha.compounding.policy_search` | falsified | -0.043 vs policy |
| L4 Capability Compounding and Unbounded Expansion | value head over the bigram (expert iteration) | `medha.compounding.policy_search` | falsified | +0.016 [-0.007, 0.041] share; slope -6..-11%, evals -5..-12% |
| L4 Capability Compounding and Unbounded Expansion | schema-consistency routing | `medha.compounding.schema` | falsified | worse than random |
| L5 Autonomous Capability Growth | compile corpus, reach-preserving distillation, generation gate | `medha.compounding.compile` | tested | tiny models only; real compile is Rung 1-3 |
| L5 Autonomous Capability Growth | eta, collapse guard, plasticity telemetry | `medha.compounding.compile_metrics` | tested |  |
| L5 Autonomous Capability Growth | CAC-G generations: reanalyse, gate + exact rollback, turnover, growth trigger | `medha.compounding.generations` | tested |  |
| L5 Autonomous Capability Growth | model growth (function-preserving widening itself) | `medha.compounding.generations` | designed | trigger implemented; the widening operator is not |
| G Cross-cutting Governance and Evaluation | sealed sentinel, canaries, exact rollback trigger | `medha.safety.sentinel` | tested |  |
| G Cross-cutting Governance and Evaluation | hash-chained ledger | `medha.autonomy.ledger` | tested |  |
| G Cross-cutting Governance and Evaluation | UnboundednessMeter (C1 information, C2 reach, C3 capacity, C4 returns r) | `medha.autonomy.meter` | tested |  |
| G Cross-cutting Governance and Evaluation | protected files (evaluators cannot be edited) | `medha.autonomy.heuristics` | tested |  |
| G Cross-cutting Governance and Evaluation | sandboxed executor | `medha.compounding.sandbox` | tested |  |
| G Cross-cutting Governance and Evaluation | safety suite, snapshots, version store | `medha.safety` | tested |  |

## The five-layer view of an unattended run

```
G  seal evaluators, hash the code, start the ledger
L3 choose a cell by learning progress (only cells with a certified verifier exist)
L1 the frozen model reads the new evidence and proposes answers or programs
L2 grounded triage, then CPS writes with self-test (exact undo on failure)
L4 verified solutions feed the library; the search channel solves what it can before the LLM
G  sealed audit: pass -> ledger; fail -> exact rollback, quarantine, halve the budget
L5 (when enabled) compile from base; promote only if the generation gate passes
```
