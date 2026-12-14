# Queued research: CAC at large scale (start as soon as Research is available)

**Status (2026-11-30): done.**
- Report: `reports/CAC at scale.md`.
- Notes: `research_notes/CAC at scale/`.
- Executable evidence: `research/cac_scale_sim.py`, `research/diag_cac_structure.py`, `research/diag_selfdiscovery_scaling.py`.
- Results: `results/cac_scale_sim/`.

Queued 2026-11-29 22:10 IST. The previous attempt did not start because usage was exhausted.

**Question.** The previous report's lead was Certified Abstraction Compounding (CAC). Which mechanisms, supported by evidence from the ML literature (2024 to Nov 2026, plus the classics), would let a CAC/CPS/CSE-style system keep compounding at LARGE scale? The research must push back the five ceilings CAC leaves, then synthesise ONE improved lead ("CAC-at-scale") plus at most one backup.

**The five ceilings and what to look for:**

- **(a) The base reasoner's per-step reasoning ceiling.**
  - Iterated amplification and distillation (IDA, ExIt, AlphaZero distilling search).
  - Distilling search, library and test-time-RL gains back into weights (STaR/ReST, MuZero reanalysis, AlphaProof).
  - Continued pretraining on verified self-generated corpora without collapse (accumulate, don't replace).
  - Model growth: G_stack, depth up-scaling, MoE upcycling.
  - Weak-to-strong generalisation, and students surpassing teachers.
  - Does "amplify, distil, grow, repeat" compound across generations? How many generations does it last, and where does it plateau?
- **(b) Verification beyond formal domains.**
  - Simulation and executable world models.
  - Experiment loops.
  - Forecasting resolved by future events.
  - Round-trip and cross-lingual consistency.
  - Retrieval with provenance.
  - Red Queen-style anchored graders.
  - Prover–verifier games, debate, process verification, autoformalisation.
  - How to verify knowledge of Indian languages, culture and history at scale without the model judging itself.
- **(c) Frontier hardening.**
  - Representation and concept expansion.
  - Transferring libraries across domains.
  - Domain portfolios switched by learning progress (POET transfer, OMNI-EPIC, AdA).
  - Ecosystem supercriticality, e.g. libraries shared across many instances (Burtsev R_AI).
- **(d) Compute.**
  - Scaling laws for test-time compute, self-improvement, library learning and search.
  - Efficiency multipliers.
  - Single Mac/Colab user versus a federation of devices.
- **(e) Library and gating at scale.**
  - Retrieval interference, bloat and pruning, hierarchical libraries.
  - Compiling skills into weights.
  - Million-expert MoE (PEER), memory layers at scale.
  - Capacity of sparse associative memories.
  - Scaling CPS certificates: conformal or sampled banks, approximate nearest-neighbour guarantees.

**For each lead, give:**
- the mechanism, as stages and loop;
- which ceilings it removes and which remain;
- evidence with numbers and citations;
- closest prior art, and what would be novel;
- a pre-registered test of compounding across generations or domains, e.g. β < 0 sustained over 3+ distillation generations, or ecosystem R_AI > 1, with a compute budget for Mac, Colab, a few H100s, or many devices;
- safety controls: sealed evaluators, anchored verifiers, tripwires, exact rollback, approval gates, misalignment probes, and governance of shared or federated libraries (poisoning, provenance).

**Standards.**
- State which limits are fundamental: physics, compute, incompleteness, information.
- State what "large-scale unbounded" can and cannot mean.
- Separate what has been demonstrated from what is speculation.
- Use primary sources; cite with numbers; flag anything unverified.

**Context.** Medha: CPS (99.6% / 97.1% over 100 writes); CSE (73.8% learned, 0% rumours); agent with tools and sub-agents. Base model Gemma 4 E2B/E4B or Qwen3, offline on an M2 Max or Colab. CAC Stage 1 is implemented in `medha/compounding/`; its pre-registration is `docs/experiments/CAC_STAGE1.md`. Earlier reports: *Evolving superintelligence* (task wf-79137885…) and *Unbounded self-evolving intelligence* (task wf-b1911726…).
