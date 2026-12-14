# What can be improved, layer by layer (1 December 2026)

**Sources:**
- Medha's own falsification record: `research/LEADS.md`, `research_notes/REPLICATION_20_SEEDS.md`.
- The 7,413-paper crawl, filtered to 2023+ and tagged per layer: Foundation 1,043; Memory 395; Self-evolution 1,297; Compounding 430; Growth 770; Governance 1,561.
- The three literature sweeps.

**Each item has three parts:**
- what to change;
- why: evidence from the literature or Medha's record;
- the compute-matched test that decides it.

Items are ranked within each layer.

---

## L1 Foundation Intelligence

1. **Out-of-distribution sealed evaluation for every harness or policy change.**
   - *Why:* self-evolved harnesses "overfit by memorizing the training tasks", with gains that "shrink or even vanish" out of distribution (RRSI, crawl). Medha's sealed tasks come from the same generator as training.
   - *Test:* add a sealed OOD split (deeper tasks, unseen primitive mixes, a second domain). Require every survivor to hold on it.
   - *Cost:* CPU.
2. **Measure the generation–verification gap of Qwen3-4B per domain before trusting any self-check.**
   - *Why:* models of 0.5B–7B often show a non-positive gap (sweep 2).
   - *Test:* `verification/gap.py` on code, maths, Indic QA. Self-verification is allowed only where the lower bound is > 0.
   - *Cost:* Rung 1.
3. **Indic tokenizer cost accounting.**
   - *Why:* Indic text costs more tokens per word ("The Indic Token Tax in 2026", sweep 3). Compute-matched comparisons in Indic domains must count tokens, not examples.
   - *Change:* add a per-language token multiplier to the compute ledger.

## L2 Memory and Knowledge

1. **Report generalisation, not only locality, for CPS writes.**
   - *Why:* exact-retrieval editors score near-perfect locality but poor generalisation (GRACE 0.08 vs WISE 0.72 at 1,000 edits, sweep 1).
   - *Test:* CPS vs WISE-style dual memory at 1,000–3,000 sequential edits on Qwen3-4B, with paraphrase and multi-hop probes.
   - *Cost:* Rung 1.
2. **Cross-lingual write addresses.**
   - *Why:* facts written in one language do not transfer to others unless the languages are already consistent (WACS report).
   - *Test:* write in Hindi, probe in Tamil and Bengali. Compare a single address against per-language addresses at equal slot count.
   - *Cost:* Rung 1.
3. **Failure-driven memory repair, gated by independent replay** (BetaMem, crawl).
   - *Change:* when a sealed probe regresses, repair the responsible slot (located by provenance) instead of rolling back the whole cycle.
   - *Test:* repair vs full rollback, judged on facts retained per cycle.
   - *Cost:* CPU first.
4. **Selective forgetting as a first-class operation.**
   - *Change:* expose `forget(provenance)` at the system level. It already exists underneath (CPS release plus WACS revocation).
   - *Test:* forgetting leaves bit-identical outputs elsewhere (already proven); add it to the regression suite.

## L3 Self-Evolution Intelligence

1. **Novelty supply that grows with the library** (the encoding argument from Enhanced POET, sweep 3).
   - *Change:* edit high-regret tasks using certified library entries, curated by regret and staleness, counted with an ANNECS-style metric.
   - *Test:* (a) the current proposer; (b) regret-curated edits; (c) random edits; (d) (b) with the library frozen. Prediction: (b) sustains ANNECS growth and (d) plateaus.
   - *Cost:* CPU.
2. **An anytime-valid stopping rule per cell** ("When Is Enough Enough", crawl).
   - *Change:* stop practising a cell once its sequential test shows no further gain, and move the budget to another cell.
   - *Test:* against fixed-round allocation at equal compute.
   - *Cost:* CPU.
3. **Decoupled asymmetric curriculum** (DARC, crawl).
   - *Change:* separate the task proposer's learning from the solver's to stabilise self-evolution.
   - *Test:* coupled vs decoupled proposer in the concept world.
4. **Alignment-drift tripwires** (SAHOO, crawl; sandbagging, sweep 3).
   - *Change:* add a fixed probe set and a noise-injection sandbagging check to the sentinel.
   - *Cost:* governance only; no experiment needed.

## L4 Capability Compounding

1. **A neural search policy in place of the bigram.**
   - *Why:* the counted bigram survived; the LTS-loss variant did not. The next step is more context, not a different loss.
   - *Change:* a small conditional policy over (task embedding, previous symbol) trained on certified traces.
   - *Test:* against the bigram at equal budget, 20 seeds.
   - *Cost:* CPU, then a LoRA head at Rung 1.
2. **Skill composition and cross-task transfer**: "largely unexplored" in the literature (EvoSkill3D, crawl).
   - *Change:* measure how often admitted entries are *composed* with each other in later solutions, not only reused.
   - *Test:* add a composition-depth metric to the reuse audit.
3. **Self-improvement memory for the proposer** (+2.36 points, p = 0.003, crawl).
   - *Change:* store each admission or heuristic edit with its rationale and its predicted vs observed effect, and condition later proposals on it.
   - *Test:* with vs without, on CAC with an LLM backend.
   - *Cost:* Rung 1.
4. **Worlds where parents outrun affordable search.**
   - *Why:* abduction and subgoals lost only in shallow worlds.
   - *Test:* retest them where new concepts are deeper than amp2 can reach. This is the one place either could come back.

## L5 Autonomous Capability Growth

1. **Grafting / off-policy merging vs reach-preserving distillation.**
   - *Why:* on-policy self-distillation causes reasoning collapse; grafting the SFT update preserves capabilities (crawl, arXiv 2610.05872).
   - *Test:* both on Qwen3-4B over 6 compile generations. Metrics: η, pass@64 coverage, capability erosion.
   - *Cost:* Rung 1.
2. **Model–harness co-evolution** (HELIX, COEVO, crawl).
   - *Change:* compile the search channel's policy and the library into the next generation together, not the model alone.
   - *Test:* compile with vs without the harness; cross-generation sealed score.
3. **Plasticity over many generations.**
   - *Change:* track stable rank and dormant units each compile (implemented); intervene only if they fall.
4. **Growth (widening) only on a measured saturation signal.**
   - *Change:* insert a zero-initialised memory layer when absorption plateaus for two cycles.
   - *Cost:* Rung 2.

## Governance and Evaluation

1. **Covert-sabotage evaluation of the self-improvement pipeline itself** (RSI Control, crawl).
   - *Change:* a red-team arm where a component is told to sabotage; measure whether the sentinel catches it.
2. **Detection-gap audit** ("Blind to What They Can Fix", crawl).
   - *Change:* log every failure the system could have fixed but did not detect, using sealed probes.
3. **Compute accounting across all channels.**
   - *Change:* tokens, symbol evaluations, executor calls and GPU-seconds in one ledger currency, so every arm comparison is matched by construction.
4. **Capability regression suite per generation.**
   - *Change:* every sealed evaluator of every past generation runs on each new generation (cross-generation evaluation).

---

## What to run next

**Now, on CPU (GitHub Actions `sims.yml`):**
- L3.1: regret-curated novelty;
- L3.2: per-cell stopping;
- L4.1: neural policy;
- L4.4: deep-parent worlds;
- L1.1: the OOD sealed split.

**At Rung 1 (GPU):**
- L5.1: grafting vs distillation;
- L2.1: CPS vs WISE at 3,000 edits;
- L1.2: generation–verification gap per domain;
- L4.3: self-improvement memory;
- `--all-leads` vs baseline.
