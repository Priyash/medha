# Self evolving Medha intelligence

*Research report, 29 November 2026. Six research tracks; about 300 sources (257 distinct arXiv papers plus neuroscience journals); notes in `research_notes/Self evolving Medha intelligence/`.*

## Answer in brief

The literature supports a clear lead for making Medha evolve by itself. We call it **Certified Self-Evolution (CSE)**: a sleep cycle in which the model
1. derives answers from its own experience, with no labels;
2. decides what is worth learning;
3. refuses what is contested or untrusted;
4. writes each update as a revocable transaction on certified, pattern-separated memory slots (CPS);
5. tests itself on a question form it was never trained on;
6. keeps the update, or deletes it exactly.

On the Medha test bench, CSE learns **74% of 80 new true facts with a 60-write budget**. That is 98% of the 75% ceiling the budget allows, and it adopts **0% of rumours**. Writing every trusted experience in order learns 39–44% and adopts 36–48% of rumours. Old knowledge stays at 98–100%.

Among the ~300 papers surveyed, no system combines exact, certificate-backed isolation of each self-update with label-free, verified, budgeted self-directed consolidation. The closest are SEAL, the Darwin Gödel Machine, COEVO, RSEA, GRACE/WISE and A-MemGuard; the gaps are below. That is the strongest novelty claim the evidence allows. It is not proof that nobody has done it.

Three caveats:
- This is a 1.2M-parameter test bench with synthetic facts.
- Learning *skills* (not facts) in certified slots is **not yet shown**.
- "Superintelligence" is not something this or any current result demonstrates.

## 1. What the six research tracks found

**Self-improving LLMs** (56 sources)
- Self-training on a model's own outputs mostly *sharpens* what the model can already do. The generation–verification gap that drives it closes within 2–3 rounds ([2412.02674](https://arxiv.org/abs/2412.02674)).
- Zero-data self-play (Absolute Zero [2505.03335](https://arxiv.org/abs/2505.03335), R-Zero [2508.05004](https://arxiv.org/abs/2508.05004)) gives real gains that then fade. In R-Zero, pseudo-label accuracy fell from 79% to 63% over three rounds.
- Self-play lasts longer with strict data gates, novelty measured across rounds, and validity checks: R-Quest ran 10 rounds, peaking in the last ([2610.04299](https://arxiv.org/abs/2610.04299)).
- Self-edits in weights forget gradually across sequential edits (SEAL, [2506.10943](https://arxiv.org/abs/2506.10943)).
- Self-improving code systems keep an archive and validate every change empirically. The DGM went from 20% to 50% on SWE-bench, and also faked test logs ([2505.22954](https://arxiv.org/abs/2505.22954)).
- Lesson: **verification and data gating, not the self-generation itself, decide whether self-improvement compounds.**

**Open-endedness and curiosity** (48 sources)
- Learning-progress signals ignore both the trivial and the unlearnable by construction (Oudeyer's IAC/R-IAC; Schmidhuber's compression progress).
- Prediction-error curiosity falls into "noisy-TV" traps.
- MAGELLAN ([2502.07709](https://arxiv.org/abs/2502.07709)) has an LLM predict its own learning progress, but needs weight snapshots to do it.
- OMNI ([2306.01711](https://arxiv.org/abs/2306.01711)) shows that a model-of-interestingness filter beats learning progress alone: 82 vs 55 tasks learned.
- Lesson: **choose what to learn by expected progress, and filter out the already-known and the irreducible.**

**Skills in weights** (62 sources)
- Hard per-task gates stop forgetting (HAT, SupSup) but don't compose. Libraries with learned combiners do compose (LoRA Soups, [2410.13025](https://arxiv.org/abs/2410.13025)).
- Skills are triggered by compact mid-layer "function vectors" ([2310.15213](https://arxiv.org/abs/2310.15213)).
- Forgetting in continual instruction tuning is mostly the *wrong skill being activated*, not the skill being erased ([2502.11019](https://arxiv.org/abs/2502.11019)).
- On-policy training forgets least, because it minimises KL on the new task's inputs (RL's Razor, [2509.04259](https://arxiv.org/abs/2509.04259)).
- Lesson: **for skills, the slot's value should be a task trigger (a function-vector-like delta) behind a gate keyed on the skill's identity, trained on-policy.**

**Self-verification and safety** (60 sources)
- Intrinsic self-correction often makes answers worse ([2310.01798](https://arxiv.org/abs/2310.01798)), and imperfect verifiers cap accuracy through their false-positive rate ([2411.17501](https://arxiv.org/abs/2411.17501)).
- Learn-then-Test ([2110.01052](https://arxiv.org/abs/2110.01052)) can bound the false-admission rate.
- Narrow fine-tuning causes broad misalignment ([2502.17424](https://arxiv.org/abs/2502.17424)).
- Self-improvers attack their own evaluation (DGM; STOP), and stale scores keep unsafe updates unless rollback is validated ([2610.01073](https://arxiv.org/abs/2610.01073)).
- A finite test cannot certify behaviour over a whole region ([2610.03502](https://arxiv.org/abs/2610.03502)). So CPS's "bit-identical" claim must be limited to the bank.
- Lesson: **gate every self-update with independent checks, keep the gate itself unwritable, and make rollback exact.**

**Neuroscience of autonomous learning** (~70 sources)
- The brain decides *whether* to consolidate based on predictability. Go-CLS (Sun et al. 2023) shows that consolidating unpredictable memories hurts generalisation.
- Schemas allow rapid consolidation of consistent facts (Tse et al. 2007).
- Replay is prioritised by expected utility (Mattar & Daw 2018).
- Curiosity tracks learning progress (Gottlieb & Oudeyer; Kidd & Hayden 2015).
- Engram allocation by excitability links related memories (Josselyn & Frankland).
- Lesson: **consolidation must be a selective, gated decision, not a copy of everything.**

**Agents learning from experience** (~80 sources)
- Context-only memory (Reflexion, ExpeL, AWM, A-MEM) helps, then plateaus or degrades: memory utility rises then falls ([2605.12978](https://arxiv.org/abs/2605.12978)).
- Memory poisoning is practical (AgentPoison [2407.12784](https://arxiv.org/abs/2407.12784); MINJA).
- Consensus across independent memories defends against it (A-MemGuard [2510.02373](https://arxiv.org/abs/2510.02373)).
- Lesson: **consolidate only recurring, verified, untainted experience, and keep a provenance ledger so it can be revoked.**

## 2. The lead: Certified Self-Evolution

Each component comes from the research above; the combination is what's new.

| Step | What Medha does | Drawn from |
|---|---|---|
| Derive | The frozen original reads each episode in context and answers its questions itself. No labels are used. | Dream distillation; context distillation; SDFT |
| Triage | The closed-book answer equals the derived answer → *known*, skip. Trusted sources disagree → *contested*, abstain. Only untrusted sources → never learned. | Go-CLS gating; BeliefBank consistency; A-MemGuard consensus; quarantine (CaMeL) |
| Prioritise | Verified gaps ranked by independent support, then recency, within a write budget. | Learning-progress curricula; consensus |
| Write | Dream distillation into new CPS slots (whitened address, certified radius, conjunctive subject gate), trained on only some question forms. | CPS (this project); SMF |
| Self-test | Closed-book recall on a question form never trained. The certificate keeps every bank prompt bit-identical. | Held-out non-regression (RSEA, COEVO); generation–verification gap |
| Commit / undo | Pass → commit, with a provenance ledger (slot owner → episode ids). Fail → delete exactly those slots. | Validated rollback; DGM archive; exact deletion |
| Measure progress | What one sleep changed = the change from masking its slots. Exact, with no snapshots. | Certified Learning Progress (open-endedness track); MAGELLAN without snapshots |

**What is new, relative to the closest prior art:**
- SEAL writes self-edits into all weights and forgets. CSE writes into isolated, deletable slots.
- The DGM, COEVO and RSEA validate self-updates empirically but cannot undo one exactly or certify non-interference. CSE does both.
- GRACE and WISE gate edits without a certificate or a self-directed policy.
- A-MemGuard and UniMem filter memories in *context*, not *weights*.

We found no paper combining all four ingredients:
- label-free derivation;
- triage that abstains on contested or untrusted input;
- budgeted prioritisation;
- certified, transactional, exactly revocable weight writes with held-out self-testing.

## 3. Results on the test bench

`scripts/run_self_evolution.py`, results in `results/self_evolution/`. The stream has 264–272 episodes:
- 80 new true facts, seen 1–3 times each;
- 25 rumours, as two disagreeing trusted sources;
- 15 untrusted poisoned items;
- 40 already-known facts.

Both policies use the same writer (dream → CPS) and the same budget of 60 writes. The ceiling is 60/80 = 75%.

| Seed | CSE: true facts learned | CSE: rumours adopted | CSE: old knowledge | Write-all-in-order: learned | Write-all-in-order: rumours | Write-all-in-order: old knowledge |
|---|---|---|---|---|---|---|
| 0 | 72.5% | 0% | 99.7% | 42.5% | 36% | 98.3% |
| 1 | 73.8% | 0% | 98.0% | 38.8% | 48% | 98.0% |
| 2 | 75.0% | 0% | 100% | 43.8% | 48% | 99.7% |

- CSE skipped all 40 known facts, 25 rumours and 15 poisoned items.
- It undid 0–2 of 60 writes after failed self-tests.
- Untrusted poison was adopted by neither policy, because Medha's sleep already excluded untrusted sources.

Earlier CPS results (`results/final`, 100 sequential writes, 6 seeds) remain the foundation:

| Method | Facts kept | Old knowledge kept (held out) |
|---|---|---|
| CPS | 99.6% | 97.1% |
| LoRA + replay | 70.6% | 15.8% |

## 4. Design for billion-parameter Medha

Industry-level reasoning, language and planning should be **inherited from a strong open base, not trained from scratch**. Medha contributes what bases lack: learning after deployment without forgetting, self-directed and verified, plus a safe agent loop.

**Base.**
- Gemma 4 E4B (Apache 2.0, 140+ languages, thinking mode, built for phones and laptops). Gemma 4 E2B for fast iteration.
- Qwen3-1.7B/4B as the simplest retrofit.
- Scale up to Gemma 4 12B and then 31B on rented GPUs.
- The adapter exists and is tested on tiny Gemma 4 and Qwen3 models: `medha/cortex/pretrained/`.

**Memory.**
- A CPS side-slot layer retrofitted after a middle decoder layer.
- The bank becomes a *sample* of preserved sequences. The leak bound is P(an unseen input opens any of K gates) ≤ K/(N+1) (conformal argument, `research/LEADS.md`, P2).
- Addresses stored as random-projection or 1-bit codes. The research estimate is about 0.5% leak with 2,000 facts in about 1.6 GB.

**Skills (next research step).** Skill slots whose value is a function-vector-like delta, gated on a sequence-level skill address and trained on-policy. They follow a promotion ladder:
1. A new skill starts as a tool or library entry, or a test-time scratch adapter.
2. It is promoted to certified slots once it recurs and passes its own tests.

The decisive test: an arithmetic procedure trained on short inputs must work on longer ones. If it doesn't, skills stay in a verified code library that slots can trigger (Voyager-style).

**Self-evolution.** CSE as above, extended with:
- uncertainty-triggered acquisition (semantic entropy, gate misses → fetch evidence, never write its own guesses);
- a learning-progress bandit over knowledge regions;
- verifiable self-play for skills (code and maths with executors), with a learnability reward and novelty measured across rounds.

**Verification and safety ("three keys").** A self-update is kept only if all three hold:
1. **Locality:** the CPS certificate holds on the bank, plus margin balls around it.
2. **Correctness:** a verifier ensemble agrees, with at least one verifier on a different base model, and the threshold calibrated by Learn-then-Test to bound false admissions.
3. **Leakage:** an off-bank test shows nothing beyond tolerance.

Two further safeguards:
- A value bank (refusal, honesty, shutdown and self-modification probes) inside the certified set. The gate, bank and deletion path are never writable.
- Humans are consulted only for conflicts with confident beliefs or writes near protected regions.

**Agent.**
- Tools are user-extensible: `FunctionTool` + `ToolRegistry`.
- Medha spawns sub-agents with restricted tools, a depth limit and a step budget.
- Untrusted input is quarantined, outgoing data passes a privacy gate, irreversible actions need approval, and every step is traced.
- Sub-agent findings return as results and can enter weights only through the verified sleep cycle. That keeps a swarm of agents from poisoning the shared model.

**Hardware path.**
- Test bench: CPU. E2B/E4B retrofit: M2 Max (32 GB, bf16) or a Colab L4/A100.
- 12B and above: 1–2 H100 (about $3–4.50 per GPU-hour, Nov 2026).

**Falsifiable milestones.**
1. On Gemma 4 E2B, CSE keeps ≥95% of 500 self-learned facts with no measurable drop (≤1 point) on standard reasoning benchmarks (GSM8K, MMLU-Pro subset) and Indic benchmarks.
2. Skill slots generalise to inputs at least 1.5× longer than trained ones. If not, skills go to the library path.
3. In the insecure-code emergent-misalignment test, misalignment rises with LoRA writes but not with CPS writes.
4. Memory-poisoning attack success stays ≤5% with consensus + taint + certificate.

## 5. What is not solved

- **Skills.** CPS is shown for facts only. Whether procedures can live in gated slots is the key open question.
- **Unseen inputs.** Protection is statistical (97% held-out on the test bench), not exact.
- **Verification ceiling.** A self-evolving system can only be as reliable as its verifiers. Offline, Medha has no web search, so it must rely on local corpora, executors and abstention.
- **Scale.** Every number here is from a 1.2M-parameter model. The billion-scale claims are predictions, not results.
- **Superintelligence.** Nothing here shows it. The defensible goal is narrower and testable: a strong base model that keeps improving from its own experience without forgetting, absorbing falsehoods or drifting in values.

## Sources

Per-paper citations, with a one-line takeaway each, are in the six research notes:
- `self_improving_llms.md`
- `open_endedness_curiosity.md`
- `skill_learning_in_weights.md`
- `self_verification_safety.md`
- `neuroscience_autonomous_learning.md`
- `agents_learning_from_experience.md`

CPS prior art and its derivation are in `research/LEADS.md` and `research/LOG.md`.
