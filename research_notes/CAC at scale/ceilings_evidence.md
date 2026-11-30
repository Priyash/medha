# CAC at scale: evidence for the five ceilings

*Research notes, 30 November 2026. Companion to `reports/CAC at scale.md` and `compounding_limits.md` (same folder).*

## Citation tags

- **[V]**: checked against the primary source. The number is the one recorded in `research_notes/Self evolving Medha intelligence/` or `research/LEADS.md`, and the file is named.
- **[U]**: not yet checked against the primary source. The arXiv id and the numbers are likely but must be confirmed before they go into a paper. Uncertain numbers are written as approximate ("≈") or left out.
- Two items in the brief have no confirmed primary source:
  - **Burtsev R_AI** (ecosystem supercriticality) is treated below as a *quantity to define and measure*, grounded in branching-process theory and Turing's 1950 "supercritical pile" analogy.
  - **"Red Queen-style anchored graders"** is treated as a design pattern: graders that co-evolve with the generator but are pinned to a fixed, human-verified anchor set.

---

## (a) The base reasoner's per-step ceiling

**Question.** Can "amplify (search + library + test-time RL), distil into weights, grow, repeat" compound across generations? How many generations does it last, and where does it plateau?

### Amplify-then-distil, the classical evidence

- **ExIt, Anthony, Tian & Barber 2017, arXiv 1705.08439 [U].** Tree search is the expert and a neural net the apprentice. The net is trained to imitate search, and then guides the next round of search. In Hex it beat the then-strongest program, MoHex. *For CAC:* this is the minimal amplify→distil loop. The library is a third element that ExIt lacks.
- **AlphaGo Zero, Silver et al., Nature 2017 [U]; AlphaZero, arXiv 1712.01815 [U].** MCTS is distilled into the network every iteration over millions of self-play games.
  - The 20-block network plateaued after about 3 days. The 40-block network kept improving for about 40 days to a higher Elo.
  - *For CAC:* the clearest case of many productive amplify–distil generations. **The plateau was set by network capacity, and more capacity moved it.** The verifier (the game result) is exact.
- **KataGo, Wu 2019, arXiv 1902.10565 [U].** An AlphaZero-style run that *grows the network during the run* (several size steps). It reports a large (≈50×) reduction in compute against comparable reproductions.
  - *For CAC:* the closest precedent for "amplify, distil, **grow**, repeat" in one continuous run. Growth was scheduled, not triggered by a test.
- **MuZero Reanalyse, Schrittwieser et al. 2021, arXiv 2104.06294 [U].** Old trajectories are re-searched with the current model, and the improved targets are re-distilled.
  - *For CAC:* re-solve archived tasks with the newest library and model, then distil the shorter solutions. Old data keeps paying off as the solver improves.
- **IDA, Christiano, Shlegeris & Amodei 2018, arXiv 1810.08575 [U].** Iterated amplification: a weak overseer plus copies of the model decompose a task, and the model is distilled to the amplified answers. Demonstrated only on small algorithmic tasks.
  - *For CAC:* the alignment framing. **Errors compound across generations unless each distillation step is checked.** Here that check is the sealed, executor-verified evaluation.
- **AlphaProof, Google DeepMind, Nature 2025 [U].** RL on a large set of formal statements, which were auto-formalised, plus *test-time RL* on self-generated variants of each hard problem.
  - With AlphaGeometry 2 it scored 28/42 at IMO 2024 (silver level). Some problems took days of test-time compute.
  - *For CAC:* test-time RL is amplification. The verifier is Lean, which is exact.
- **Polu et al. 2022, "Formal Mathematics Statement Curriculum Learning", arXiv 2202.01344 [U].** Expert iteration in Lean: prove what you can, train on the proofs, repeat. It beat proof search alone at matched compute, and the gains grew over iterations on miniF2F.
  - *For CAC:* matched-compute expert iteration with an exact verifier. This is the direct ancestor of the `matched` arm logic.

### Self-training on LLM reasoning (from the earlier survey)

- **STaR / RFT / ReST-EM [V]** (`self_improving_llms.md` Q1): gains for "a few iterations", then saturation.
- **Self-Improving Transformers, Lee et al., arXiv 2502.01612 [V].** Easy-to-hard self-training with exact correctness filtering went from 10-digit to 100-digit addition "without apparent saturation", sometimes with *exponential* out-of-distribution gains across rounds.
- **Mind the Gap, arXiv 2412.02674 [V].** The generation–verification gap closes in 2–3 rounds with self-verification. **With a gold verifier, diversity does not degrade.**
- **Yue et al., arXiv 2504.13837 [V].** RLVR does not expand pass@large-k beyond the base. *Distillation can add new reasoning patterns.*
- **ProRL, arXiv 2505.24864 [V].** Prolonged RL with reference resets and diverse tasks reaches problems the base fails at every k.
- **DeepSeek-R1, arXiv 2501.12948 [U].** Small models distilled from a large RL-trained reasoner beat small models trained with RL directly. *For CAC:* distilling an *amplified* teacher beats RL on the student, which is evidence for the "distil" stage.
- **Distilling System 2 into System 1, Yu et al. (Meta), arXiv 2407.06023 [U].** Several test-time methods (System 2 Attention, Rephrase-and-Respond, Branch-Solve-Merge) distil into a direct-answer model at much lower inference cost. Chain-of-thought for some maths tasks did *not* distil well.
  - *For CAC:* **not all amplification compiles.** The compilation ratio has to be measured, not assumed.

### Accumulate, don't replace

- **Shumailov et al. 2024 (Nature; arXiv 2305.17493) [V]:** replacing real data with synthetic collapses the tails.
- **Gerstgrasser et al., arXiv 2404.01413 [V]; Kazdan et al., arXiv 2410.16713 [V]:** *accumulating* synthetic with real data bounds test error independent of the number of iterations.
- **Dohmatob et al., "Strong model collapse", arXiv 2410.04840 [U]:** claims that even a small synthetic fraction can hurt in some regimes.
- *For CAC:* verified self-generated traces are not "synthetic data" in the collapse sense, because each passed an exact check. The anchor (real pretraining-like text) must still be kept in every generation's mix to protect general ability.

### Growth

- **Net2Net, Chen, Goodfellow & Shlens 2015, arXiv 1511.05641 [U]:** function-preserving widening and deepening. The grown net starts exactly where the old one was.
- **Stacking / G_stack, Du et al. 2024, arXiv 2405.15319 [U]:** depthwise stacking of a small trained model to initialise a larger one. At 7B it reaches the conventional run's loss with substantially fewer tokens (reported as ≈50% speed-up; exact figure unverified).
- **SOLAR 10.7B depth up-scaling, Kim et al. 2023, arXiv 2312.15166 [U]:** duplicate a 32-layer model, trim the seams to 48 layers, then continue pretraining. It beat larger models at release.
- **Sparse upcycling, Komatsuzaki et al. 2022, arXiv 2212.05055 [U]:** initialise an MoE from a dense checkpoint. It beats continued dense training for a fraction (≈half) of the original pretraining compute.
- *For CAC:* growth starts from a function-preserving point, so a grown student never begins below its parent. That makes a "generation gate" (the grown student must beat the parent) cheap to pass, and honest to test.

### Students surpassing teachers, and how many generations

- **Weak-to-strong, Burns et al., arXiv 2312.09390 [V]:** a strong student trained on weak labels exceeds its supervisor but not its own ceiling.
- **Born-Again Networks, Furlanello et al. 2018, arXiv 1805.04770 [U]:** same-size students distilled from teachers outperform them. Gains *shrink over successive generations* (most of the gain in the first 1–2), and ensembling generations adds more.
- **Noisy Student, Xie et al. 2019, arXiv 1911.04252 [U]:** iterating teacher → larger, noised student for a few rounds gave diminishing per-iteration gains on ImageNet.
- **Synthesis: the number of productive generations follows verifier exactness and capacity growth.**
  - Self-verified LLM loops: 1–3 rounds (R-Zero [V]; GV-gap closes in 2–3 [V]).
  - Strict data gates and novelty memory: about 10 (R-Quest [V]).
  - Exact verifier with fixed capacity: many, until capacity binds (AlphaGo Zero 20-block, Born-Again).
  - Exact verifier plus growth: the longest observed (AlphaGo Zero 40-block, KataGo, Lee et al.'s addition ladder).
  - No source I know of shows unbounded generations. Every run ended by budget or by a capacity or verifier limit.

---

## (b) Verification beyond formal domains

**Core constraint [V].** With an imperfect verifier, resampling cannot reduce the false-positive (FP) rate, so accuracy has a compute-independent ceiling (Stroebl et al., arXiv 2411.17501, `self_verification_safety.md`). **The quantity to measure and bound for each domain is the verifier's FP rate.** Learn-then-Test (arXiv 2110.01052 [V]) bounds it with finite-sample guarantees.

### Verifier families, ordered roughly by exactness

1. **Execution and formal proof (exact).** The sandbox in CAC Stage 1; Lean in AlphaProof [U]; evaluator cascades in AlphaEvolve [V].
   - **Autoformalisation extends the reach.** Wu et al. 2022, arXiv 2205.12615 [U]: an LLM translated a sizeable minority (≈25%) of competition problems into Isabelle perfectly, and training a prover on them improved miniF2F.
   - The risk is mis-formalisation. A proof of the wrong statement is an FP that the formal check cannot catch. Use round-trip informalisation plus agreement as a filter.
2. **Simulation and executable world models (exact relative to the simulator).** Code world models (WorldCoder, arXiv 2402.12275 [U]; Dainese et al., arXiv 2405.15383 [U]); OMNI-EPIC writes environments and rewards as code [V].
   - The FP rate is set by the gap between simulator and world, so the simulator itself needs validating on held-out real observations.
3. **Experiment loops (exact up to measurement noise, slow).** The AI Scientist v1/v2 [V] (its reviewer is the weak link); lab automation such as Coscientist (Boiko et al., Nature 2023 [U]).
   - For an offline Medha, "experiments" means running code, simulations or data analyses, not wet labs.
4. **Forecasting resolved by future events (exact but delayed).** Halawi et al., arXiv 2402.18563 [U], near crowd-level Brier with retrieval; ForecastBench, Karger et al., arXiv 2409.19839 [U], where expert forecasters still lead.
   - **Consistency checks for forecasters**, Paleka et al., arXiv 2412.18544 [U]: arbitrage-style logical consistency between related forecasts is measurable *now* and correlates with later accuracy. This is a *proxy verifier with a delayed anchor*.
   - *For CAC:* admit "forecasting skills" against resolved questions only. Use consistency to triage in the meantime.
5. **Round-trip and cross-lingual consistency (necessary, not sufficient).**
   - Back-translation (Sennrich et al. 2016 [U]); round-trip correctness for code, Allamanis et al., arXiv 2402.08699 [U].
   - Cross-lingual factual consistency is low in multilingual LMs: Qi, Fernández & Bisazza, arXiv 2310.10378 [U], RankC.
   - A model can be consistently wrong across languages, so consistency rejects errors but cannot confirm truth.
6. **Retrieval with provenance (as good as the corpus).**
   - SAFE agrees with crowd annotators 72% of the time and wins 76% of disagreements [V]. Conformal factuality gives 80–90% correctness guarantees by backing off specificity [V].
   - Citation quality is the weak point: ALCE, Gao et al., arXiv 2305.14627 [U], found generated citations often fail to fully support the claims.
   - **Poisoning:** AgentPoison exceeds 80% attack success at under 0.1% poison rate [V].
7. **Adversarial and oversight protocols (they raise the floor of weak judges).**
   - Debate lifts non-expert judges from 48% to 76% and humans from 60% to 88% (Khan et al., arXiv 2402.06782 [V]).
   - Prover–verifier games improve legibility and verifier robustness (Kirchner et al., arXiv 2407.13692 [V]).
   - Process supervision beats outcome supervision (Lightman et al., arXiv 2305.20050 [V]).
   - "Red Queen" graders: a grader co-trained against an adversarial generator (Rainbow Teaming, Samvelyan et al., arXiv 2402.16822 [U], is the closest named method) must stay **anchored**. Re-measure its FP rate on a fixed, human-labelled anchor set every generation, and freeze it if that rate rises. Otherwise the generator and grader can drift together (the "Grounded Proposer Paradox", arXiv 2605.22217 [V]).
8. **Self-judgement (weakest).** Intrinsic self-correction often hurts [V]. On factual QA the generation–verification gap is about 0 or negative at every scale [V]. **Facts can never be self-verified. They must come from grounded input.**

### Verifying Indian languages, culture and history without self-judgement

Assets [all U]:
- **MILU** (arXiv 2411.02538): multi-domain Indic understanding in 11 languages.
- **SANSKRITI** (2025): Indian cultural knowledge across states and union territories.
- **IndicGenBench** (arXiv 2404.16816): generation in about 29 Indic languages.
- **IndicTrans2** (arXiv 2305.16307): translation for all 22 scheduled languages.
- **IndicLLMSuite / Sangraha** (arXiv 2403.06350): curated pretraining data.
- Structured sources (Wikidata) and primary-text corpora (Wikisource; digitised government and archival publications).

Design, from the evidence above:
1. **The unit of verification is an *attributed claim*** ("Source S, of type T, states X"), not a bare fact. Historiography is contested. For contested topics the verifiable statement is what a source says, and CSE already abstains when trusted sources disagree [V, `reports/Self evolving Medha intelligence.md`].
2. **Independent-channel agreement.** A claim is admitted only if supporting passages come from at least two *independent* source families: different publishers, languages or eras. An NLI or entailment checker from a *different model family* to Medha must judge the support, because subliminal transfer needs a shared base (Cloud et al., arXiv 2507.14805 [V]).
3. **Cross-lingual round trip as a filter.** A claim extracted from a Tamil source, restated in English and checked against a Hindi or English source, must survive. This rejects translation and extraction errors. It does not confirm truth.
4. **Structured consistency.** Dates, places and relations are checked against Wikidata-style constraints: a reign's start precedes its end, and a person's birth precedes their works.
5. **Calibrated FP bound.** A rotating expert panel labels a random sample of admitted claims each cycle. Learn-then-Test then sets the admission threshold so that P(FP) ≤ α with confidence 1−δ. Expert time is spent on *sampling the verifier*, not on labelling the stream.
6. **Benchmarks are sealed evaluation only, never training signal.** MILU, SANSKRITI and IndicGenBench go in the sealed suite, and any item seen in training is retired.
- **What this cannot do:** verify claims for which no trustworthy digitised source exists (much oral tradition and many regional histories). For those, the correct behaviour is attributed reporting or abstention, not learning.

---

## (c) Frontier hardening (keeping the frontier from going stale)

- **POET [V] / Enhanced POET [V]:** environments co-evolve with agents, and transfer between environments provides stepping stones. ANNECS plateaus after about 20k iterations for POET and rises almost linearly for Enhanced POET.
- **OMNI [V]:** a model of interestingness beats learning progress alone, 82 vs 55 tasks learned. **OMNI-EPIC [V]:** tasks and rewards as code.
- **AdA, Adaptive Agent Team 2023, arXiv 2301.07608 [U]:** human-timescale adaptation in a vast XLand task space. Scaling model size and memory and a learning-progress-style curriculum all helped.
  - Hughes et al. (arXiv 2406.04268 [V]) argue AdA's novelty plateaus after about a month, and POET is bounded by its environment encoding. **Fixed task parameterisations run out of novelty.**
- **Learning-progress allocation:** SEC treats curriculum as a non-stationary bandit with absolute advantage as reward [V]. MAGELLAN predicts its own learning progress over a large goal space and learns with about 80% impossible goals [V]. CompassPlay rewards gradient alignment with target capabilities and still gains in Lean at 150 iterations [V].
- **Representation and concept expansion:**
  - DreamCoder (Ellis et al., arXiv 2006.08381 [U]) grows its DSL. Later abstractions are built from earlier ones, giving deep hierarchies, and concepts in one domain (list processing) become the vocabulary for harder tasks.
  - Progressive networks add capacity that reads old features [V].
  - Skill neologisms (arXiv 2605.04970 [V]) add per-skill token embeddings to a frozen model. They compose zero-shot and transfer out of distribution better than LoRA.
- **Transferring libraries across domains:**
  - DGM agents optimised with one model improved with others, and Python-only optimisation gained on Rust, C++ and Go [V].
  - ASI skills transfer across websites [V].
  - LILO (arXiv 2310.19791 [U]) documents abstractions in natural language ("AutoDoc"), which helped both the LLM and transfer.
- **Supercriticality (ecosystem).** Turing (1950, "Computing Machinery and Intelligence") contrasted sub-critical minds, where an idea produces less than one idea in reply, with super-critical ones, where it sets off a growing chain. In branching-process terms, a population of reproducing items with mean offspring R grows without bound with positive probability iff R > 1 (Galton–Watson, classical).
  - **R_AI, as used here:** the mean number of *new admitted abstractions*, anywhere in an ecosystem of instances, that call or are derived from a given admitted abstraction during its lifetime.
  - R_AI > 1 is the condition for a self-sustaining chain of reuse. It is measurable from the provenance ledger, because CAC already logs which helpers each solution calls.
  - The specific "Burtsev R_AI" source named in the brief is unconfirmed, so the definition above is this project's own.
- **Library rot in the 2026 agent literature [V]:**
  - Memory utility rises and then falls (arXiv 2605.12978).
  - ContinualSkillBench finds explicit skill maintenance ≈ in-context learning (0.602 vs 0.605).
  - On the Continual Learning Exam the best system clears 47.67% of levels, with a level-5 median of 8.33%.
  - SpeedRunner's cost falls to ≈1/8 of ReAct's while ASI's *rises* as its library grows.
  - **Libraries without admission tests and pruning bloat and stall.**

---

## (d) Compute

- **Test-time scaling.**
  - Large Language Monkeys (Brown et al., arXiv 2407.21787 [U]): coverage (pass@k) grows roughly log-linearly with samples over several orders of magnitude. SWE-bench Lite went from ≈16% to ≈56% with 250 samples and an exact verifier.
  - Snell et al. (arXiv 2408.03314 [U]): compute-optimal allocation is ≈4× more efficient than best-of-N. On problems where the small model has non-trivial success, FLOPs-matched test-time compute can beat a model ≈14× larger. On the hardest problems pretraining compute wins.
  - Wu et al. (arXiv 2408.00724 [U]): smaller models plus stronger inference are often compute-optimal.
- **The train–test exchange rate.**
  - Jones 2021, "Scaling scaling laws with board games", arXiv 2104.03113 [U]: for Hex, each 10× of train-time compute could replace ≈15× of test-time compute.
  - *For CAC:* distillation buys back test-time compute at a measurable rate. The compilation ratio in the report's lead is this rate, measured per generation.
- **Verifier-bound compute.** With an imperfect verifier the optimal number of attempts is often under 10 [V, Stroebl]. **More samples help only with exact verifiers.** That is a reason to keep the compounding loop in exact-verifier domains and use the others only for gated *knowledge* writes.
- **Library and search compute.** Berlot-Attwell et al. 2024, "Library Learning Doesn't: The Curious Case of the Single-Use Library", arXiv 2410.20274 [U; already summarised in `docs/experiments/CAC_STAGE1.md` Amendment 1]: in LEGO-Prover and TroVE, learned functions were rarely reused, and the gains are explained by self-correction or ensembling compute rather than reuse. **Compute matching is mandatory.** CAC Stage 1 already has the `matched` arm and the H6 and H7 endpoints.
- **Efficiency multipliers.** Algorithmic progress in LMs: Ho et al., arXiv 2403.05812 [U], found the compute needed for a fixed performance halves roughly every 8 months (wide CI). Chinchilla-optimal training uses ≈20 tokens per parameter (Hoffmann et al., arXiv 2203.15556 [U]).
- **Single device vs federation.**
  - DiLoCo (Douillard et al., arXiv 2311.08105 [U]): data-parallel training across poorly connected workers with ≈500× less communication, matching synchronous training in their setting.
  - INTELLECT-1 (Prime Intellect, arXiv 2412.01152 [U]): a ≈10B model trained across continents.
  - Federated poisoning: model-replacement backdoors (Bagdasaryan et al., arXiv 1807.00459 [U]); Byzantine-robust aggregation (Krum, Blanchard et al. 2017 [U]).
  - *For CAC:* the cheapest way to federate is a **shared library** (kilobytes of code with provenance), not shared gradients. Verification is local and replicable, and poisoning is checkable by re-execution.
- **Hardware anchors** (approximate vendor figures [U]):
  - M2 Max GPU: ≈13.6 TFLOPS fp32, 400 GB/s memory bandwidth. Decoding a 4B model at 4 bits is bandwidth-bound at a few tens of tokens per second per stream.
  - H100 SXM: ≈990 dense bf16 TFLOPS, 3.35 TB/s.
  - Rental is $3–4.50 per GPU-hour, Nov 2026 [V, `reports/Self evolving Medha intelligence.md`].

---

## (e) Library and gating at scale

- **Retrieval interference and context cost [V]:**
  - Agent success collapses from 40–50% to under 10% at 25k–150k tokens of history (`agents_learning_from_experience.md` Q1).
  - Irrelevant retrieved experience hurts.
  - Anthropic's Agent Skills use *progressive disclosure*: names and descriptions are preloaded and bodies loaded on demand. This is a text-level gate.
- **Tool and API libraries at scale:** ToolLLM (Qin et al., arXiv 2307.16789 [U]) trained retrieval over ≈16k real APIs, so retrieval is the bottleneck at that scale.
- **Hierarchy and pruning.**
  - DreamCoder's library learning is Bayesian MDL compression: admit what shortens the corpus plus the library [U].
  - Stitch (Bowers et al., arXiv 2211.16605 [U]) does the compression step orders of magnitude faster.
  - ReGAL (Stengel-Eskin et al., arXiv 2401.16467 [U]) refactors programs into shared helpers.
  - TroVE (Wang, Neubig & Fried, arXiv 2401.12869 [U]) grows and trims a toolbox, keeping it much smaller at equal or better accuracy.
  - The options framework (Sutton, Precup & Singh 1999 [U]) is the RL analogue of hierarchical skills.
- **Compiling skills into weights:**
  - Context distillation (Askell et al. 2021 [U]; Snell, Klein & Zhong, arXiv 2209.15189 [U]).
  - SDFT: the demonstration-conditioned model as its own teacher, accumulating skills sequentially without regression (arXiv 2601.19897 [V]).
  - Text-to-LoRA and Drag-and-Drop, amortised skill writers (arXiv 2506.06105, 2506.16406 [V]).
  - Skill neologisms (arXiv 2605.04970 [V]).
  - *Sparse, near-disjoint skill deltas:* ≈0.01% of parameters carries over 95% of a fine-tuned skill (Panigrahi et al., arXiv 2302.06600 [V]). RL updates touch 5–30% of parameters (arXiv 2505.11711 [V]).
- **Memory capacity at scale:**
  - Memory Layers at Scale reach 128B memory parameters and beat dense models with 2× compute (arXiv 2412.09764 [V]).
  - PEER (He 2024, arXiv 2407.04153 [U]): over a million tiny experts behind product-key retrieval, with a better compute–perplexity trade-off than dense FFN or coarse MoE.
  - Product keys (Lample et al., arXiv 1907.05242 [V, LEADS]).
  - Classical associative-memory capacity: Hopfield ≈0.14N patterns for N units (Amit, Gutfreund & Sompolinsky 1985 [U]). Willshaw nets with sparse codes hold far more [U]. Dense associative memories have super-linear to exponential capacity (Krotov & Hopfield 2016; Demircigil et al. 2017; Ramsauer et al., arXiv 2008.02217 [U]). The delta rule holds at most d orthogonal keys (Schlag et al., arXiv 2102.11174 [V, LEADS]).
  - *For CPS:* appended slots scale with slot count, not with d. The binding constraint is the **certificate**, not storage.
- **Scaling CPS certificates [V, `research/LEADS.md` P2]:**
  - A conformal sampled bank gives P(an unseen preserved sequence opens any of K gates) ≤ K/(N+1) + K·δ_ann. Empirically any-gate ≈ 0.36·K/(N+1).
  - Querying through a recall-guaranteed ANN (PQR-Search, arXiv 2611.07579) costs ≈1.6 GB of 1-bit codes plus a ≈26 GB rerank store for 2,000 facts on Gemma 4 E4B.
  - Certified Mechanistic Edits (arXiv 2610.03502 [V]): **no finite black-box test can certify region behaviour**, so certificates are bank-level or statistical, never universal.
- **Gating for skills (not facts) is still undemonstrated in CPS** [V, `reports/Self evolving Medha intelligence.md` §5]. The decisive test (an arithmetic procedure trained on short inputs works on longer ones) has not been run.
