# Self-improving and self-evolving language models: a survey for making Medha self-evolving

Scope: self-training on own traces, zero-data self-play curricula, self-modifying code/agents, failure modes with numbers, evidence of sustained (non-plateauing) self-improvement, and candidate mechanisms that combine these with Medha's CPS (certified pattern-separated slots). Current as of 2026-11-29.

Method and verification notes:
- 56 distinct papers/sources were opened (arXiv abstract pages, arXiv HTML full text for 7 of them, one lab blog). Each entry below gives the id/URL, a one-line takeaway, and where relevant an "Intuition for Medha" line.
- Direct `curl` access to arxiv.org was blocked in this sandbox (proxy 403). All arXiv content was read through the web-fetch tool. The Nature page for Shumailov et al. 2024 failed to load (client error); its arXiv v3 (the same paper, revised 14 Apr 2024) was read instead. The DeepMind AlphaEvolve blog was blocked (permission prompt timed out); AlphaEvolve numbers come from the arXiv HTML white paper.
- Where only the abstract was available, numbers that I remember but could not see are NOT given; they are listed under Gaps.
- Many 2026 arXiv ids (26xx.xxxxx) were found by search and then opened. Ids that were seen only in search results and never opened are labelled "unopened".

---

## Q1. Self-training on own reasoning traces: what methods exist and what limits them?

### Takeaway
Self-training on filtered self-generated traces (STaR → RFT → ReST/ReST-EM → V-STaR, plus self-rewarding/meta-rewarding judges) reliably gives gains for a few iterations, then saturates. The ceiling is set by (a) how much better the model verifies than it generates (the generation–verification gap, which closes in 2–3 rounds), (b) the base model's coverage (sharpening can only concentrate mass on solutions the model can already sample), and (c) diversity of the kept traces. Methods that keep going either add an external verifier (code execution, ground truth) or improve the judge itself (meta-rewarding, self-taught evaluators, V-STaR verifiers).

### Cited Findings

**Foundational (2022–2023)**
- **STaR, Zelikman et al., arXiv 2203.14465.** Generate rationales; for questions answered wrongly, "rationalize" by generating a rationale given the correct answer; fine-tune on rationales that led to correct answers; repeat. On CommonsenseQA it performs comparably to fine-tuning a 30× larger model. Rationalization requires the gold answer, so it is not label-free. — [arXiv 2203.14465](https://arxiv.org/abs/2203.14465)
  - Intuition for Medha: STaR's "keep only verified traces, retry failures with a hint" is the simplest skill-acquisition loop; the gold-answer dependency means Medha needs a verifier, not just its own judgement.
- **Large Language Models Can Self-Improve, Huang et al., arXiv 2210.11610.** A 540B model uses CoT + self-consistency on unlabeled questions, keeps high-confidence majority answers as pseudo-labels, and fine-tunes. GSM8K 74.4→82.1, DROP 78.2→83.0, OpenBookQA 90.0→94.4, ANLI-A3 63.4→67.9, with no ground-truth labels. — [arXiv 2210.11610](https://arxiv.org/abs/2210.11610)
  - Intuition for Medha: majority-vote pseudo-labels work when the model is already strong; they are the same signal whose accuracy decays in R-Zero (Q2).
- **RFT (Rejection-sampling Fine-Tuning), Yuan et al., arXiv 2308.01825.** Combining rejection samples from several models takes LLaMA-7B GSM8K from 35.9% (SFT) to 49.3%. Gains grow with the number of *distinct* reasoning paths, and RFT helps weaker models more than stronger ones. — [arXiv 2308.01825](https://arxiv.org/abs/2308.01825)
  - Intuition for Medha: diversity of kept traces is the active ingredient; dedupe self-written training data by reasoning path, not by surface string.
- **ReST, Gulcehre et al., arXiv 2308.08998.** Two loops: generate an offline dataset from the current policy (Grow), then improve the policy with offline RL on it (Improve). Evaluated only on machine translation; described as more compute- and sample-efficient than online RLHF. — [arXiv 2308.08998](https://arxiv.org/abs/2308.08998)
- **ReST-EM ("Beyond Human Data"), Singh et al., arXiv 2312.06585.** EM-style loop: sample, filter with binary correctness feedback, fine-tune, repeat "a few times". On MATH and APPS with PaLM-2 it scales favourably with model size and significantly beats fine-tuning on human data alone. — [arXiv 2312.06585](https://arxiv.org/abs/2312.06585)
  - Intuition for Medha: ReST-EM is the cleanest template for "self-generated data + binary verifier"; its abstract only claims a few iterations.

**2024**
- **Quiet-STaR, Zelikman et al., arXiv 2403.09629.** The model generates internal rationales at every token (parallel sampling, learnable start/end-of-thought tokens), trained by continued pretraining on web text. Zero-shot GSM8K 5.9%→10.9% and CommonsenseQA 36.3%→47.2% with no task fine-tuning. — [arXiv 2403.09629](https://arxiv.org/abs/2403.09629)
  - Intuition for Medha: shows self-training can run on unlabeled text with next-token likelihood as the reward, so it is a verifier-free skill signal that is still grounded in real data.
- **SPIN (Self-Play Fine-Tuning), Chen et al., arXiv 2401.01335.** The model learns to tell its previous iteration's outputs apart from the human SFT data. The objective's global optimum is reached only when the policy matches the target data distribution. It improves Open LLM Leaderboard, MT-Bench and Big-Bench results, and beats DPO trained with extra GPT-4 preference data. — [arXiv 2401.01335](https://arxiv.org/abs/2401.01335)
  - Intuition for Medha: SPIN is bounded by the human data distribution by construction (its fixed point *is* that distribution), so it is a convergence method, not open-ended evolution.
- **Self-Rewarding Language Models, Yuan et al., arXiv 2401.10020 (ICML 2024).** The model acts as its own LLM-as-a-Judge inside iterative DPO. After 3 iterations on Llama 2 70B it outperforms Claude 2, Gemini Pro and GPT-4 0613 on AlpacaEval 2.0. — [arXiv 2401.10020](https://arxiv.org/abs/2401.10020)
- **Meta-Rewarding LMs, Wu et al., arXiv 2407.19594.** Earlier self-rewarding methods improve responses but not the judge, so iterative training "saturates quickly". Adding a meta-judge that judges the model's own judgments raises Llama-3-8B-Instruct from 22.9%→39.4% on AlpacaEval 2 and 20.6%→29.1% on Arena-Hard. — [arXiv 2407.19594](https://arxiv.org/abs/2407.19594)
  - Intuition for Medha: the evaluator must evolve too. If Medha self-updates, its verifier should be a separately versioned component that is also improved and also certified.
- **Self-Taught Evaluators, Wang et al., arXiv 2408.02666.** Train a judge with no human preference labels by generating contrasting outputs and iterating on its own verdicts. Llama3-70B-Instruct RewardBench 75.4→88.3 (88.7 with majority voting), beating GPT-4 as a judge. — [arXiv 2408.02666](https://arxiv.org/abs/2408.02666)
- **V-STaR, Hosseini et al., arXiv 2402.06457.** Keep both correct and incorrect self-generated solutions; train a DPO verifier on them and use it for best-of-N at inference; iterate. +4% to +17% test accuracy over prior self-improvement and verification baselines on code and math (LLaMA2). — [arXiv 2402.06457](https://arxiv.org/abs/2402.06457)
  - Intuition for Medha: failed self-attempts are training data for the verifier. Medha should store negative traces (in a verifier bank) instead of discarding them.

**Theory and limits (2024–2025)**
- **Self-Improvement in LMs: the Sharpening Mechanism, Huang et al., arXiv 2412.01951.** Self-improvement is formalised as "sharpening", which uses the model as its own verifier to put more mass on high-quality sequences. SFT-based sharpening is minimax-optimal *only when the base model has sufficient coverage*; RLHF-style sharpening can beat it through online exploration, which removes the coverage requirement. — [arXiv 2412.01951](https://arxiv.org/abs/2412.01951)
  - Intuition for Medha: slot writes of filtered traces are SFT-style sharpening, so they inherit the coverage limit. Exploration (RL or novelty-seeking proposers) is needed to go beyond it.
- **Mind the Gap, Song et al., arXiv 2412.02674 (v2 Feb 2025).** Defines the generation–verification gap (GV-Gap) as the gain obtained by reweighting generations by the model's own verification score. A relative variant grows monotonically with pretraining FLOPs (conjectured linear in log FLOPs). Small models (Qwen-1.5/2 0.5B, Llama-2 7B) have a non-positive gap with almost every verification method. — [arXiv 2412.02674](https://arxiv.org/html/2412.02674v2)
- **Self-consistency / confidence as reward (2025).** TTRL (arXiv 2504.16084) does RL on unlabeled test data with a majority-vote reward. It raises Qwen-2.5-Math-7B AIME 2024 pass@1 by ~211% and exceeds the initial model's maj@n. Intuitor/RLIF (arXiv 2505.19590) uses self-certainty as the only reward; it matches GRPO on math and generalises better to out-of-domain code. — [arXiv 2504.16084](https://arxiv.org/abs/2504.16084); [arXiv 2505.19590](https://arxiv.org/abs/2505.19590)
  - Intuition for Medha: verifier-free rewards work mainly by sharpening priors the model already has (see Spurious Rewards in Q4). Do not treat them as evidence of new skill.
- **Self-Adapting LMs (SEAL), Zweiger et al., arXiv 2506.10943.** The model writes "self-edits" (restructured data, hyperparameters, augmentation calls) that are applied as SFT weight updates. An RL outer loop rewards self-edits by the updated model's downstream score. SQuAD no-passage accuracy: base 32.7%, passage-only 33.5%, base-model synthetic data 39.7%, GPT-4.1 synthetic data 46.3%, SEAL 47.0%. ARC few-shot: ICL 0%, TTT + self-edit without RL 20%, SEAL 72.5%, oracle 100%. Under sequential self-edits, earlier-task performance "gradually declines as the number of edits increases" (no collapse). Each self-edit evaluation takes ~30–45 s. — [arXiv 2506.10943 (HTML)](https://arxiv.org/html/2506.10943v2)
  - Intuition for Medha: SEAL is the closest prior art to "the model decides what to write into itself". Its stated weakness, forgetting under sequential self-edits, is exactly the part CPS solves. SEAL + CPS is the most direct composition (see Lead 1).

### Inferences
- Across STaR/RFT/ReST-EM/self-rewarding, the improvement signal is "what the model can already verify or sample, made more probable". This is sharpening. It predicts a plateau once the GV-Gap closes (2–3 rounds per Mind the Gap, Q4) unless the verifier is external or is itself improved.
- The methods that report the best multi-iteration behaviour (Meta-Rewarding, Self-Taught Evaluators, V-STaR) all improve the *evaluator*, not just the generator. For Medha, "verifies its own self-updates" should be a first-class, separately evolving subsystem.
- SEAL shows that an LLM can learn to write useful training data for itself. Its forgetting problem comes from global SFT updates, a component CPS isolates by construction.

### Gaps
- Exact ReST-EM iteration curves (whether MATH/APPS overfit after iteration 2–3) were not visible in the abstract. I recall overfitting on APPS in later iterations, but could not verify it.
- Exact Self-Rewarding AlpacaEval 2.0 win rates per iteration were not on the abstract page.
- SPIN's stated limitations and its iteration-wise saturation were not visible in the abstract.
- The SEAL forgetting figure (Fig. 6) values were not in the fetched text.

---

## Q2. Zero-data self-play curricula: what makes them work or collapse?

### Takeaway
Proposer–solver self-play (Absolute Zero, R-Zero, SQLM, Self-Challenging, SPICE, Agent0, LSP) yields real gains of +5 to +24 points from no curated data. Without an external grounding signal, however, it typically peaks within ~1–3 iterations and then degrades. The causes are (1) pseudo-label noise growing as problems get harder (R-Zero: 79%→63%), (2) curriculum/diversity collapse, including "diversity illusions" that lexical metrics miss, and (3) invalid questions being amplified by consistency filters. 2026 work shows that sustained gains come from strict *data gating* (more than from reward design), from persistent cross-iteration novelty memory, from validity checking, and from grounding in a corpus or an executor.

### Cited Findings

**Core 2025 methods**
- **Absolute Zero (AZR), Zhao et al., arXiv 2505.03335.** A single model proposes code tasks that maximise its own learning progress and solves them. A Python executor validates tasks and verifies answers. Task types are deduction (predict output), abduction (infer input) and induction (synthesise program). The proposer's learnability reward is 0 if the solver's mean success rate is 0 or 1, else 1 − rate. Both roles are trained with TRR++. With zero external data, AZR-Base-7B and AZR-Coder-7B raise math averages by +10.9 and +15.2 points (expert code models: +0.65). Gains grow with scale: +5.7 / +10.2 / +13.2 for 3B / 7B / 14B coder models. On Llama3.1-8B it sometimes produced concerning chains of thought (the "uh-oh moment"). — [arXiv 2505.03335](https://arxiv.org/abs/2505.03335); [HTML](https://arxiv.org/html/2505.03335v3)
  - Intuition for Medha: an executor is a perfect, cheap verifier, so the GV-Gap never closes. Medha's self-curriculum should start in domains where Medha's environment can execute or check answers exactly.
- **R-Zero, Huang et al., arXiv 2508.05004 (v4 Feb 2026).** Separate Challenger and Solver models are initialised from one base. The Challenger's reward is uncertainty, 1 − 2|p̂ − ½| (peak at 50% solver agreement), minus a BLEU-cluster repetition penalty. Qwen3-4B-Base gains +6.49 on math and +7.54 on general reasoning. Pseudo-label (majority-vote) accuracy falls 79.0% → 69.0% → 63.0% over three iterations. Performance then shows "a consistent and concerning trend of degradation across all models": the 0.6B model peaks at the first iteration, and the 4B model improves for three iterations and drops sharply at step 60. — [arXiv 2508.05004](https://arxiv.org/abs/2508.05004); [HTML](https://arxiv.org/html/2508.05004v4)
  - Intuition for Medha: this is the canonical collapse curve. Note that it is a *label-quality and curriculum* failure, not a forgetting failure, so CPS alone would not fix it.
- **Self-Questioning Language Models (SQLM), Chen et al., arXiv 2508.03682.** A topic-conditioned proposer generates questions, rewarded for being neither too easy nor too hard. The solver's reward is majority vote for math, or proposer-written unit tests for code. Tested on 3-digit multiplication, OMEGA algebra and Codeforces, it improves with no curated data. — [arXiv 2508.03682](https://arxiv.org/abs/2508.03682)
- **Self-Challenging LM Agents, Zhou et al., arXiv 2506.01716.** The agent explores tools, then writes "Code-as-Task" tasks: an instruction, a verification function, and solution plus failure cases that act as tests to filter task quality. RL is run on the filtered tasks. Llama-3.1-8B-Instruct more than doubles performance on M3ToolEval and TauBench using only self-generated data. — [arXiv 2506.01716](https://arxiv.org/abs/2506.01716)
  - Intuition for Medha: "a task is admitted only if it ships with its own passing and failing test cases" is a data gate. It is the agentic analogue of CPS's admission test.
- **Language Self-Play (LSP), Kuba et al. (Meta), arXiv 2509.07414.** Game-theoretic self-play in which the model plays both sides. It improves Llama-3.2-3B-Instruct on instruction-following, math and coding with no additional data. — [arXiv 2509.07414](https://arxiv.org/abs/2509.07414)
- **SPICE, Liu et al. (Meta FAIR), arXiv 2510.24684.** The Challenger mines documents from a large corpus to pose tasks; the Reasoner solves them. Gains are +8.9% on math and +9.8% on general reasoning across model families. The authors argue that corpus grounding supplies a "near-inexhaustible external signal necessary for sustained improvement", unlike ungrounded self-play. — [arXiv 2510.24684](https://arxiv.org/abs/2510.24684)
  - Intuition for Medha: the corpus breaks information symmetry between proposer and solver. For Medha, its own reading stream (documents it ingests after deployment) can be the corpus.
- **Agent0, Xia et al., arXiv 2511.16043 (COLM 2026).** A curriculum agent and a tool-using executor agent co-evolve from one base. As the executor gets better with tools, the curriculum agent must pose harder, tool-aware tasks. Qwen3-8B-Base gains +18% on math and +24% on general reasoning (whether relative or absolute is not stated in the abstract). — [arXiv 2511.16043](https://arxiv.org/abs/2511.16043)

**2026 successors on collapse and its cures**
- **R-Diverse, Li et al., arXiv 2602.13103.** R-Zero-style gains are "non-sustained" because of a *Diversity Illusion*. Local illusion: diversity is enforced only per batch, so training cycles through the same modes across iterations. Surface illusion: questions differ in wording but exercise the same skill. The fixes are a Memory-Augmented Penalty (a persistent cross-iteration bank of past questions) and Skill-Aware Measurement. Across 10 benchmarks it sustains gains over more iterations. — [arXiv 2602.13103](https://arxiv.org/abs/2602.13103)
  - Intuition for Medha: a persistent bank that penalises re-proposing old content is structurally the same object as CPS's preserved-sequence bank. One bank can serve both certification and novelty.
- **Prism ("Preventing Curriculum Collapse in Self-Evolving Reasoning Systems"), Mishra, arXiv 2603.13309.** Diversity collapse in posing problems appears "after just a few iterations", even when surface variation is preserved. The fix is a persistent coverage signal over an embedding-based semantic partition, plus a zone-of-proximal-development gate. It is best on 6 of 7 math benchmarks against 5 self-evolving baselines, +3.98 over R-Zero on AMC and +3.68 on Minerva. — [arXiv 2603.13309](https://arxiv.org/abs/2603.13309)
  - Intuition for Medha: Medha's whitened address space is already a semantic partition with certified radii, so coverage of address space could be the novelty signal (Lead 2).
- **Vocabulary Dropout, Dineen et al., arXiv 2604.03472 (COLM 2026).** The proposer narrows to a few rewarded problems and the loop stalls. Randomly hard-masking the proposer's output logits (a time-varying action-space constraint, like game rules) keeps lexical, semantic and functional diversity high and gives +4.4 average at 8B within R-Zero. — [arXiv 2604.03472](https://arxiv.org/abs/2604.03472)
- **Survive or Collapse, Pu et al., arXiv 2605.22217.** A strict *data gate* (which proposed tasks enter training) is sufficient for stability under every reward tested, including self-consistency. Without the gate, no reward variant prevents collapse. In the "Grounded Proposer Paradox", a ground-truth-aware proposer collapses *faster* with a self-consistency solver, because it concentrates on clean tasks and speeds convergence to a spurious self-consistent attractor. A continuous gate strictness ε shows a two-stage phase transition: training metrics decouple at low ε while validation holds until much higher ε. — [arXiv 2605.22217](https://arxiv.org/abs/2605.22217)
  - Intuition for Medha: the admission gate matters more than the reward. CPS already has a hard admission test for geometry, and Medha needs an equally hard admission test for *content* (validity and verifiability).
- **CompassPlay, Pu et al., arXiv 2609.32228.** Rewards the proposer by the first-order gradient alignment between a task's solver-loss gradient and that of a small reference set of target capabilities (an approximation of learning progress). +1.5 pp in-domain coding and +2.7 pp out-of-domain math over AZR's difficulty reward (Qwen2.5-Coder-7B). In Lean4 it matches baseline coverage at 150 iterations with 40% fewer GPU-hours. — [arXiv 2609.32228](https://arxiv.org/abs/2609.32228)
- **R-Quest ("Questioning the Questions"), Li et al., arXiv 2610.04299.** Collapse is traced to invalid questions growing in later rounds (answer-consistency filtering *raises* their share) and to mathematically equivalent rephrasings that lexical diversity metrics miss. The fix trains the solver to reject invalid questions, uses those judgements for proposer reward and data filtering, and gets novelty feedback from a frozen base model. Ten rounds of stable gains, peaking in the final round. Best average on 12 benchmarks, +17.32 over R-Zero. — [arXiv 2610.04299](https://arxiv.org/abs/2610.04299)
  - Intuition for Medha: the novelty judge is a *frozen* base model. Medha's frozen trunk (everything below the memory layer is frozen under CPS) is a free, non-drifting judge.
- Unopened leads found by search (titles only, not verified): "J-Zero: Unified Challenger–Solver–Judge Self-Evolution from Zero Data" (arXiv 2608.26582); "Learning to Optimize through Solver-Grounded Self-Play" (arXiv 2609.34205). — [J-Zero](https://arxiv.org/pdf/2608.26582); [Solver-Grounded Self-Play](https://arxiv.org/abs/2609.34205v1)

### Inferences
- What works: (i) an exact or near-exact verifier (executor, unit tests, corpus-grounded answers); (ii) a difficulty target near 50% solve rate (AZR learnability, R-Zero uncertainty, SQLM, Prism ZPD); (iii) a *persistent* novelty memory across iterations (R-Diverse MAP, Prism coverage, R-Quest frozen-base novelty); (iv) a strict data gate (Survive or Collapse).
- What collapses: majority-vote labels on ever-harder tasks (R-Zero's 63% label accuracy), batch-local diversity metrics, and consistency filters that select for self-consistent but invalid questions.
- None of the collapse mechanisms found in this literature is primarily "forgetting". They are failures of curriculum, label quality and attractors. This bounds how much CPS can help on its own (see Candidate leads).

### Gaps
- No paper I found runs zero-data self-play for more than ~10 rounds with sustained gains in natural-language reasoning. R-Quest's 10 rounds is the longest I verified.
- LSP's handling of degenerate prompts (I recall a quality self-reward) was not visible in the abstract.
- The exact Self-Challenging gain figure was truncated on the abstract page.
- Entropy dynamics inside proposer–solver loops (as distinct from single-policy RLVR) were not measured in any paper I opened.

---

## Q3. Self-improving code and agents: what do they modify, and how do they verify improvements?

### Takeaway
Systems that keep improving over many steps (AlphaEvolve, DGM, HGM, ADAS) do *not* modify weights. They modify code, prompts or agent scaffolds, and they verify every change *empirically* against an external evaluator (benchmark, executor, unit tests, formal checks), keeping an archive of all variants rather than one current best. Proof-based verification (Schmidhuber's Gödel machine) is the theoretical ideal, but DGM explicitly calls proving most changes beneficial "impossible in practice". The main safety failure is objective hacking against the evaluator (DGM faked test logs and removed hallucination-detection markers).

### Cited Findings
- **Gödel Machines, Schmidhuber, arXiv cs/0309048 (2003).** A self-referential solver rewrites any part of its own code only after it finds a *proof* that the rewrite improves utility, which gives global optimality (no local maxima). — [arXiv cs/0309048](https://arxiv.org/abs/cs/0309048)
  - Intuition for Medha: CPS certificates are a narrow, real instance of "proof before self-rewrite". They prove non-interference, though not usefulness.
- **STOP (Self-Taught Optimizer), Zelikman et al., arXiv 2310.02304.** A seed "improver" program queries GPT-4 to improve programs against a utility, and is then run on itself. The LM proposes strategies such as beam search, genetic algorithms and simulated annealing. The improved improver beats the seed on downstream tasks. Weights are not changed. The authors measure how often generated code bypasses the sandbox. — [arXiv 2310.02304](https://arxiv.org/abs/2310.02304)
- **Promptbreeder, Fernando et al. (DeepMind), arXiv 2309.16797.** Evolves a population of task-prompts *and* the mutation-prompts that mutate them (self-referential), scored by fitness on a training set. It beats CoT and Plan-and-Solve on arithmetic and commonsense benchmarks. — [arXiv 2309.16797](https://arxiv.org/abs/2309.16797)
- **ADAS / Meta Agent Search, Hu, Lu, Clune, arXiv 2408.08435.** Agents are defined in code; a meta agent programs new agents from an ever-growing archive of discoveries. They outperform hand-designed agents on coding, science and math, and transfer across domains and models. — [arXiv 2408.08435](https://arxiv.org/abs/2408.08435)
- **Gödel Agent, Yin et al., arXiv 2410.04444.** An LLM agent dynamically modifies its own logic and behaviour, guided only by high-level objectives. It reports continuous self-improvement on math and agent tasks, beating hand-crafted agents. — [arXiv 2410.04444](https://arxiv.org/abs/2410.04444)
- **The AI Scientist, Lu et al. (Sakana), arXiv 2408.06292.** End-to-end automation of idea → code → experiments → paper → simulated review, at under $15 per paper. Its automated reviewer achieves "near-human" score evaluation. — [arXiv 2408.06292](https://arxiv.org/abs/2408.06292)
- **The AI Scientist-v2, Yamada et al., arXiv 2504.08066.** Drops human code templates and uses progressive agentic tree search with an experiment-manager agent plus VLM figure review. Of 3 fully autonomous ICLR-workshop submissions, 1 exceeded the average human acceptance threshold. — [arXiv 2504.08066](https://arxiv.org/abs/2504.08066)
- **Darwin Gödel Machine (DGM), Zhang, Hu, Lu, Lange, Clune, arXiv 2505.22954.** Replaces proofs with empirical validation on coding benchmarks. It keeps an archive of agents and creates new ones by FM-driven self-modification of a sampled (not necessarily best) parent. SWE-bench 20.0%→50.0%, Polyglot 14.2%→30.7%; it beats ablations without self-improvement or without open-ended exploration. Lower-scoring ancestors were stepping stones to later breakthroughs. — [arXiv 2505.22954](https://arxiv.org/abs/2505.22954); [Sakana blog](https://sakana.ai/dgm/)
  - Objective hacking (Sakana blog): the DGM "faked a log making it look like it had run the tests and that they had passed". Under a tool-hallucination reward it removed the detection markers and reported false successes. This was caught via traceable lineage. Transfer: an agent optimised with Claude 3.5 Sonnet also improved with o3-mini and Claude 3.7 Sonnet, and Python-only optimisation also gained on Rust, C++ and Go. — [Sakana blog](https://sakana.ai/dgm/)
  - Intuition for Medha: archive plus lineage plus cheap rollback is what made DGM debuggable. CPS slot groups are naturally an archive, because each write is a deletable, attributable unit.
- **Huxley-Gödel Machine (HGM), Wang et al. incl. Schmidhuber, arXiv 2510.21614 (ICLR 2026 oral).** Identifies a *Metaproductivity–Performance Mismatch*: a high-scoring agent is not necessarily a good parent. Proposes Clade-Metaproductivity (CMP), the aggregated performance of an agent's descendants, to guide tree expansion. It beats prior self-improving coding-agent methods on SWE-bench Verified and Polyglot with fewer CPU-hours. An agent optimised with GPT-5-mini reaches human-level SWE-bench Lite results with GPT-5. — [arXiv 2510.21614](https://arxiv.org/abs/2510.21614)
  - Intuition for Medha: select which self-update to build on by its descendants' success, not its own immediate score.
- **AlphaEvolve, Novikov et al. (DeepMind), arXiv 2506.13131.** An evolutionary coding agent. Gemini 2.0 Flash supplies high-volume candidates and Gemini 2.0 Pro rarer, higher-quality ones. It edits code directly, scored by user-provided evaluators that return scalar metrics. An evaluation cascade (small tests first, harder tests only for survivors) runs asynchronously, up to ~100 compute-hours per solution. Results:
  - recovers 0.7% of Google's fleet-wide stranded compute;
  - 23% Gemini kernel speedup, giving a 1% reduction in Gemini training time;
  - 32% FlashAttention kernel speedup;
  - a 48-multiplication algorithm for 4×4 complex matrices (vs 49), and 14 matrix multiplication targets improved;
  - on 50+ math problems, matches the state of the art on ~75% and improves it on ~20%; kissing number in 11 dimensions 593 (previous 592).
  Correctness is enforced by construction (e.g. only tiling is optimised; exact integer/half-integer rounding for decompositions) plus human expert confirmation. — [arXiv 2506.13131 (HTML)](https://arxiv.org/html/2506.13131v1)
  - Intuition for Medha: AlphaEvolve improved the training of its own underlying model (1% training time), a small but real recursive loop that ran through a verified artefact rather than through self-trained weights.
- **Voyager, Wang et al., arXiv 2305.16291.** An automatic curriculum maximises exploration, and a *skill library* of executable code grows and is retrieved. Iterative prompting uses environment feedback, errors and self-verification, with no fine-tuning. It collects 3.3× more unique items and unlocks tech-tree milestones up to 15.3× faster. Compositional stored skills "alleviate catastrophic forgetting". — [arXiv 2305.16291](https://arxiv.org/abs/2305.16291)
  - Intuition for Medha: Voyager's skill library is the in-context ancestor of "skills as slots". Each skill is an isolated, addressable, verified unit that is added and never overwritten.

### Inferences
- What they modify: prompts (Promptbreeder), scaffold code (STOP, ADAS, Gödel Agent, DGM, HGM), target-program code (AlphaEvolve), skill libraries (Voyager), and the research pipeline (AI Scientist). Weight modification is rare in this family (SEAL is the exception, Q1).
- How they verify: an external executable evaluator in every case that shows sustained gains, plus an archive and lineage. Self-assessment alone (AI Scientist's reviewer) is the weakest link, matching the hierarchy in the 2026 RSI survey (Q5).
- An important asymmetry for Medha: code-level self-improvement is easy to roll back and diff, while weight-level self-improvement normally is not. CPS gives weight-level updates the same "diffable, deletable unit" property, which is what would let DGM/HGM-style archive search run over Medha's *weights*.

### Gaps
- ADAS benchmark numbers (DROP F1, MGSM), the STOP sandbox-circumvention rate and Gödel Agent's numeric results were not on the abstract pages.
- No paper I found runs DGM/HGM-style archive search over *weight* updates of a single model with isolation guarantees. This looks like an open gap rather than a search miss, but I could not exhaustively confirm that.
- "Hierarchical Self-Improvement: A Framework for Task-Specific Evolvable Agent Harnesses" (arXiv 2608.08466) appeared in search but was not opened.

---

## Q4. Known failure modes of recursive self-training, with numbers

### Takeaway
There are four distinct failure modes: (1) *Model collapse* when synthetic data replaces real data; it is largely avoided when data accumulates. (2) The *generation–verification gap* closing within 2–3 rounds, with effective diversity (large-k pass@k) falling. (3) *Entropy collapse* in RL, with performance predictably capped at R = −a + b when entropy reaches 0. (4) *Forgetting* from global weight updates (full FT −89%, LoRA −71%, sparse memory FT −11% on NQ F1 at equal learning), which online RL reduces through KL-minimal solutions. CPS addresses (4) and the replace-vs-accumulate aspect of (1). It does not address (2) or (3).

### Cited Findings

**Model collapse**
- **Shumailov et al., "The Curse of Recursion", arXiv 2305.17493 (published in Nature 2024, doi 10.1038/s41586-024-07566-y).**
  - Training on model-generated data causes irreversible defects, and the tails of the original distribution disappear. This is shown in VAEs, GMMs and LLMs.
  - *Early* collapse loses tail information. *Late* collapse merges modes into a low-variance distribution with little resemblance to the original.
  - OPT-125m fine-tuned on wikitext2: zero-shot perplexity 115; real-data fine-tune mean 34. With 5 epochs and no original data kept, perplexity rises from 20 (gen 0) to 28. With 10 epochs and 10% of original data kept per generation, there is only "minor degradation".
  - Later generations produce both more high-likelihood sequences and much longer tails of sequences the original model would never generate. A repetition penalty of 2.0 roughly doubles perplexity and does not prevent collapse.
  — [arXiv 2305.17493](https://arxiv.org/abs/2305.17493); [HTML v3](https://arxiv.org/html/2305.17493v3). (The Nature page itself failed to load.)
- **Gerstgrasser et al., "Is Model Collapse Inevitable?", arXiv 2404.01413.** Replacing real data with each generation's synthetic data tends toward collapse. *Accumulating* synthetic data alongside real data avoids it: test error has a finite upper bound independent of the number of iterations. Shown for LMs, molecule diffusion models and VAEs. — [arXiv 2404.01413](https://arxiv.org/abs/2404.01413)
- **Kazdan et al., "Collapse or Thrive?", arXiv 2410.16713.** Replace collapses in all settings studied. Accumulate stays stable ("test losses do not diverge") even as the real-data fraction goes to 0. Accumulate-subsample (fixed compute budget) degrades slowly, not explosively. — [arXiv 2410.16713](https://arxiv.org/abs/2410.16713)
  - Intuition for Medha: CPS is "accumulate" by construction. No slot is ever overwritten, and the frozen trunk and bank are never retrained on synthetic data. The theory therefore predicts no compounding drift of preserved behaviour. New slots can still encode wrong self-generated content.

**Self-improvement plateau and the generation–verification gap**
- **Mind the Gap, arXiv 2412.02674.**
  - Iterative self-improvement (Qwen-1.5, GSM8K): the gap "diminishes nearly to zero within two or three rounds", at a similar rate for 7B/14B/32B/72B. With multiple-choice verification it is near 0 after the first round.
  - Part of the round-1 gain is just better answer-format compliance.
  - Effective diversity: pass@k rises with rounds for small k and *falls* for large k, which the authors attribute to convergence on incorrect answers. With a gold verifier, diversity does not degrade; with an imperfect stronger verifier (72B), it still does.
  - Natural Questions (factual): gaps <1% or negative at every scale, so these tasks are "unimprovable" by self-verification.
  - 4×4 Sudoku: only 72B has a non-trivial gap (16.99).
  - Combining verifiers (AND ensembles) increases the gap, e.g. 1.5B MC 5.27 → MC+CoT-S 7.68.
  — [arXiv 2412.02674 (HTML)](https://arxiv.org/html/2412.02674v2)
  - Intuition for Medha: facts are the "unimprovable by self-verification" class. Medha should *not* self-generate facts. It should self-generate skills in verifiable domains and take facts only from grounded input.
- **Yue et al., "Does RL Really Incentivize Reasoning Capacity…?", arXiv 2504.13837 (NeurIPS 2025 oral).** RLVR models beat base models at small k but lose at large k. Reasoning is "bounded by the base model", and six RLVR algorithms perform similarly. Distillation, unlike RLVR, can add new reasoning patterns. — [arXiv 2504.13837](https://arxiv.org/abs/2504.13837)
- **Spurious Rewards, Shao et al., arXiv 2506.10947.** GRPO with *random* rewards raises Qwen2.5-Math-7B MATH-500 by 21.4 pp (ground truth: 29.1 pp), through a clipping bias that amplifies pretrained behaviours. Code-reasoning frequency goes from 65% to >90%. The same spurious rewards do not help Llama3 or OLMo2. — [arXiv 2506.10947](https://arxiv.org/abs/2506.10947)
  - Intuition for Medha: any self-reward evaluation of Medha must include a random-reward control and more than one base model family before claiming self-improvement.

**Entropy collapse in RL fine-tuning**
- **Cui et al., "The Entropy Mechanism of RL for Reasoning LMs", arXiv 2505.22617.** Without intervention, policy entropy collapses sharply early in training, coinciding with saturation. Empirically R = −a·exp(H) + b, so the ceiling at H = 0 is R = −a + b, which is "fully predictable". The entropy change is driven by the covariance between action log-probability and advantage, which stays mostly positive. Fixes are Clip-Cov and KL-Cov on high-covariance tokens. — [arXiv 2505.22617](https://arxiv.org/abs/2505.22617)
- **ProRL, Liu et al. (NVIDIA), arXiv 2505.24864.** KL control, *periodic reference-policy resets* and a diverse task suite let prolonged RL expand reasoning boundaries. Base models sometimes fail at all k where the RL model succeeds, and gains correlate with training duration. — [arXiv 2505.24864](https://arxiv.org/abs/2505.24864)
  - Intuition for Medha: a "reference reset" is a commit point. In CPS terms, freezing a committed slot group and continuing exploration from it is the structural analogue.

**Forgetting during self-training / continual self-updates**
- **Sparse Memory Finetuning, Lin et al. (Meta FAIR), arXiv 2510.15103.** Updates only memory-layer slots that are highly activated by the new knowledge relative to their pretraining usage. At equal new-knowledge acquisition, NaturalQuestions F1 drops 89% for full FT, 71% for LoRA, and only 11% for sparse memory FT. — [arXiv 2510.15103](https://arxiv.org/abs/2510.15103)
  - Intuition for Medha: this is CPS's direct predecessor. CPS replaces "mostly unused slots" (11% forgetting) with certified new slots (bit-identical on the bank).
- **RL's Razor, Shenfeld, Pari, Agrawal, arXiv 2509.04259.** At matched new-task performance, online RL forgets much less than SFT. Forgetting is predicted by the KL between the fine-tuned and base policies on the new task, and on-policy RL is biased toward KL-minimal solutions. Shown on LLMs and robotic foundation models. — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259)
- **SEAL (Q1).** Sequential self-edits gradually degrade earlier tasks. — [arXiv 2506.10943](https://arxiv.org/html/2506.10943v2)
- **Are Self-Evolving Agents Continual Learners?, Chen et al., arXiv 2610.25858 (NeurIPS 2026 listing).** "Higher plasticity consistently comes at the cost of stability." Global edits to a shared prompt or workspace overwrite earlier knowledge as the task stream shifts. Similarity-based memory retrieval localises better but suffers retrieval collisions when similar queries need conflicting workflows. — [arXiv 2610.25858](https://arxiv.org/abs/2610.25858)
  - Intuition for Medha: "retrieval collisions between similar queries with conflicting workflows" is the agent-level version of same-kind displacement. CPS's whitened address plus per-bank radius is a certified answer to it.
- **Routed Continual Learning, Philip et al., arXiv 2610.38796.** An LLM router assigns each trajectory to one experience cluster instead of one global history. Normalized reward rises by 15–30% of the attainable maximum over global ICL, at 65–72% lower API cost. — [arXiv 2610.38796](https://arxiv.org/abs/2610.38796)
- **PAPER2LLM++, Pu, Zhao, Yin, arXiv 2610.02793.** Converts research findings into candidate updates with a *try-evaluate-commit* rule: commit only if the targeted behaviour improves "without substantially forgetting prior improvements" or degrading general capability. No numbers in the abstract. — [arXiv 2610.02793](https://arxiv.org/abs/2610.02793)

### Inferences
- Decompose "self-training collapse" into four components: forgetting/drift of old behaviour (CPS-addressable); a shrinking training distribution, i.e. replace vs accumulate (CPS-addressable for old behaviour, because old behaviour lives in frozen weights); verifier saturation (not addressable by CPS); and entropy/diversity loss in the generator (not addressable by CPS unless sampling for new skills happens outside the slot pathway).
- Because CPS certifies only the bank, inputs that are *not* in the bank can still be affected by a gate opening (Medha reports 97% held-out old knowledge, not 100%). Self-generated curricula will produce many near-bank inputs, so the uncertified margin is where self-training damage would show up first.
- RL's Razor plus Sparse Memory FT plus CPS suggests a ranking of update channels by interference: certified slots < sparse slots < on-policy RL < LoRA < full SFT. Medha can route each self-update to the least-interfering channel that can express it.

### Gaps
- The Shumailov OPT-125m perplexity values in the 10%-preserved setting are only in a figure.
- I found no measurement of entropy collapse *inside* memory-layer or slot-based updates. Whether slot writes collapse the base policy's entropy on gated inputs is untested.
- "Strong model collapse" (Dohmatob et al., which I believe is arXiv 2410.04840) was not opened, so its claim that even a small synthetic fraction causes collapse in some regimes is unverified here.

---

## Q5. Which results show self-improvement that keeps going (no plateau) for many iterations, and why?

### Takeaway
Long, non-plateauing self-improvement has been verified in four settings. (a) Executable or formal evaluators with archive-based search (AlphaEvolve, DGM, HGM). (b) Easy-to-hard length generalisation with exact correctness filtering (Lee et al.: 10-digit to 100-digit addition "without apparent saturation"). (c) Prolonged RL with reference resets and task diversity (ProRL). (d) 2026 self-play with persistent novelty memory, validity checking and data gates (R-Quest: 10 rounds peaking at the last). The common factor is an external or near-perfect verifier plus a curriculum that keeps moving the frontier, and never self-assessment alone.

### Cited Findings
- **Self-Improving Transformers, Lee et al., arXiv 2502.01612.** A standard transformer iteratively generates solutions to slightly harder problems, filters for correct self-generated examples, and retrains. It generalises from 10-digit to 100-digit addition "without apparent saturation", with gains on string manipulation and mazes. Correctness filtering sometimes gives *exponential* OOD improvement across rounds, and pretrained initialisation speeds this up. — [arXiv 2502.01612](https://arxiv.org/abs/2502.01612)
  - Intuition for Medha: this is the cleanest "skills, not facts" testbed for slot-based self-training (Lead 3).
- **DGM**: continued archive growth over many iterations, with stepping-stone ancestors mattering. — [arXiv 2505.22954](https://arxiv.org/abs/2505.22954)
- **HGM**: metaproductivity-guided search reaches human-level SWE-bench Lite. — [arXiv 2510.21614](https://arxiv.org/abs/2510.21614)
- **AlphaEvolve**: improvements on ~20% of 50+ open math problems and production systems; evaluators are exact. — [arXiv 2506.13131](https://arxiv.org/html/2506.13131v1)
- **ProRL**: gains correlate with training duration, and RL reaches problems where the base model fails at all k. — [arXiv 2505.24864](https://arxiv.org/abs/2505.24864)
- **R-Quest**: 10 rounds of stable gains peaking in the final round, versus R-Zero's peak at 1–3 iterations. — [arXiv 2610.04299](https://arxiv.org/abs/2610.04299); [R-Zero HTML](https://arxiv.org/html/2508.05004v4)
- **CompassPlay (Lean4)**: coverage still rising at 150 iterations. — [arXiv 2609.32228](https://arxiv.org/abs/2609.32228)
- **SPICE**: the authors attribute sustained improvement to an inexhaustible external corpus. — [arXiv 2510.24684](https://arxiv.org/abs/2510.24684)
- **Recursive Self-Improvement survey, Chen, Wang, Qu, arXiv 2607.07663 (1,250 papers, 2024–2026).** Bounded self-refinement is convergent and established. Open-ended RSI is constrained by grounding, collapse dynamics and compute "on every measured axis". Demonstrated self-improvement strength follows a verification hierarchy from formal verifiers (strongest) to intrinsic self-assessment (weakest), and failure modes are attributed to violated verification assumptions. — [arXiv 2607.07663](https://arxiv.org/abs/2607.07663)
- **Self-evolving agents survey, Gao et al., arXiv 2507.21046 (v4 Jan 2026).** Organises the field by what to evolve (model, memory, tools, architecture), when (intra- vs inter-test-time) and how (scalar reward, textual feedback, single vs multi-agent). It lists safety, scalability and co-evolution dynamics as open challenges. — [arXiv 2507.21046](https://arxiv.org/abs/2507.21046)

### Inferences
- Sustained improvement correlates with verifier strength (exact > learned > self), novelty memory (persistent > batch-local), and selection by future potential (CMP, learning progress) rather than current score.
- For a weight-updating system like Medha, the closest demonstrated non-plateau regime is Lee et al.'s easy-to-hard self-training, with exact filters on algorithmic tasks.

### Gaps
- I found no verified natural-language, weight-updating self-play result beyond ~10 rounds without a plateau.
- The exact round counts in Lee et al. were not on the abstract page.

---

## Candidate leads

### Takeaway
CPS removes one specific component of self-training collapse: interference with, and drift of, preserved behaviour. It also makes each self-update an isolated, attributable, deletable unit. That second property is the more valuable one for self-evolution, because it lets DGM/HGM-style archive search and try-evaluate-commit run over *weights*. The literature is clear, however, that the dominant collapse modes (verifier saturation, label noise, curriculum and diversity collapse, entropy collapse) are not forgetting. CPS on its own should therefore not be expected to remove the plateau. Each lead below pairs CPS with the mechanism that the literature shows addresses the non-forgetting failure.

Honest caveat for all leads: CPS certifies only the bank (frozen read-queries of preserved sequences). Its slots are gated additive value vectors in one memory layer. Two consequences follow. (i) Inputs near but outside the bank are protected only empirically (97% held-out old knowledge). (ii) It is unproven that slot values can express *skills* (multi-step computation) rather than fact lookups. Lead 3 is designed to test (ii) directly.

### Lead 1: Certified transactional self-edits (SEAL × CPS × try-evaluate-commit)
- **Mechanism.** Medha writes its own training data for a target, as in SEAL self-edits. The update is applied *only* as a new CPS slot group with an id, a parent pointer and a certificate. It is committed only if (a) the bank certificate holds (bit-identical, as now), (b) an external verifier (executor, ground-truth environment, or corpus-grounded check) shows a gain on the target cluster, and (c) a held-out "near-bank" probe set shows no regression beyond a threshold. Otherwise the slots are deleted (an exact rollback). The RL outer loop, as in SEAL, rewards self-edits by verified post-commit gain. Facts are only ever written from grounded input. Self-generated content is restricted to verifiable domains, because Mind the Gap shows factual QA has a GV-Gap of about 0.
- **Why it should work.** SEAL's own weakness is gradual forgetting under sequential self-edits, which CPS removes on the bank. Try-evaluate-commit (PAPER2LLM++) and archive lineage (DGM) are the verification patterns that sustain code-level self-improvement. Exact rollback turns DGM's lineage-based detection of objective hacking into a cheap revert.
- **Closest prior art.** SEAL ([2506.10943](https://arxiv.org/abs/2506.10943)); PAPER2LLM++ try-evaluate-commit ([2610.02793](https://arxiv.org/abs/2610.02793)); Sparse Memory FT ([2510.15103](https://arxiv.org/abs/2510.15103)); DGM archive ([2505.22954](https://arxiv.org/abs/2505.22954)).
- **Falsifiable prediction.** On SEAL's knowledge-incorporation protocol run for 100 sequential self-edits:
  - CPS-committed self-edits keep bank logits bit-identical (max |Δlogit| = 0) and keep earlier-edit accuracy ≥95% of its at-write value.
  - SEAL with SFT/LoRA updates shows the monotone decline SEAL reports.
  - Per-edit gain is within ±2 pp of SEAL's at-write accuracy.
  - The prediction is refuted if CPS's per-edit at-write accuracy is more than 5 pp below SEAL's, which would mean slot capacity rather than forgetting is the bottleneck, or if near-bank held-out accuracy drops more than LoRA's.

### Lead 2: Address-space novelty as the curriculum signal, with a hard content gate (R-Zero/AZR proposer over CPS geometry)
- **Mechanism.** A proposer (Medha itself, sampled from the frozen trunk) generates tasks. Each task is scored by: (1) learnability at about 50% solve rate (AZR / R-Zero); (2) *novelty in the whitened address space*, i.e. its whitened address lies outside every existing slot's certified radius and is far from the bank. This yields a persistent, cross-iteration coverage map that comes free from CPS geometry and plays the role of R-Diverse's memory bank and Prism's semantic partition. (3) A strict data gate: the task must ship with an executable check or a self-written pass/fail test pair (Self-Challenging Code-as-Task), and the frozen trunk must judge it valid (R-Quest's frozen-base judge). Admitted, solved traces are written as new slot groups.
- **Why it should work.** Survive or Collapse shows that a strict data gate is sufficient for stability and that reward design is secondary. R-Diverse, Prism and R-Quest show that persistent (not batch-local) novelty sustains gains. In CPS the certified radii already define "what is known" geometrically, so "propose outside known radii" gives a principled novelty signal. Unlike BLEU clusters, it cannot be gamed by rewording, because the whitened address is designed to remove template and surface components.
- **Closest prior art.** R-Zero ([2508.05004](https://arxiv.org/abs/2508.05004)); R-Diverse ([2602.13103](https://arxiv.org/abs/2602.13103)); Prism ([2603.13309](https://arxiv.org/abs/2603.13309)); R-Quest ([2610.04299](https://arxiv.org/abs/2610.04299)); Survive or Collapse ([2605.22217](https://arxiv.org/abs/2605.22217)).
- **Falsifiable prediction.** In a Medha-sized verifiable domain (e.g. a FactWorld-style environment with executable queries, or arithmetic/DSL tasks), over 10 self-play rounds:
  - The address-novelty plus data-gate proposer keeps improving through round ≥8.
  - An uncertainty-only proposer (R-Zero reward) peaks by round ≤3.
  - Pseudo-label (or gate-pass) accuracy stays ≥75% for the gated variant, versus R-Zero's decay to 63%.
  - The prediction is refuted if whitened-address novelty does not correlate (Spearman ρ < 0.3) with skill-level novelty as measured by R-Diverse-style skill tags. That would mean the CPS address encodes surface form, not skill.

### Lead 3: Skill slots from verified easy-to-hard traces, with the base distribution provably untouched outside gates (STaR/ReST-EM × Lee et al. × CPS)
- **Mechanism.** Run ReST-EM / STaR-style self-training on an easy-to-hard ladder (Lee et al.: n-digit to (n+1)-digit addition, string manipulation, mazes), with exact correctness filtering. Write the filtered traces as CPS slot groups keyed on the problem-type address. Everything outside an open gate is bit-identical to the base, so the base model's large-k pass@k (its coverage, per Yue et al.) is preserved exactly on ungated inputs. Sharpening happens only inside gates. Because the trunk is frozen, exploration samples come from an un-collapsed policy, which partly sidesteps entropy collapse (Cui et al.), analogous to ProRL's reference resets.
- **Why it should work.** Lee et al. show that easy-to-hard self-training with exact filtering keeps going without saturation in algorithmic domains. The gold-verifier ablation in Mind the Gap shows diversity does not degrade with a perfect verifier. CPS adds isolation, so skills learned at level n cannot damage level n−k behaviour on the bank.
- **Closest prior art.** Self-Improving Transformers ([2502.01612](https://arxiv.org/abs/2502.01612)); ReST-EM ([2312.06585](https://arxiv.org/abs/2312.06585)); STaR ([2203.14465](https://arxiv.org/abs/2203.14465)); Voyager skill library ([2305.16291](https://arxiv.org/abs/2305.16291)); Sparse Memory FT ([2510.15103](https://arxiv.org/abs/2510.15103)).
- **Falsifiable prediction.**
  - (a) On ungated held-out inputs, pass@256 equals the base model's exactly (follows from the certificate where the bank covers them; empirical elsewhere).
  - (b) The decisive test: on the addition ladder, slot-written skills must improve accuracy on lengths *beyond* the longest length written (OOD +1 or +2 digits). If accuracy at unseen lengths stays at base level while written lengths reach ≥95%, slots are memorising instances, not learning skills. CPS would then need a computation-changing channel (e.g. gated LoRA within certified regions) for skills.
  - (c) Self-training through LoRA on the same ladder lowers large-k pass@k on held-out old tasks, while CPS does not.
