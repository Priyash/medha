# Annotated bibliography

One line per paper: what it means for Medha.

## Verified in the sweep (snippets or full text)

### RL, reach and collapse
- **Yue et al. 2025**, "Does RL really incentivize reasoning capacity…" (NeurIPS 2025, arXiv:2504.13837). The base model beats RLVR at large pass@k, and distillation expands reach. *Measure coverage at large k.*
- **Liu et al. 2025, ProRL** (arXiv:2505.24864). KL control, reference resets and diverse tasks; reach grows where the base is weak. *Gated resets; target weak domains.*
- **Cui et al. 2025**, the entropy mechanism of RL for reasoning LMs (arXiv:2505.22617). R = −a·e^H + b; Clip-Cov / KL-Cov. *Targeted KL.*
- **Pass@k training** (arXiv:2508.10751) and **pass@k policy optimisation** (NeurIPS 2025). Train for coverage directly. *A candidate C2 objective.*
- **Singh et al. 2023, ReST-EM** (arXiv:2312.06585). Restart from base, cap of 10 per problem, APPS saturates at iteration 1. *The problem pool bounds the horizon.*
- **Shumailov et al. 2024** (Nature 631). Recursive training loses the tails. *Never replace with self-data.*
- **Gerstgrasser et al. 2024** (arXiv:2404.01413). Accumulating data bounds test error. *Compile over the ledger.*
- **Borji 2024** (arXiv:2410.12954) and the π²/6 pathway paper (arXiv:2410.22812). Theory of collapse versus accumulation.

### Self-play and open-ended self-improvement
- **Huang et al. 2025, R-Zero** (arXiv:2508.05004). +6.5 on maths for Qwen3-4B in 3 iterations, then collapse; labels 79% → 63%. *The baseline horizon; C5 evidence.*
- **Zhao et al. 2025, Absolute Zero** (arXiv:2505.03335). Executor-validated self-play with a learnability reward. *WACS tier A.*
- **Zhang et al. 2025, Darwin Gödel Machine** (arXiv:2505.22954). 20% → 50% on SWE-bench; the archive is essential; about USD 22k per run. *Lead 5.*
- **Huxley-Gödel Machine** (arXiv:2510.21614). Cheaper self-improvement search [U for the comparison numbers].
- **MM-Zero** (arXiv:2603.09206) and **BenchEvolver** (arXiv:2606.01286). Role decomposition and frontier task synthesis.

### Library learning and abstraction
- **Ellis et al. 2021, DreamCoder** (PLDI). Wake-sleep library learning; both the library and the recognition model are needed. *CAC baseline.*
- **Bowers et al. 2023, Stitch** (POPL). Very fast top-down abstraction. *The engine for per-cycle mining.*
- **Cao et al. 2023, babble** (arXiv:2212.04596). E-graphs plus anti-unification.
- **Grand et al. 2023, LILO** (arXiv:2310.19791). LLM + Stitch + auto-documentation. *Naming matters for LLM use.*
- **Berlot-Attwell et al.** (arXiv:2410.20274, arXiv:2504.03048, EACL 2026) and the TroVE re-evaluation (arXiv:2507.22069). Gains vanish at matched compute. *The reuse audit and compute-matched arms.*
- **DreamProver** (arXiv:2604.26311). A wake-sleep lemma library. *Closest prior art to Lead 1.*
- **"Do neurons dream of primitive operators?"** (arXiv:2603.25975). MDL wake-sleep outside code.

### Growth and memory
- **Du et al. 2024, G_stack** (arXiv:2405.15319). Depth stacking of a trained seed gives a 54.6% speedup at 7B.
- **Lin et al. 2025, sparse memory finetuning** (arXiv:2510.15103). Forgetting of 11% vs 71% (LoRA) vs 89% (full). *Lead 4.*
- **Improving sparse memory finetuning** (arXiv:2604.05248). KL-based slot scoring.
- **Fang et al. 2025, AlphaEdit** (ICLR 2025, arXiv:2410.02355; read in full). Null-space editing over thousands of sequential edits. *A CPS baseline.*
- **Wang et al. 2024, WISE** (arXiv:2405.14768; read in full). At 1,000 edits: reliability 0.77, generalisation 0.72, locality 1.00. GRACE's generalisation is only 0.08. *CPS must report generalisation, not only locality.*
- **Verma et al. 2025, MILU** (NAACL 2025, arXiv:2411.02538 v3; read in full). About 79K questions, 11 languages, 41 subjects; models are weakest on culture-heavy subjects. *The Indic forgetting sentinel.*

### Neuroscience and cognition
- **Tse et al. 2007** (Science 316). Schemas allow one-trial consolidation within 48 h. *Lead 2.*
- **McClelland, McNaughton & Lampinen 2020** (Phil. Trans. R. Soc. B 375). Known dimensions are fast, new dimensions slow. *Leads 1–2.*
- **Squire 2007**, and later work on schema encoding in the anterior cingulate cortex (Learn. Mem. 19). Context.

### Cultural evolution and the economics of ideas
- **Derex et al. 2013** (Nature 503); **Derex & Boyd 2016** (PNAS); **Derex, Perreault & Boyd 2018** (Phil. Trans. B). Population size and partial connectivity drive cumulative culture. *Lead 5.*
- **Bloom, Jones, Van Reenen & Webb 2020** (AER). Research productivity is down about 41×. *Compounding needs growing input.*
- **Collective innovation in groups of LLMs** (arXiv:2407.05377).

## Background, not re-verified in this sweep

- **Self-improvement and RL:** STaR; RFT; DeepSeek-R1; DAPO (clip-higher); AlphaZero / MuZero; AlphaProof; AlphaEvolve; FunSearch; Stream of Search.
- **Open-endedness and curricula:** POET / Enhanced POET; OMNI / OMNI-EPIC; Voyager; MAGELLAN; PLR; ACCEL; Hughes et al. 2024 (open-endedness); novelty search; MAP-Elites.
- **Self-modification:** Promptbreeder; STOP; ADAS.
- **Oversight and verification:** weak-to-strong generalisation; debate; PRMs; Learn-then-Test and conformal risk control; emergent misalignment; CoT monitorability.
- **Model editing and memory:** ROME / MEMIT; GRACE; MELO; memory layers at scale; "LoRA learns less and forgets less".
- **Growth and representations:** LiGO; bert2BERT; progressive networks; task vectors; sparse autoencoders.
- **Scaling:** test-time compute scaling; data-constrained scaling.
- **Program learning and skills:** Bayesian Program Learning; SCAN; options and option-critic.
- **Evolution, culture and growth:** evolvability and modularity; the ratchet effect; Tasmanian loss; recombinant growth.
- **Information theory and memory:** MDL (Grünwald); language modelling is compression; sleep and memory consolidation; Arıkan guesswork (√q sampling).
- **Indic corpora:** IndicCorp v2 / Sangraha.
