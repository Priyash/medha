# ShinkaEvolve digest
File `/tmp/papers_txt/shinka_evolve_ml.txt` (Lange, Imajuku, Cetin, Sakana AI, arXiv:2509.19349v1, 2025-9-25) (L1-16). I read L1-791 and L1033-4109 in full and skipped only the reference list (L792-1032). L2146-4001 are C++ listings, read for substance only. Figure numbers come from pdftotext label positions, so the bar-to-label mapping is marked "(fig)" wherever it is uncertain.

## 1. The system
- **Loop.** (1) Sample a parent and inspirations from an island archive. (2) An LLM mutates the parent, with novelty rejection sampling on the proposal. (3) The program is executed, and its feedback updates both the bandit over LLMs and the meta-scratchpad (L122-128).
- **Archive and islands.**
  - Fixed-size archive of evaluated programs with fitness and metadata, plus an elite-size constraint (L131-133).
  - The islands are independent subpopulations, all seeded from the same initial program (L136-138).
  - Members occasionally migrate between islands, but the best program on each island never migrates (L138-141).
  - Sampling is hierarchical: first pick an island ID uniformly, then draw the parent and inspirations from that island (L141-143).
  - The context also gets random archive programs plus the top-K programs (L133-135, L142-143).
- **Parent selection.**
  - Power-law: rank by fitness, p_i = r_i^-α / Σ r_j^-α. α=0 is uniform and α→∞ is hill-climbing (L146-151).
  - Weighted (the default in every task): α0 = median fitness, s_i = σ(λ·(F_i−α0)), h_i = 1/(1+N_offspring_i), p_i ∝ s_i·h_i (L151-158).
  - λ=10 in every task (L1252, L1342, L1389, L1611). Figure 2 illustrates power-law with α=1.0 and weighted with λ=10 (L169).
- **Mutation types.**
  - (1) Diff edits as SEARCH/REPLACE blocks (L197-198).
  - (2) Full rewrites, with programmatic checks that the non-mutable blocks are unchanged (L199-200).
  - (3) Crossover: sample a second archive program and ask the LLM to combine the two (L201-202).
  - EVOLVE-BLOCK-START/END markers delimit the mutable code. An invalid patch is resampled, with the parse error fed back Reflexion-style (L203-206). Up to 3 resamples and 3 attempts, or 10 and 10 for MoE (L1256, L1615).
  - Patch-type probabilities [diff, full, cross]:
    - Circle packing: [0.45, 0.45, 0.1] (L1254).
    - AIME and ALE: [0.6, 0.3, 0.1] (L1344, L1391).
    - MoE: [diff, full] at [0.5, 0.5] (L1613).
- **Sampling diversity.** Each mutation samples both an LLM and sampling parameters (temperature, reasoning budget) from a pool (L161-163, L193). Temperatures are [0.0, 0.5, 1.0] in every task, with max tokens 16,384 (L1267, L1357, L1404, L1626).
- **Novelty rejection.**
  - Embed only the mutable code, then take the cosine similarity against the programs on the island (L208-211).
  - If the maximum similarity is above η=0.95, an LLM judge decides whether the proposal is "meaningfully different" (L211-212, L217-219).
  - Max novelty attempts is None for circle packing and 3 for AIME and MoE (L1258, L1348, L1617). ALE-Bench turns novelty off entirely: no embedding model and no threshold (L1395-1396).
- **Evaluation.**
  - Each run returns a scalar fitness, "public metrics" and text feedback. All of it is stored and shown in later prompts (L228-247).
  - The evaluator returns `combined_score`, `public` (visible to Shinka), `private` (hidden), `extra_data` (a pkl) and `text_feedback`. It supports `num_runs=3` aggregation and an optional `validate_fn` (L1093-1127).
- **Bandit LLM selection.**
  - Uses UCB1, with a visit count and a mean reward per LLM, updated at the end of each generation (L251-256).
  - Reward: r_u = exp(max(r_i − r_b, 0)) − 1, where r_b = max(fitness of parent, fitness of initial program). This rewards relative improvement and deliberately favors "bold, high-risk" mutations (L257-263).
  - Rewards are normalized by tracked statistics, so the bandit does not depend on the fitness scale (L263-264).
  - UCB exploration coefficient is 1.0. AIME switches the bandit off (dynamic selection null, coefficient 0.0) (L1260, L1350, L1397, L1619).
- **Meta-scratchpad.**
  - Every T generations, a meta-LLM summarizes recent evaluations into per-program summaries, global insights and recommendations, which are appended to the mutation prompt (L265-276).
  - T=10 (5 for ALE), with at most 5 recommendations (L1257, L1347, L1394, L1616).
- **Execution model.**
  - Proposals are generated sequentially into a job queue, and each proposal sees every job finished so far (L1057-1059).
  - A fully asynchronous version raises throughput but causes "off-archiveness", and it lets fast models' proposals run first. The trade-off is listed as an open question (L1060-1066).
  - Max parallel jobs is 5 for circle packing and 1 elsewhere (L1255, L1345, L1392, L1614).
  - The API mirrors OpenEvolve (L1067-1068). Apache-2.0 licensed (L88).

## 2. Numbers that matter
- **Mutation models.** All are closed API models. No open model was used in any experiment; DeepSeek is only listed as "supported" (L193-194).
  - Circle packing: claude-sonnet-4, o4-mini, gpt-4.1-nano, gpt-4.1, gpt-4.1-mini (L1262-1265).
  - AIME: gemini-2.5-pro, claude-sonnet-4, o4-mini (L1352-1355).
  - ALE: gemini-2.5-pro, gemini-2.5-flash, claude-sonnet-4, o4-mini, gpt-5, gpt-5-mini (L1399-1401).
  - MoE: gemini-2.5-pro, claude-sonnet-4, gpt-4.1 (L1533-1534, L1621-1624).
- **Meta and novelty models.**
  - gpt-5-nano at temperature 0 (circle packing) (L1268-1269).
  - gpt-4.1 (AIME and MoE) (L1358-1359, L1627-1628).
  - gpt-5-mini meta only (ALE) (L1405).
- **Embedding model.** OpenAI `text-embedding-3-small` at threshold 0.95 (L1258-1259, L1348-1349, L1617-1618).
- **Sample counts.**
  - Circle packing: 150 generations (L294, L1255). Beats AlphaEvolve in "less than 150 program evaluations" (L364-365).
  - Exact-constraint circle packing "requires more samples" (L1182-1183). The Fig 11 x-axis runs to about 500 proposals (L1226) (fig).
  - AIME: 75 generations (L388, L1345).
  - ALE: 50 generations per task × 10 tasks (L483, L1392).
  - MoE: 30 iterations in the text (L576, L1533), but Table 5 says Generations = 20 (L1614). The paper is inconsistent here.
- **Population settings.**
  - Archive size: 40, 40, 50, 20 (CP, AIME, ALE, MoE) (L1249, L1339, L1386, L1607).
  - Islands: 2, 4, 2, 2 (L1252, L1342, L1389, L1611).
  - Elite ratio 0.3. Archive inspirations 4, 4, 2, 4. Top-k inspirations 2 (L1249, L1339, L1386, L1608).
  - Migration interval 10. Migration rate is 0.0 for circle packing, so its islands never mix, and 0.1 elsewhere (L1250, L1340, L1387, L1609).
- **Dollar cost.** The text gives no dollar figures. The cumulative-API-cost axis ticks read about $0-12 for the 150-sample circle-packing run (L311-360), about $0-40 for the roughly 500-sample exact run (L1192-1226) and about $0-6 for AIME (L1288-1324) (fig). The paper concedes that API costs "could create economic barriers" (L757-759).
- **Evaluation-model costs (AIME).** gpt-4.1-nano as the agent, at most 10 calls per problem, 30 problems × 3 runs per candidate (L387-389). That is up to 900 calls per candidate.

## 3. Problems and results
| problem | scored | baseline / prev best | ShinkaEvolve | samples | scorer cost | 2xT4? |
|---|---|---|---|---|---|---|
| Circle packing n=26 (L286-292) | sum of radii, verified with 1e-6 slack using OpenEvolve's verifier (L1147-1157) | AlphaEvolve's value is cited from its paper but not restated as a number; OpenEvolve and LLM4AD/EoH are also baselines (L1231-1241) | 2.635983099 relaxed, 2.635982839 after shrinking each radius by 1e-8 (L1169-1180); 2.63597771 with AlphaEvolve's exact verifier (L1181-1182) | <150 (L364-365); exact run about 500 (fig, L1226) | CPU seconds (SLSQP+SA, fixed seed 7) (L1753-1760, L1921) | yes: the scorer is free on CPU, so only the open-model mutation quality is in question |
| AIME agent scaffold (L384-389) | accuracy on AIME 2024 (30 problems) × 3 runs, base model gpt-4.1-nano, ≤10 calls (L387-389) | single query, Majority@5 (L393-394); 2024 base 24.4, Maj@5 32.2 (fig, L406-449) | 34.4 on 2024; 23.0 on 2023 vs 18.4 base; 2025 about 25.6 vs 11.1 base (fig, L406-449); 7-call scaffold: 3 experts at temp 0.7, 3 reviewers at 0.1, 1 synthesizer at 0.0 (L456-468) | 75 (L388) | up to 900 LLM calls per candidate | maybe: the scorer runs on vLLM locally with Qwen3-4B as agent, but that is about 67k calls per run and must be noise-controlled |
| ALE-Bench LITE, 10 AtCoder heuristic tasks (L478-485) | public-test score as fitness, private-test score reported (L483-485) | ALE-Agent best solutions used as seeds; mean 1879.3 (fig, L512-519) | mean 1923.5 (top-1), about +2.3% (L488, L1379); ahc039 5th→2nd place, 2880→3140 perf (L530-531) | 50 per task (L483) | CPU (C++ compile plus tests) | maybe: CPU scorer, but needs the ALE-Agent seeds and a strong coder for small implementation gains |
| MoE load-balancing loss (L551-566) | −(final CE + L1 load imbalance) after pretraining a 556M (82M active) MoE on 2.1B tokens (L568-575, L1447-1451, L1531) | global-batch LBL (Qwen3) (L579-580, L1496-1498) | adds an entropy-scaled min-usage penalty (L640-671); "consistent edge", larger with λ, when transferred to a 2.7B MoE on about 29.4B tokens; no numbers in text (L583-585, L1585-1590) | 30 (or 20, see §2) | 2.1B-token pretraining per candidate | no: one candidate alone is far beyond 30 T4-h/week |

- The circle-packing winner is a golden-angle spiral initializer, then SLSQP, then simulated annealing (250 iterations, 70% local moves, 30% ring rotations, with reheating), then a final SLSQP polish (L367-376, L1708-1872).
- Scaffold transfer to other agent models, as (base, Maj@5, Shinka) (fig, L404-449):
  - gpt-4.1-mini: 44.4, 60.0, 65.6.
  - gpt-4.1: 46.7, 60.0, 65.6.
  - o4-mini: 80.0, 88.9, 94.4.
- Selecting the top-5 public solutions and taking the best private score moves ALE from 1923.5 to 1927.0, so there is no significant overfitting to the public tests (L1376-1380). Figure 7 labels the same bar 1927.9 (L501).
- ALE edits stayed "algorithmically close" to the seed, a sign of "overfitting to the initialization solution" (L491-492, L542-544).
- MoE discrepancy: the paper defines τ=0.064/N_E (L648, L1564), but the listed code uses `0.01*(64/N_E)`, which is 0.01 at N_E=64 rather than 0.001 (L4095).
- MoE caveat: the evolution and test architectures were "quite similar" and the budget was limited (L1589-1590).

## 4. Ablations and what failed
- **No ablation numbers in the text.** All ablations are a single figure on circle packing, x up to about 140 proposals and y from 2.0 to 2.7 (L674-697). No seeds, variance or repeat counts are reported anywhere.
- **Parent selection.** Best-of-N (always mutate the initial program) is worst, hill-climbing starts fast and then plateaus, and weighted keeps improving (L698-707). The text claims this holds "across all tasks" (L704), but only circle packing is shown (L694).
- **LLM ensemble.** Single gpt-5-nano < fixed uniform ensemble < bandit (L714-723). The caption says the bandit only "slightly improves" on the fixed ensemble (L695-696), while the text says it "significantly outperforms" (L720). The figure is the more conservative reading.
- **Novelty rejection.** Embedding rejection at 0.95 gives "substantial" gains over no rejection (L732-733). Adding the LLM judge is "marginal", and "embedding similarity is already an effective proxy" (L733-735).
- **Meta-scratchpad.** Not ablated.
- **Not ablated either.** Island count, mutation-type mix, the shape of the bandit reward and the async queue.
- **Failure modes the paper admits.**
  - Exploration settings are fixed per domain, with little automatic control (L744-745).
  - Tasks need manual objective and evaluator design and well-defined numeric objectives (L745-747).
  - The async version causes off-archive drift (L1060-1066).
  - ALE edits stay local to the seed (L542-544).
  - Exact verification needs more samples (L1182-1183).

## 5. What transfers to our setting, and what does not
- **Highest value, and free.** Weighted parent sampling, embedding novelty rejection and fitness feedback are pure bookkeeping, and the paper's own ablation ranks them as the big wins (L704-707, L732-735). Implement these first.
- **Replace locally.**
  - `text-embedding-3-small` is only used for cosine filtering over mutable code (L208-211). A small local code-embedding model (on CPU or sharing the T4), or even AST/token n-gram similarity, should do the same job. The threshold of 0.95 will need re-tuning for whichever embedder we use.
  - The LLM novelty judge adds only a marginal gain (L733-735). Drop it, or use Qwen3-4B.
- **Bandit over LLMs.** The bandit is only marginally better than a uniform ensemble (L695-696), and every pool was 3-6 frontier models (§2). Locally, the "arms" can be (model × temperature × patch type): Qwen3-8B, Qwen3-14B, Qwen2.5-Coder-14B, Qwen3-32B, at temperatures [0, 0.5, 1.0] (L1267). Keep the reward form exp(max(Δ,0))−1 relative to max(parent, initial) (L258-261).
  - The bandit could also pick between a cheap 4B and an expensive 32B arm. The paper never weighs cost per call.
- **Meta-scratchpad.** Cheap: one summarization every 10 generations (L1257), and Qwen3-14B can run it. Unproven, since it was never ablated.
- **Needs frontier models, or is unverified with open ones.** The headline mutation quality (claude-sonnet-4, gemini-2.5-pro, gpt-5, o4-mini) and 16k-token full rewrites (L1267). Whether 4-bit 14B-32B Qwen models clear the "better than parent" bar often enough within 150 samples is untested and is our main risk.
- **Patch handling.** EVOLVE-BLOCK markers with resample-on-invalid and parse feedback (L203-206) transfer directly to our sandbox. Expect a higher invalid-diff rate from small models: budget more resamples (MoE used 10 (L1615)) and lean toward full rewrites.
- **Evaluator contract.** Copy the combined_score, public, private and text_feedback dict, with num_runs aggregation (L1093-1127). This matches our sandbox scorer.
- **Throughput.** Five parallel evaluations with sequential proposal generation (L1057-1059, L1255) suits one vLLM server well. Async adds off-archiveness (L1060-1066). On T4s, generation will be the bottleneck, so batch the k proposals per generation from the same archive snapshot.
- **Tasks we can afford.** Circle packing (CPU scorer) and ALE-style C++ heuristics (CPU scorer). AIME scaffolds only with a small local agent model and a strict call budget. MoE LBL is impossible.

## 6. Gaps the paper leaves open (candidate contributions for a small team)
- **Open models.** Run ShinkaEvolve with open models only. No open model appears in any experiment (§2). Measure samples-to-2.635 on circle packing with Qwen3 14B/32B in 4-bit.
- **Statistics.** Ablations with seeds and variance. Every ablation is a single curve on one task (L674-697), with no repeats reported. A multi-seed, multi-task ablation is a cheap and credible contribution on circle packing.
- **Meta-scratchpad.** Ablate it, since that was never done (§4).
- **Cost-aware bandit.** The reward ignores the cost of each call and of each evaluation (L257-264). Add $/token or GPU-seconds per arm.
- **Adaptive exploration.** The paper flags the lack of adaptive control as a limitation (L744-745). Options: adaptive λ or island count, or a schedule from hill-climbing to weighted, given that hill-climbing starts fast and then plateaus (L705-706).
- **Seed lock-in.** Find out why ALE edits stay near the seed (L542-544). Test whether crossover, a higher full-rewrite rate or stronger novelty rejection escapes it.
- **Async trade-off.** Quantify throughput against off-archiveness, which the paper lists as open (L1064-1066).
- **Relaxed-to-exact evaluation.** Formalize the surrogate-then-polish idea (L1183-1185), for example 1e-6 slack during search and an exact check at the end.
- **Embedders.** Compare novelty filters: tiny local embedders, AST-diff and behavioral (output) similarity against the OpenAI embeddings.

## 7. Exact quotes worth citing
1. "ShinkaEvolve discovers a new state-of-the-art circle packing solution using only 150 samples" (L27-28)
2. "embedding similarity is already an effective proxy for novelty assessment without requiring additional computational overhead" (L734-735)
3. "Bandit-based LLM ensembling slightly improves the performance over a fixed uniform ensemble distribution." (L695-696)
4. "help precisely promote LLMs able to come up with bold, high-risk, high-reward mutations, over 'safer' minor improvements" (L262-263)
5. "surrogate relaxed tasks can be effectively used during evolution and subsequently post-processed to discover exact state-of-the-art solutions" (L1184-1185)
