# FunSearch digest
File `/tmp/papers_txt/funsearch_ml.txt` (1227 lines); read L1-1160, skipped the reference list L1161-1227. **Wrong paper:** this file is NOT Romera-Paredes et al., Nature 2023. It is Ellenberg, Fraser-Taliente, Harvey, Srivastava, Sutherland, "Generative Modeling for Mathematical Discovery", Adv. Theor. Math. Phys. 2025, arXiv:2503.11061v2 (L9-20). It reimplements FunSearch (github.com/kitft/funsearch, L216-217) and benchmarks it. It cites the Nature paper as [1] and points to its appendices for exact specs (L81-82). Every number below is from this reimplementation. None of the Nature paper's own numbers (sampler model, sample counts, island count, temperatures) are in this file. Get the actual Nature PDF for those.

## 1. The system
- Genetic algorithm over a population of Python programs. An external evaluator scores them, and new programs come from putting earlier programs into an LLM prompt. Selection is score-based, with diversity kept up to avoid local minima (L54-60). Loop: Prompt -> LLM -> Scripts -> Evaluator (L87-92).
- Best for "inverse problems": scoring a solution is cheap (often polynomial time), finding one is hard (L95-99). The authors' view is that the best formulation is a **priority function** used by a fixed, deterministic builder that can never produce an invalid object. This is the "hard-soft" setting: the LLM's code can be imprecise because a rigorous evaluator checks it (L101-110).
- Specification = three functions (L138-142):
  - `evaluate` scores a solution;
  - `solve` is fixed and written by a human (for example, a greedy builder that adds elements in priority order and skips any that break the constraint, L148-157);
  - `priority` is the only function that evolves.
  A priority function is only good or bad relative to a given `solve` (L167-169). Human constraints such as symmetry go into `solve` (L170-173). The LLM is steered only by comments and the docstring (L195-197).
- **Islands:** the population is split into sub-populations that evolve independently. To select, pick an island, then pick a program in that island at random, weighted by score (L198-202).
- **Resets:** periodically, the half of the islands with the lowest best score is discarded and re-seeded with scripts from the surviving islands (L202-204). In this implementation the reset is time-based: every 15 min, or every 1 h in the long-reset variant (L491, L551-552).
- **Prompt construction:** take n programs from one island, sort them by score, and rename the k-th to `priority_v<k-1>`. The prompt is the spec file with these functions listed, followed by an empty header for the next version `priority_vN` (L205-209). n = 2, "We, and the authors of [1], set n = 2" (L232). The text mixes N and n (L205-209).
- The empty header carries the docstring "Improved version of `priority_v0`" (L1155-1157). The default spec docstring says: "improve the priority_v# function over the priority_v# methods from previous iterations. Make only small changes. Try to make the code short." (L1065-1069). The system prompt is optional, with a default in config.py (L1106-1108). The full rendered prompt is at L1129-1158.
- **Sampler:** a pre-trained LLM, with no fine-tuning, writes one new function per call. This plays the role of breeding plus mutation (L205-212).
- **Additions over the original implementation:**
  - search over functions with any type signature, not just priority functions (L224-225);
  - Weights & Biases logging (L226-227);
  - multiple LLM providers through OpenRouter, including mixing models within one run (L228-229);
  - parallel evaluation across CPU cores with asynchronous API calls (L251-252);
  - a static check of generated code for dangerous operations such as shell calls, plus process- and container-level sandboxing (L253-255).

## 2. Numbers that matter
- **Budget unit, "relative tokens":** nR = (pO/pI)·nI + nO, where n is the token count and p the price per token, for input (I) and output (O) (L445-451). That is the ratio as extracted; pI/pO would seem more natural, so check the PDF.
- Every benchmark holds relative tokens fixed, whatever the model's cost or speed (L452-455). A standard run = **2x10^6 relative tokens** (L490). A long run = 10^8 (L550-551).
- Samples per run, samples to the result, per-sample validity rate, and throughput: **not stated anywhere**.
- Validity: all models sometimes return output that is not valid Python (L488-489).
- Benchmark config (L490-491):
  - 16 samplers, 16 evaluators, islands reset every 15 min;
  - 8 independent runs per model per problem (Table captions, L495, L508, L537).
  - Island count is not stated for these.
- No-isosceles variant experiments (L613-615):
  - mistral-tiny, 10 islands, 10 samplers, 8 evaluators;
  - 30 min wall-clock per run;
  - the top priority functions are sampled at the end.
- Models (all through API/OpenRouter):
  - mistral-tiny, deepseek-chat, gpt4o, llama-3.3-70b-instruct, codestral-mamba, claude-3.5-haiku, gemini-2.0-flash (L498-505);
  - the open models' cost depends on the OpenRouter provider; cost shown is the February 2025 average (L492-494).
  - Why these models: not argued. Mistral donated credits (L1027-1028).
- Cost per run at 2x10^6 relative tokens: $0.5 (codestral-mamba, gemini-2.0-flash), $0.8 (mistral-tiny), $0.88 (llama-70b), $3 (deepseek), $8 (claude-haiku), $20 (gpt4o) (L498-505). A gemini 10^8 run cost $25 (L482-484, L551).
- Evaluator time limits: not stated.
- Temperature: not stated. It comes up only as an untested remedy (L486-489).
- Hardware: CPU cores for evaluation (L251). "Some of the computations" ran on Harvard's FASRC Cannon cluster (L1038-1040). No GPU was needed, since the LLMs are remote APIs (L36-40).

## 3. Problems and results
The scorer-cost column is my estimate; the paper gives no timings. For 2x T4, my rough guess (not from the paper) is that 2x10^6 tokens with an 8B model under vLLM is about 1-3 GPU-hours.

| problem | what is scored | previous best | FunSearch result here | scorer cost | 2x T4 reproduce? |
|---|---|---|---|---|---|
| cap-set, n=8 (L278-285, L495-505) | size of the cap set built greedily in priority order over (Z/3)^8 | 512 (Nature FunSearch, L271-272) | best of runs 448 (mistral-tiny, codestral-mamba); per-model averages 348-390 | cheap: 6561 points, one greedy pass | yes for ~390-448; 512 maybe. Training-data contamination risk (L273-277) |
| narrow admissible tuple, diameter bound n=5000 (L365-371, L508-518) | k = integers left after sieving one residue class per prime p<=n; priority(p,n) picks the class | 672 (L509); database from Polymath8 (L340-342) | best of runs 582 (gemini-2.0-flash); averages 503-561 | cheap: sieve over primes <=5000 | yes. Small prompts, cheap scorer; constant priority yields only a 2-tuple, a strong learning signal (L372-376) |
| no-isosceles, 64x64 grid (L387-401, L537-547) | size of the greedy isosceles-free subset | 110 (PatternBoost, which started from sets of size 108, L398-401) | 96 (gpt4o, L544); symmetric `solve` also gives 96 (L870) | moderate: 4096 points, each added point checked against pairs | yes for ~90-96; 110 no. PatternBoost used much more compute (L688-690) |
| no-isosceles, n<=32 (Table 5, L863-870) | same | exact optimum via SAT up to about n=32 (L664-666) | symmetric models reach the optimum at n=12,13,16,21,23; basic models fall short from n=13 on | cheap | yes |
| small *maximal* no-isosceles sets (L876-918) | minus the size of the greedy maximal set | new problem, no prior bound (L913-915) | Fig. 11-12 (for example, 28 on a 41x41 grid) | cheap | yes |
| primality toy (Appendix A) | count of agreements with is_prime | n/a | solved in the first generation, too easy. "Five less than a prime" is much harder (L115-119) | trivial | yes |

No new records are claimed for any problem.

## 4. Ablations and what failed
- **Model cost vs. quality:** "little correlation" (L456-457). gpt4o is best on no-isosceles, middling on cap-set, and among the worst on admissible tuples (L457-460).
- **Long runs fail:** 8 independent runs at 2x10^6 tokens (total $4) beat one 10^8-token run ($25) on the best score, for all three problems (L461-484; Table 4 L556-559 vs Tables 1-3).
  - Example, cap-set: 370/349 for the long run vs a best of 379 over 8 short runs (L505, L557).
  - The authors' explanation is path-dependence: the LLM is overly swayed by its earlier outputs in the prompt (L484-486).
  - Caveat: best-of-8 vs a single run, and the long run has n=1.
- **Reset time 15 min vs 1 h:** mixed results.
  - cap-set 370 vs 349, tuple 498 vs 561, no-isosceles 90 vs 86 (L556-559).
- **Formulation matters a lot, even when two setups are equivalent (L971-972):**
  - Remove points from a full grid instead of adding to an empty one: learned priorities do *worse than random* removal, and the resulting sets are not maximal (L769-777, L800-803, L810-811).
  - State-dependent "predict the next point" priority (takes the current set, returns a point) also does worse than the basic static priority (L919-967).
    - A suggestion budget of O(n^2) beats 3n (L930-964).
  - A symmetry-constrained `solve` ((Z/2)^2, Z/2 on x=y, flips over x=±y) improves generalization and in-distribution scores (L812-829, Table 5 L863-870).
    - It is also cheaper: 96 at n=64 with less compute than the basic 86->96 (L873-875).
- **Generalization across n:**
  - Priorities trained at one n beat random priority at much larger n (L654-656).
  - Training on several n did *not* improve generalization on the grid (L657-661), but *did* on the torus variant (L762-764).
  - Grid: a learned "stay near the boundary" tactic is the main thing that transfers. The authors had not noticed it until they inspected the outputs (L693-709).
  - The n=9 priority slightly beats a hand-written L2-distance priority (L709-713).
  - Torus (no boundary): the gain over random shrinks but is still there (L757-760).
  - Parity: the n=16 model is better on even n, so test points should not all lie in one arithmetic progression (L882-913).
- **Inconsistency in the text:** the random-n training range is given as [8,50] at L609 and as [0,50] at L762.

## 5. What transfers to our setting, and what does not
- **Weak, cheap models are fine.** mistral-tiny and codestral-mamba, the cheapest models, matched or beat gpt4o and claude-haiku at equal token budgets (Tables 1-3, L498-547). This is the paper's strongest support for Qwen3 4B/8B and Qwen2.5-Coder 14B as samplers. Model choice depends on the problem, so try several models or mix them (L982-984, L228-229).
- **Spend the budget on many short independent runs, not one long run** (L985-986). For us that means runs of ~2x10^6 tokens, each fitting a Kaggle session, with best-of-K across runs. Island resets inside a run did not stop the plateau (L461-484).
- **Count in tokens/samples, not wall-clock.** Their reset is time-based (L491). With local vLLM our throughput differs, so resets should be triggered by sample count to stay comparable.
- **The `solve`/`evaluate` design is the main lever, not the LLM.**
  - Use a fixed greedy builder that cannot produce invalid output (L101-106).
  - Put symmetry into `solve` (L870-875).
  - Prefer formulations where the constant baseline is weak, so selection pressure is strong (L372-376).
  - Expect equivalent formulations to differ a lot (L971-972).
- **Prompt:** 2 prior programs sorted by score, plus a "make only small changes, keep it short" docstring (L232, L1066-1068). Short prompts suit 4B-14B models and a T4's context and KV memory.
- **Invalid code is normal** (L488-489). Our sandbox already handles this. Add their pre-execution static check for dangerous operations (L253-255).
- **Does not transfer as-is:**
  - API-only parallelism with 16 async samplers (L251-252, L490); we batch in vLLM instead.
  - Dollar budgeting (L445-455); our currency is GPU-hours.
  - Cap-set as a benchmark, which risks contamination (L273-277).
- **Model size/quality vs. samples:** there is no study of scaling in parameters or samples beyond the 2x10^6 vs 10^8 comparison and the cost-quality point above. This paper cannot settle "bigger model vs more samples."

## 6. Gaps the paper leaves open (candidate contributions for a small team)
- **No per-sample accounting:** sample counts, valid-program rate, and duplicate rate are never reported. A samples-to-score curve with these rates would be new.
- **No compute-matched restart study.** 8x2x10^6 (1.6x10^7) vs 1x10^8 is neither compute-matched nor replicated (L481-484). A proper K-runs-x-length grid with confidence intervals is cheap on our setup.
- **Untested fixes for path-dependence:**
  - temperature (L486-489);
  - prompt size n (fixed at 2, L232);
  - island count;
  - reset schedule, including sample-based resets.
- **No local or open-weight study:** no self-hosted models, no model-size sweep within one family (for example Qwen3 4B -> 32B at a fixed GPU-hour budget), and no fine-tuning or RL of the sampler on its own archive.
- **Formulation search is manual.** Ablations like add/remove, symmetry, and state-dependent priority could be automated by letting the LLM or the outer loop evolve `solve` variants too (L765-768).
- **No records broken.** Admissible tuples for k up to 5000 (database, L340-345) and small maximal no-isosceles sets (L913-915) are open targets with cheap scorers.
- **Generalization is measured only on no-isosceles.** No method is given to make the multi-n objective help reliably (L657-661 vs L762-764).

## 7. Exact quotes worth citing
- "there is little correlation between the model's cost and its effectiveness for funsearch" (L456-457)
- "It appears far more beneficial to run a large number of shorter searches." (L985-986)
- "a path-dependence caused by LLMs being more influenced by their previous choices (which are included in the prompt) than is ideal" (L484-486)
- "distinctions which do not seem important to us can have rather large effects on an algorithm's performance" (L432-433)
- "We, and the authors of [1], set n = 2." (L232)
