# AlphaEvolve digest
File: /tmp/papers_txt/alphaevolve_ml.txt (arXiv:2506.13131v1, 2775 lines). Read L1-1628 and the appendices L2175-2775. Skipped: references L1629-2170. Skimmed: the garbled Figure 4 diff, L576-1010, which is a duplicate of Figures 9a-c, L2233-2459.

## 1. The system
- Loop (Fig. 2, L192-198): `parent, inspirations = database.sample(); prompt = prompt_sampler.build(parent, inspirations); diff = llm.generate(prompt); child = apply_diff(parent, diff); results = evaluator.execute(child); database.add(child, results)`.
- User inputs: an initial program with evolve-able blocks marked, evaluation code, and optional configs such as the prompt template and the choice of LLMs (L177-182, L204-206). The initial program must be complete but can be rudimentary, e.g. single-line functions that return constants (L239-241).
- Task API: `evaluate` is a Python function with a fixed signature that returns a dict of scalars, all maximized (L162-165, L214-215). Math evaluators are "typically very simple", e.g. build a graph, check the property, return its size (L217-220). Complex evaluators may run an evolved search, or train a model (L220-222).
- EVOLVE-BLOCK markers: `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` comments. Multiple blocks per file are allowed. The code outside the blocks is a fixed skeleton that calls the evolved pieces from `evaluate` (L225-239, Fig. 3a L290-313).
- Abstraction choice (L244-255): evolve one of four things.
  - the raw solution string
  - a constructor function, as in FunSearch
  - a bespoke search algorithm with a fixed compute budget
  - intermediate solutions co-evolved with their search algorithms

  They hypothesize that constructors suit symmetric solutions and search algorithms suit non-symmetric ones (L252-255).
- Prompt sampler (L258-274). The core prompt holds several previous solutions sampled from the database, plus system instructions on how to propose changes (L260-262). Optional additions:
  - explicit context: human-written instructions, equations, code snippets, literature (PDFs) (L265-266)
  - stochastic formatting: template placeholders with human-provided alternatives, sampled from distributions set in a config (L267-269)
  - rendered evaluation results: a program, its execution output and its scores (L270-271)
  - meta-prompt evolution: the LLM itself suggests instructions and context, which are co-evolved in a separate database (L272-274)
- Example prompt (Fig. 3b, L290-348), in this order:
  1. "Act as an expert software developer…"
  2. "Prior programs", each with its scores (e.g. `top_1_acc: 0.796; neg_eval_log_loss: 0.230; average_score: 0.513`)
  3. "Current program" with its scores
  4. the SEARCH/REPLACE rules and an example
  5. the task: "Suggest a new idea to improve the code…"

  In the example output (Fig. 3c, L319-347) the model writes a natural-language rationale first, then several SEARCH/REPLACE blocks.
- Output format. By default, a sequence of diff blocks (L371-384):
  ```
  <<<<<<< SEARCH
  (exact segment of the current program)
  =======
  (replacement)
  >>>>>>> REPLACE
  ```
  The SEARCH text must exactly match a segment of the current program. For very short code, or when a rewrite fits better, the LLM can be configured to output the entire block instead (L385-387).
- LLM ensemble (L390-398): Gemini 2.0 Flash plus Gemini 2.0 Pro.
  - Flash has lower latency, so it produces more candidates and explores more ideas per unit time (L392-394).
  - Pro gives "occasional, higher-quality suggestions" that can lead to breakthroughs (L394-396).
  - The mix ratio is not given.
  - The ablation section reframes the ensemble as a "mixture of small and large language models in order to obtain highly diverse samples" (L1392-1393).
- Evaluators (L401-432):
  - Cascade: test sets of increasing difficulty. A solution moves to the next stage only if it was promising on all earlier stages. New solutions are first run at small scale to filter out faulty programs (L408-413).
  - LLM-generated feedback: separate LLM calls grade hard-to-specify properties such as simplicity. The grades are added to the score dict or used to discard solutions (L414-424).
  - Parallel evaluation: they can afford "on the order of 100 compute-hours" per solution, but only when it is parallelized. Otherwise few consecutive mutations happen. Evaluation calls to an evaluation cluster are asynchronous (L425-432).
  - Multiple scores: optimizing several metrics "often improves results for the single target metric". Their explanation is that diverse high performers in the prompt produce more varied candidates (L435-446).
- Program database (L449-457): stores solutions with their scores and program outputs, with the aim of resurfacing past ideas. It balances exploration and exploitation. The algorithm is "inspired by a combination of the MAP elites algorithm [74] and island-based population models". No detail is given on:
  - the feature dimensions, island count or migration
  - how parents or inspirations are chosen
  - how many programs go in one prompt
- Distributed controller (L460-467): an asyncio pipeline made of a controller, LLM samplers and evaluation nodes. It is optimized for throughput, not latency, to maximize ideas proposed and evaluated per budget.
- Iterative-refinement mode, used for most math problems (L1067-1080):
  - Each generation evolves a search heuristic that gets a fixed time budget (e.g. 1000 s) and starts from the best construction found by the previous best heuristic.
  - This selects for heuristics that improve already good solutions.
  - Final constructions often come from a sequence of different heuristics: early ones make large gains from random starts, later ones fine-tune.

## 2. Numbers that matter
- Models: Gemini 2.0 Flash and Gemini 2.0 Pro (L391). The "Small base LLM only" ablation model is not named (L1394-1395).
- Sample counts versus FunSearch (Table 1, L85-93):
  - FunSearch used "millions of LLM samples" with small LLMs that gained nothing from larger ones. AlphaEvolve needs "thousands of LLM samples" and benefits from SOTA LLMs (L90-91).
  - FunSearch evolved 10-20 lines and needed evaluation of ≤ 20 min on 1 CPU. AlphaEvolve evolves hundreds of lines, in any language, with evaluations of hours on accelerators (L86-89).
- No per-problem sample counts, wall-clock times, token counts or dollar costs are reported anywhere.
  - The only mutation count given: the rank-48 4×4 program needed "15 mutations during the evolutionary process" (L1020).
  - The ablation x-axis is "Fraction of compute budget" with no absolute value (L1372-1373).
- Evaluation budgets:
  - up to ~100 compute-hours per candidate (L425-426)
  - math heuristics: a fixed budget such as 1000 s (L1072)
  - matrix multiplication: runs over many random seeds. On single-GPU evaluators, sizes beyond ⟨5,5,5⟩ with 1000 seeds "often run out of memory" (L2184-2186).
- Engineering effort: kernel tiling went "from several months of dedicated engineering effort to just days of automated experimentation" (L1260-1261). The self-improvement feedback loops are "on the order of months" (L1536-1537).
- Ablations ran 3 seeds per setting (L1379).

## 3. Problems and results
| Problem | Scored | Prev. best | AlphaEvolve | Scorer cost | 2x T4? |
|---|---|---|---|---|---|
| Matmul tensor rank, 54 sizes ⟨m,n,p⟩ (L2177-2181) | best rank per target + fraction of seeds reaching it; entries rounded to integers/half-integers for exactness (L528-535) | Table 3 | 38 matched, 14 improved, 2 worse: ⟨4,4,9⟩ 108 vs 104, ⟨6,6,6⟩ 156 vs 153 (L2203, L2207, L2211-2214) | GPU gradient optimization × many seeds, cascaded (L528-530, L2184) | maybe: small sizes are cheap on GPU; beating SOTA needs ⟨≥3,4,6⟩-scale search |
| ⟨4,4,4⟩ complex | rank | 49 (Strassen, 56 yrs) (L538-542) | 48 (L486, L543) | same; 15 mutations (L1020) | no: frontier result |
| Autocorrelation C1 (upper) | bound from step function | 1.5098 (L2483) | 1.5053, 600 steps (L2485-2486) | ms, CPU | yes: cheap, continuous |
| Autocorrelation C2 (lower) | bound | 0.88922 (L2492) | 0.8962, 50 steps (L2494-2495) | ms, CPU | yes |
| Autocorrelation C3 (upper) | bound | 1.45810 (L2504) | 1.4557, 400 steps (L2505-2506) | ms, CPU | yes |
| Uncertainty C4 (upper) | A(f)A(f̂) via Hermite coefficients | 0.3523 (L2527-2530) | 0.3521; 0.3216 after adding Cohn's approach (prior 0.3284) (L2530, L2562-2565) | root-finding, CPU | yes: 3 coefficients (L2555-2556) |
| Erdős min overlap (upper) | step function h | 0.380927 (L2602) | 0.380924 (L2614) | CPU | yes |
| Sums/differences C6 (lower) | formula on set U (L2643-2647) | 1.14465 (L2626) | 1.1479 (|U|=2003); 1.1584 (|U|=54265) (L2648-2649) | set ops, CPU | maybe: needs large sets |
| Hexagon packing n=11/12 (min outer side) | outer side length | 3.943 / 4.0 (L2655-2656) | 3.931 / 3.942 (L2657) | geometry check, CPU | yes |
| Max/min distance ratio² | ratio | 2D n=16: 12.890; 3D n=14: 4.168 (L2666-2686) | 12.889266112; 4.165849767 | CPU | yes |
| Heilbronn triangle n=11 | min triangle area | 0.036 (L2691) | >0.0365 (L2692) | CPU | yes |
| Heilbronn convex n=13/14 | min area | 0.0306 / 0.0277 (L2700-2702) | 0.0309 / 0.0278 | CPU | yes |
| Kissing number d=11 | count of integral points with max norm < min distance (Lemma 1, L2722-2730) | 592 (L2708) | 593 | O(n²) check, cheap | maybe: cheap to verify, very hard to find |
| Circle packing in unit square, sum of radii, n=26/32 | sum of radii | 2.634 / 2.936 (L2757-2758) | 2.635 / 2.937 | CPU | yes: popular open benchmark |
| Circles in rectangle of perimeter 4, n=21 | sum of radii | 2.364 (L2765) | 2.3658 (L2765) | CPU | yes |
| Borg data-centre scheduling | priority function for 2-D vector bin packing, run in a simulator on historical snapshots, unseen test set (L1167-1182) | production heuristic | recovers 0.7% of fleet-wide compute; 7-line formula (Fig. 6, L1148-1154, L1185-1186) | fleet simulator | no as stated (proprietary); yes on open bin-packing analogues |
| Gemini Pallas matmul tiling | real TPU runtime over shapes, 50/50 train/eval split (L1240-1256) | expert heuristic | 23% average kernel speedup; 1% less Gemini training time (L1257-1259) | real-HW timing | no on TPU; maybe a Triton tile heuristic on T4 |
| TPU arithmetic circuit (Verilog) | area/power + formal verification (L1277-1281) | highly optimized RTL | removed unnecessary bits; downstream synthesis also caught it (L1282-1285) | synthesis + verification | no |
| FlashAttention XLA IR (GPU inference) | runtime; numerical check vs reference on random inputs (L1311-1318) | compiler output | kernel +32%, pre/post-processing +15% (L1322-1324) | GPU timing | no: needs XLA IR access; humans verified the result (L1319-1320) |

- Aggregate math claim: over 50 problems, matched SOTA on ~75% and improved it on ~20% (L120-123, L562-567). All runs started from a simple or random construction (L567-568).
- Aggregate matmul claim: SOTA improved on 14 targets (L115, L536-537). Some targets were helped by seeding the initial program with human ideas, e.g. stochastic evaluation or evolutionary approaches (L546-550).
- Most math problems came from Tao and Gómez-Serrano, who also advised on how to formulate them (L1113-1116).

## 4. Ablations and what failed
- Tasks (L1332-1334): tensor decomposition and kissing numbers.
- Variants (L1336-1395):
  - "No evolution": the same initial program is fed to the model repeatedly.
  - "No context in the prompt".
  - "No meta prompt evolution": tensor task only.
  - "No full-file evolution": only the loss function is evolved, tensor task only.
  - "Small base LLM only": tensor task only.
- The kissing-number panel tests only full method, no context and no evolution (L1369-1371).
- Result as stated: "each of the components is responsible for a significant improvement" (L1397-1399). No numbers are given in the text, and the plot values do not survive pdftotext (L1352-1373).
  - The y-axis is an aggregated target metric versus fraction of compute, averaged over targets, with intra-target std over 3 seeds (L1374-1380).
  - The legend order is Full, No meta prompt, Small LLM, No context, No full-file, No evolution (L1366-1371). Whether that order ranks the variants cannot be verified from the text.
- Failures and limits:
  - 2 of 54 matmul sizes fell below SOTA (L2213-2214).
  - Memory blow-up above ⟨5,5,5⟩ (L2184-2186).
  - The TPU circuit gain was also found by standard synthesis tools (L1283-1284).
  - Out of scope: anything that needs manual experiments (L99-101, L1541-1545). LLM-provided evaluation is "not a setting we have optimized for" (L1544-1545).
  - Untested at AlphaEvolve's scale: RL fine-tuning of the LLM during evolution, and NL concept summaries (L1443-1447).

## 5. What transfers to our setting, and what does not
Our judgments, grounded in the cited lines.
- Highest leverage for a weak model:
  - Evolve a time-budgeted search heuristic that starts from the current best construction (L1067-1080). This shifts the work from LLM intelligence to sandbox CPU time, which we have.
  - The cheap CPU math scorers (Section 3 rows) fit our sandbox directly.
- Rendered evaluation results and scores in the prompt (L270-271, Fig. 3b) plus several scored prior programs are cheap to add. The "No context" and "No evolution" ablations are the two shown on both tasks (L1369-1371), so build these first.
- Model mix: use Qwen3-4B/8B for volume and 14B/32B-NF4 for occasional proposals (L392-396). Caution: the paper says the small-model-only variant hurts (L1392-1399) and that AlphaEvolve "benefits from SOTA LLMs" (L91). Expect a weaker per-sample yield. FunSearch's millions-of-samples regime (L90) is the realistic reference point for 4-8B models.
- Output format: SEARCH/REPLACE requires an exact match (L381-382), which small models often break. Do this:
  - Keep full-block output as a configurable fallback (L385-387).
  - Log the diff-apply failure rate as a first-class metric (our addition).
- Use an evaluation cascade (L408-413) to protect a single-node sandbox: run a cheap syntax/smoke stage before any full run.
- Multiple metrics as a diversity device (L435-446). This is cheap: add secondary scores such as speed, simplicity or seed-robustness.
- The database is underspecified (L456-457). A simple MAP-Elites plus islands, following FunSearch, is the defensible default.
- Lower priority on a small budget:
  - meta-prompt evolution: it needs a capable model to write good instructions, and was ablated only on the tensor task (L1382-1386)
  - LLM-judge feedback: not optimized by the authors either (L1544-1545)
- Does not transfer:
  - ~100 compute-hour evaluations (L425-426)
  - TPU, Verilog, XLA or Borg targets (L1125-1327)
  - larger matmul sizes (L2184-2186)
  - human-expert problem curation (L1113-1116)

## 6. Gaps the paper leaves open (candidate contributions for a small team)
- No compute accounting: no samples, tokens or GPU-hours per result beyond "thousands" (L90, L1372-1373). A published samples-to-SOTA curve on open problems with open models would be new.
- Ablations are qualitative, with only 3 seeds and no numbers (L1379, L1397-1399). Quantified ablations at small scale (diff vs full rewrite, inspiration count, meta-prompt) are open.
- The database design is a single sentence (L456-457). Comparing selection, island and MAP-Elites variants under a fixed budget is open.
- No open-weights or small-model study beyond a single unnamed "small base LLM" curve (L1394-1395). The paper even claims FunSearch saw no benefit from larger LLMs (L91). Measuring how yield scales with model size (4B to 32B) is open.
- Fine-tuning the LLM inside the loop with RL, and NL concept summaries of the pool, are left untested at scale (L1443-1447). Distilling the evolved gains into the base model is a stated "natural next step" (L1530-1533). This ties directly to our RL track.
- LLM-graded evaluation is unoptimized (L1544-1548).
- Generalization is checked only for engineering tasks (unseen workloads, held-out shapes) (L1180-1182, L1253-1256). Overfitting of evolved heuristics on math tasks is not studied.
- When to pick which abstraction (L252-255, L1521-1525) is only a hypothesis and is testable cheaply.

## 7. Exact quotes worth citing
1. "millions of LLM samples used … thousands of LLM samples suffice" (L90)
2. "small LLMs used; no benefit from larger … benefits from SOTA LLMs" (L91)
3. "evolve heuristic search algorithms rather than directly evolving the constructions themselves" (L1068-1069)
4. "optimizing for multiple metrics often improves results for the single target metric" (L440)
5. "each of the components is responsible for a significant improvement in the results" (L1398-1399)
