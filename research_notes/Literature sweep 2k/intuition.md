# Why self-improvement compounds or saturates: 13 principles

Paraphrased from the sweep. The numbers come from the papers cited in `bibliography.md`. [U] marks numbers taken from secondary sources.

1. **Reach is bounded by the sampler unless something new enters.**
   - RLVR beats the base model at small k, but the base wins at large pass@k, and the gap narrows with more RL (Yue et al. 2025).
   - Distilling from a stronger teacher is what expands reach.
   - *Medha:* measure C1/C2 at large k. A self-loop on a frozen 4B model will saturate unless a library, a verifier or data supplies novelty.
2. **Long, stabilised RL can expand reach, mostly where the base is weak.**
   - ProRL (KL control, periodic reference resets, a 136K-problem multi-domain suite) gains even where the base fails at every k.
   - The gain correlates negatively with base pass@128.
   - *Medha:* point amplification at low-coverage domains.
3. **Entropy is spent to buy accuracy.**
   - Across 11 runs, Cui et al. fit R = −a·e^H + b. Most entropy is consumed early.
   - Targeted interventions (Clip-Cov/KL-Cov) touch only about 10⁻⁴–10⁻³ of tokens.
   - The H=0 ceiling is an extrapolation.
   - *Medha:* prefer targeted KL to a global entropy floor (`compile.py`, `kl_top`).
4. **Self-generated labels degrade as the curriculum hardens.**
   - R-Zero (Qwen3-4B): +6.5 on maths over 3 iterations. Pseudo-label accuracy fell 79% → 63%, and performance dropped at iteration 4.
   - Matches Medha's simulator result for C5: self-agreement has zero effect.
5. **Executor-grounded self-play generalises.**
   - Absolute Zero uses a code executor for both validation and checking, with a learnability reward of 1 − solve rate (0 at solve rates 0 or 1).
   - Code-only self-play transferred to maths.
   - This is WACS tier A.
6. **Replacing data collapses; accumulating it bounds error.**
   - Recursive training on replaced self-data loses the tails (Shumailov et al., Nature 2024).
   - Accumulating keeps test error bounded across iterations: proved for linear models, observed for LMs, VAEs and diffusion (Gerstgrasser et al.).
   - *Medha:* compile over the ledger (`CompileCorpus(window=None)`).
7. **Restarting from base limits drift, but a small problem pool still overfits.**
   - ReST-EM caps correct solutions at 10 per problem.
   - On APPS, almost all of the gain came in iteration 1.
   - The horizon is set by the problem pool, so arrival rate (C4) matters.
8. **Archives of stepping stones beat greedy climbing.**
   - DGM went from 20% to 50% on SWE-bench over 80 iterations.
   - Greedy or no-archive variants did much worse, and the best lineage passed through regressions.
   - DGM's gains came from scaffolding on a frozen model.
9. **Library learning counts only with audited reuse at matched compute.**
   - DreamCoder needed both library learning and its recognition model.
   - LEGO-Prover and TroVE show little direct reuse, and lose their edge at matched compute.
10. **Abstraction search is cheap enough to run every cycle.** Stitch is 3–4 orders of magnitude faster than DreamCoder's refactoring, with comparable compression.
11. **Schemas make absorption fast; a new dimension is slow by necessity.**
    - Tse et al. (2007): with a schema in place, one-trial associations became hippocampus-independent within 48 h.
    - McClelland, McNaughton & Lampinen (2020): the projection onto known dimensions is learned fast without interleaving; a new dimension needs interleaved learning.
    - *Medha:* `compounding/schema.py`.
12. **Grow from a trained seed; write sparsely.**
    - G_stack reaches a 7B model's 300B-token loss with 194B tokens, but only when stacking a trained model.
    - Sparse memory finetuning loses 11% on NaturalQuestions, against 71% for LoRA and 89% for full finetuning, at equal acquisition.
    - CPS is the exact, certified end of this spectrum.
13. **Compounding systems keep large, partially connected populations, and still pay more per idea over time.**
    - Larger groups keep more cultural complexity, and intermediate fragmentation maximises the rate of accumulation (Derex et al.).
    - US research productivity fell by about 41× since the 1930s while effort rose about 23× (Bloom et al. 2020).
    - *Medha:* β < 0 is local. Sustained compounding needs growing absorption compute.

## Measured horizons

| System | Signal | Horizon | Stall cause |
|---|---|---|---|
| R-Zero, 4B | majority-vote pseudo-labels | 3 iterations, drop at 4 | label accuracy 79% → 63% |
| R-Zero, 0.6B | same | 1 | capacity, label quality |
| ReST-EM, APPS | unit tests | about 1 | small pool overfits |
| ReST-EM, MATH | answer check | a few | diminishing returns |
| DreamCoder | executor + MDL | about 8–10 cycles | fixed task corpus |
| DGM | benchmark score | 80 iterations, still rising | frozen base; about USD 22k per run |
| ProRL | verifiable rewards | 2k+ steps with resets | plateaus where the base is strong |

No published LLM loop shows ≥10 generations of rising sealed solve rate at matched compute. Even 5–6 with audited reuse would be a publishable result for Medha.

## What our own first test adds

In `research/absorption_experiment.py` (growing hierarchical world, 5 seeds, 12 generations), the arms ranked as follows:

- **Plain mining from solved programs:** the share of the oracle falls from about 0.75 to 0.54 by generation 5.
- **Three times more candidates:** no change.
- **Wake search one level deeper (amp1):** a share of about 0.83–0.89, at about 5× the compute.
- **Wake search two levels deeper (amp2):** about 0.84–0.94, at about 13× the compute.
- **Parent abduction:** the same level as amp2, at about 95× the compute.

The cheapest lever on absorption is **reach**. That supports CAC-R's C1, and it makes principle 13 concrete: the cost of keeping pace grows with how deep the new structure is.
