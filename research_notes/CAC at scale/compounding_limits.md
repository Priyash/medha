# CAC at scale: compounding model, fundamental limits, and what Stage 1 can show

*Research notes, 30 November 2026. Original analysis, so it carries no citation tags. Literature tags [V] and [U] are as defined in `ceilings_evidence.md`. The measurements in section 1 are reproduced by `python3 -I research/diag_cac_structure.py`, run from the repo root.*

---

## 1. Measured: the Stage 1 task stream has almost no compressible structure

`medha/compounding/dsl.py` builds each step by first drawing one of 12 operations uniformly at random, then drawing its parameter uniformly. Every step is drawn independently. The only dependence between steps comes from a rejection filter: the outputs must be non-empty and have more than 2 distinct values.

| Quantity | Value |
| --- | --- |
| Distinct parameterised steps | 23 |
| Generator entropy per step (12 operations, then parameter) | **4.244 bits** |
| Empirical marginal entropy per step, after the filter (20,000 sealed-mix tasks) | 4.211 bits |
| Empirical conditional entropy H(step \| previous step) | 4.182 bits |
| **Most structure an n-gram (chunk) library can exploit** | **≈ 0.06 bits per step, ≈ 1.5% of description length** |
| Most frequent 2-step chunks (`cumsum → square`, `square → reverse`, ...) | each in ≈2.5% of tasks |
| Most frequent 3-step chunks | each in ≈0.2% of tasks |
| Hits per task from the best 64-chunk library | ≈ 1.05 |

**What follows (source-coding theorem).** If the program source is (nearly) i.i.d., then a library of sub-compositions *cannot* lower the expected description length of a task below the per-step entropy. Encoding each step directly is already near-optimal. A helper that shortens some tasks lengthens others, because naming it from a larger vocabulary costs bits. Example: with 12 primitives plus 64 flat helpers, each symbol costs log₂76 = 6.25 bits instead of log₂12 = 3.58 bits. A depth-5 task with one chunk hit gets *longer*: 4 × 6.25 = 25 bits against 5 × 3.58 = 17.9 bits, before parameters.

This explains, on information-theoretic grounds, the "single-use library" finding (Berlot-Attwell et al. 2024 [U]): in a domain without recurring structure, there is nothing to reuse.

**What Stage 1 can still detect.** An LLM solver is not an optimal coder, so helpers can still lower *its* cost by three routes:
1. **Primitive wrappers** (`keep_gt(xs, k)`, and so on). These save output tokens and slips, but give no compositional compounding.
2. **Prior correction.** Helpers raise the model's probability on chunks it under-weights. This is the same effect exemplars give, so `cac` and `exemplars` should not separate.
3. **Algorithmic meta-helpers.** A helper that enumerates compositions of primitives against the shown examples turns induction into execution, so cost stops growing with depth. That only works if the solver can embed the examples and the sandbox's allow-list and timeout permit the loop: 23³ ≈ 12k candidates is feasible, 23⁵ ≈ 6.4M probably is not.
   - This is the scalable kind of abstraction: *tools that do search*, which Large Language Monkeys-style coverage [U] then exploits.

**Predictions, written down before any informative run.** These are *not* amendments to the pre-registration. They are recorded here so that later results can be read against them.
- P-S1: if `cac` admits mainly composition chunks, then |β_cac − β_exemplars| is below the bootstrap noise, and H1 fails for *structural* reasons, not because admission is wrong.
- P-S2: if H1 passes, the reuse audit shows the admitted helpers doing the work are wrappers or meta-helpers, not chunks.
- P-S3: H3 (non-saturation) fails within 20 cycles whatever the helper type. A fixed 23-step generator has a finite description-length floor, so the per-task cost floor is reached quickly.

**Recommendation: Stage 1b, a domain with recoverable latent structure.** Replace the i.i.d. step sampler with a *growing hidden concept grammar*:
- An adaptor-grammar or Chinese-restaurant-process prior over "concepts".
- Each new concept is a composition of primitives *and earlier concepts*, and is reused with Zipfian frequency.
- New concepts keep arriving along the stream, so new structure keeps appearing.

Because the generator is known, the **oracle library**, and with it the oracle cost curve, can be computed exactly. The CAC learner's β is then reported against an oracle β, not just against baselines. This is cheap (≈100 lines in `dsl.py` plus a new preset) and turns "does compounding exist?" into "what fraction of the available compounding does CAC capture?".

Reproduce: `python3 -I research/diag_cac_structure.py --tasks 20000 --seed 1003`. It uses the sealed depth mix 2–5 with the stream seed of seed 1's sealed stream.

---

## 2. A generational model: amplify, distil, grow

Notation, per generation g:
- s_g: sealed solve rate of the *weights alone*, at pass@1, with a fixed small token budget and no library.
- a_g = A(s_g, L_g, C): solve rate of the amplified solver (the same weights plus library L_g plus a search budget C).
- G_g = a_g − s_g: the amplification gap.
- η_g ∈ [0, 1]: compilation efficiency, the fraction of the gap the next generation keeps *without* the library or the search.
- s*(K): the capacity-limited ceiling for model size K.

    s_{g+1} = min( s_g + η_g · G_g ,  s*(K_{g+1}) )

**Three ways the loop stops, each matching a body of evidence:**

| Stop | Condition | Evidence |
| --- | --- | --- |
| Gap closes | G_g → 0 because the verifier is the model itself | GV-gap closes in 2–3 rounds [V]; R-Zero pseudo-label accuracy 79 → 63% [V] |
| Compile fails | η_g → 0: the amplified behaviour does not distil | Some chain-of-thought maths did not distil (Yu et al. 2024 [U]); RLVR does not expand pass@large-k (Yue et al. [V]) |
| Capacity binds | s_g → s*(K) | AlphaGo Zero 20-block vs 40-block [U]; Born-Again gains shrinking over generations [U] |
| (Budget) | Each generation's cost exceeds the budget. With p ≈ 2^(−λ·DL), reaching tasks of description length DL needs ≈ 2^(λ·DL) samples | Log-linear coverage scaling (Brown et al. [U]) |

**Each stage maps to one of these stops.**
- An exact verifier keeps G_g open: the gold-verifier ablation in Mind the Gap shows no loss of diversity [V].
- The library supplies new structure for amplification, as long as the domain has structure left (§1).
- Distillation, measured by the compilation ratio, turns test-time gains into weights.
- Growth raises s*(K).

**Compounding versus mere progress.**
- *Progress:* Δ_g = η_g·G_g > 0.
- *Compounding (acceleration):* Δ_{g+1} > Δ_g. Better weights make mining and search more productive, which is the cross-generation analogue of Stage 1's H2 elasticity.
- In every multi-generation result in `ceilings_evidence.md` (a), Δ_g *decreases*. The exceptions are the early AlphaGo Zero phase and Lee et al.'s exponential out-of-distribution gains in some settings.
- **The defensible pre-registered target is therefore sustained progress (Δ_g > 0 for at least 3 generations, with Δ_3 ≥ 0.5·Δ_1), not acceleration.** Acceleration is a secondary endpoint.

**A cross-generation cost metric.** T_g is the number of tokens generation g (weights plus its library) needs to reach a fixed solve rate on fresh tasks at a fixed difficulty. Compounding across generations means the slope γ of log T_g against g is below 0. The brief's "β < 0 sustained over 3+ distillation generations" becomes: within-generation β_g < 0 in each of generations 1–3, *and* γ < 0 across them.

---

## 3. Which limits are fundamental

| Kind | Limit | What it means for CAC |
| --- | --- | --- |
| **Physics** | Landauer: kT ln 2 ≈ 2.9×10⁻²¹ J per erased bit at 300 K. Lloyd 2000 (Nature 406 [U]): about 10⁵⁰ ops/s for 1 kg of matter | Not binding at any realistic scale. Energy, money and wall-clock bind roughly 10³⁰× earlier. On one M2 Max (~100 W) the binding budget is tokens per day |
| **Complexity** | If P ≠ NP, no polynomial-time solver exists for NP-hard families; checking is cheap while finding is hard | Compounding exploits *structure in the task distribution*; it cannot remove worst-case hardness. The cheap-check, hard-find asymmetry is exactly why exact-verifier domains compound and others do not |
| **Undecidability** | Rice's theorem: no algorithm decides non-trivial semantic properties of arbitrary programs. Halting needs timeouts | Helper correctness on *all* inputs cannot be verified. Tests are finite, so admission is statistical. Timeouts make the verifier conservative: slow-but-correct helpers are rejected. Certified Mechanistic Edits proves the same for network edits [V] |
| **Incompleteness / Löb** | A system cannot prove its successor's soundness in its own theory (Löb; "tiling agents", Yudkowsky & Herreshoff 2013 [U]) | Self-improvement cannot be self-certified. Certification must rest on *external anchors*: sealed evaluators, a fixed bank, human approval. The Gödel-machine ideal [V] is out of reach; DGM-style empirical validation [V] plus exact rollback is the practical substitute |
| **Information (structure)** | No Free Lunch (Wolpert & Macready 1997 [U]); the source-coding bound (§1) | Compounding is a property of *structured* distributions. In a domain whose generator is fixed and finite, the library's gain is bounded by the redundancy, and the cost floor is reached in finite time. "Unbounded" compounding needs a stream in which new structure keeps arriving |
| **Information (verification)** | Each check returns at most log₂(number of outcome patterns) bits. With verifier false-positive rate ε, accuracy has a compute-independent ceiling (Stroebl et al. [V]) | Learning speed is bounded by verifier bits. Reliability is bounded by ε. Neither improves with more samples |
| **Information (world knowledge)** | Facts about the world cannot be derived without observation. Self-verification gap ≈ 0 on factual QA [V] | Knowledge (Indian history, current events) does not compound by self-play. It accumulates at the rate of trusted input, and CSE is the right mechanism for it, not CAC |
| **Statistics (certificates)** | Finite-bank certificates are exact only on the bank. Off the bank: conformal K/(N+1) [V] | Non-interference at scale is a probability bound that tightens with N, never a universal guarantee |

---

## 4. What "large-scale unbounded" can and cannot mean

**It can mean:**
1. *No ceiling fixed in advance.* As long as (i) new structure keeps arriving (an open domain stream), (ii) exact or FP-bounded verifiers exist for the domains in the loop, and (iii) capacity may grow, the sealed solve rate can keep rising with compute. The rate is set by compute and by the arrival of new structure.
2. *Monotone, certified non-regression.* No committed step makes the anchors worse: exact on the bank, statistically bounded off it.
3. *Open-endedness in the observer sense* (Hughes et al. [V]). The system keeps producing artefacts that are novel and learnable to an observer, measured with ANNECS-style counts.

**It cannot mean:**
- unbounded capability on fixed compute, or in a fixed finite-structure domain (§1, §3);
- correctness beyond what the verifiers can check (the false-positive ceiling; Rice's theorem);
- self-certified safety of successors (Löb);
- new facts without observation;
- evidence of "superintelligence". No experiment in this programme could show it, and none is designed to.

**Demonstrated vs speculative, in one line each.**
- *Demonstrated:* multi-generation amplify–distil with exact verifiers (games, theorem proving, algorithmic ladders); growth extends plateaus; compute matching erases many claimed library gains.
- *Speculative:* the same loop sustained on LLM reasoning across ≥3 generations with library compilation; and ecosystem R_AI > 1 for shared abstractions. Neither has, to my knowledge, been measured.
