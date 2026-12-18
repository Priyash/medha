# Direction review (18 Dec 2026)

## 1. Diagnosis
1. On 6.2 and 6.6 a strong optimiser already does the work: our L-BFGS beat AlphaEvolve, and the seed-only control is flat after about 20 generations (1.51476). To add anything, an 8B model would have to invent new algorithms, and at about 10^3 proposals it doesn't.
2. Open 8B "records" so far are refinements at large scale. ThetaEvolve: circle packing 2.6359857 vs 2.63586276 (inside a 1e-6 tolerance), and AC1 1.503133 vs 1.503164, but only by warm-starting from AlphaEvolve's construction (Fig. 6). That took 33-51k programs on 8×A100 (Tab. 2). TTT-Discover's Qwen3-8B used 25.6k rollouts and set no record (1.50525).
3. Our throughput is about 40 proposals an hour on the Mac, roughly 100× too low.
4. No run so far could have attributed a result to the LLM, because every arm shares the optimiser.
5. The test-time RL we can afford (about $9 an arm, 2×8 children per generation) is about 1/100 of TTT-Discover's scale. It can measure something; it cannot produce a record.

## 2. Recommended direction
**Pivot to discrete problems with integer exact scores and low-profile records. The LLM should evolve a short policy (move scoring and neighbourhood choice, ≤60 lines) inside a fixed, fast, exact local-search engine that is identical across all arms. Run at high throughput, with pre-registered equal-wall-clock and equal-dollar controls. A record is the upside; the paper is a controlled attribution study.**

Why:
- **Breadth is what a cheap model can supply, and these problems reward breadth.** AlphaEvolve's 6.60 wins came from trying "thousands of different exotic local search methods" (maths paper L3490-3492). Its runs were also effectively from scratch, because of a misplaced EVOLVE-BLOCK (see our `no_five_sphere.py`). n=11 and n=12 are first bounds with no human effort behind them.
- **Cheap models are enough here.** In FunSearch's "hard-soft" setting, model cost and effectiveness show "little correlation" (Ellenberg et al. L456-457). The maths paper found the cheapest model across many runs most cost-effective (L312-313).
- **It fixes throughput.** Answers of about 400 tokens with thinking off, scored in 5-10 s, give about 100 proposals an hour on the Mac, or about 5k an hour from vLLM on an L4. About $15 then buys 10^4-10^5 proposals, ThetaEvolve's inference scale.
- **Attribution is clean.** Only the policy varies between arms, and an integer +1 is certified exactly.
- **Caveat:** greedy priority builders alone are weak (Ellenberg: 96 at n=64 on the isosceles grid, against a record of 112). The policy has to steer local search, not a one-pass builder.

**Probabilities** (my estimates; the reviews' 2-20% is the prior):
- A record on 6.60 (n=11 or 12) or 6.42 by any arm: about 30%.
- Given such a record, the LLM arm finds it and no control does: about 45%.
- **So the primary claim (a credit-worthy, LLM-attributable record) is about 12%, against 2-5% for continuing on 6.2/6.6.**
- The controlled study itself is presentable whatever its outcome: about 90%.
- A tier-2 "system" record on 6.61: about 35%. Our meet-in-the-middle verifier allows m ≤ 26, while AlphaEvolve's capped m at 18 (its best was 1.119 at m=15). Credit for that goes to the verifier and the seed, not the LLM, and it must be reported that way.

## 3. Targets and experiment
**Gate 0 (CPU, free, today).** Run `scripts/eval/baseline_seed.py` for 6.60 (n=11 and 12), 6.42 and 6.61: 20 minutes each, starting from both `--start baseline` and `--start record`.
- If the seed alone beats a record, publish it as a baseline result; that problem is out for LLM attribution.
- A good LLM target is one where the seed from scratch ends at least 2 below the record and cannot improve it from the record.

**Primary target: 6.60, n=12 (record 33), with n=11 (record 31) run in the same jobs. Secondary target: 6.42 (record 1.1219).**

Arms. Each runs 8 hours of wall-clock on the same 8 CPU cores, with a 10 s budget per program, starting from scratch, and the identical engine and scorer:

| arm | what varies | seeds |
|---|---|---|
| L | Qwen3-8B 4-bit (Mac MLX) or vLLM on an L4 evolves the policy: PUCT, diff edits, a ≤600-token answer, thinking off | 3 |
| S | seed policy only, with fresh RNG restarts | 5 |
| R | the same loop with the LLM replaced by random mutation (constant jitter, operator reweighting, splicing seed fragments) | 3 |
| D | S again with extra CPU-hours equal in dollars to L's GPU (about 16 vCPU-hours per L4-hour) | 3 |
| N | optional: LLM best-of-N, always mutating the seed with no archive (does evolution matter?) | 1 |

Budget:
- Mac: L takes three overnight runs of about 24 hours in total. S, R and D run on CPU in the gaps.
- Cloud: if the Mac's yield is below 1 valid improving child per 50 proposals, rerun L on an L4 for 3 × 4 h, about $12. That leaves $8 in reserve for n=11 or 6.42.

Pass criterion (pre-registered):
1. A certified size of at least 34 at n=12 (or 32 at n=11; for 6.42, above 1.1219 as a certified lower bound).
2. Found by L in at least 1 seed and by none of the 14 control runs, D included.
3. Lineage: the diff of the record program from the seed is archived. Run fresh 10 times at 10× the program budget, it reaches the record size at least 3/10 times, while the seed policy reaches it 0/10 times.

Always report proposals, tokens, GPU-hours, dollars and the valid-child rate.

## 4. Stop doing
- LLM record attempts on 6.2 and 6.6. Publish 6.6's seed-only promotion as an optimiser result.
- Search programs with 60-120 s evaluations, 3k-token answers and thinking mode on the Mac.
- TTRL on an 80 GB A100 as a record route. Demote it to a single science probe, at most $10: pass@k of "child beats parent" on 200 frozen proposal tasks, before and after training.
- Adding problems that have not passed Gate 0.
- Orchestrator team-size engineering before any attribution arm has a result. It does not move P.
- Circle packing n=26. It is saturated at 2.635983 (Shinka, ThetaEvolve, and TTT's 8B all match it).

## 5. Papers to add (only those that change a decision)
- **"Mathematical discoveries from program search with large language models"** (Romera-Paredes et al., Nature 2024). Our FunSearch digest covers the wrong paper. This one sets how many proposals small models need.
- **"PatternBoost: Constructions in Mathematics with a Little Help from AI"** (Charton et al. 2024). It set the 6.60 records before AlphaEvolve; its local search is the right engine and the strongest control.
- **"Constructions in combinatorics via neural networks"** (Wagner 2021). Its cross-entropy method is the non-LLM control to use if arm R turns out weak.
- Before announcing anything, check arXiv for follow-ups to 2511.02864 on 6.42, 6.60 and 6.61. Records here move fast (maths paper L2877-2879).
