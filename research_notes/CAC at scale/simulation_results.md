# CAC at scale: executable evidence (simulation)

*Research notes, 30 November 2026. All numbers here were measured in this project and are reproducible:*

```bash
python3 -I research/cac_scale_sim.py --seeds 0 1 2 3 4 --generations 5 --n-sealed 40 --disc-max-len 5 --out results/cac_scale_sim_v2
python3 -I research/summarize_cac_sim.py results/cac_scale_sim_v2
```

## Why a simulator, and what it is

CAC-G's claims concern a *loop*: amplify → abstract → compile → grow → (self-)discover, gated and compute-matched. An LLM run tests that loop slowly and with many confounds. `research/cac_scale_sim.py` makes every stage real, but cheap:

| Stage | In the simulator | LLM analogue |
|---|---|---|
| Amplify | Best-first program search under a fixed budget (6,000 units per task; 1 unit = one primitive step on 4 examples) | Sampling or tree search with an executor |
| Weights | An interpolated Markov prior over tokens | The model's distribution over programs |
| Abstract | Mine 2–4-step chunks from verified solutions; admit only if the validation stream is solved at least as well at lower cost *with the larger vocabulary* (compute-matched); turnover | CAC library |
| Compile | Refit the prior on all accumulated verified solutions, with a gate | Distillation into weights |
| Grow | Raise the prior's context order (0 → 1 → 2) | Model growth |
| Discover | Self-play with no tasks: enumerate one's own canonical programs, fingerprint them by execution on reachable states, confirm collisions on a larger state set, and forbid non-canonical forms (complete under shortlex rewriting) | Lemma or rewrite-rule discovery; behaviour-based sample dedup |
| Sealed evaluation | Fresh tasks every cycle, never used for learning | Sealed stream |

**Two worlds:**
- **iid** is CAC Stage 1's own generator: steps drawn independently, with ≈1.5% first-order redundancy (`diag_cac_structure.py`).
- **grammar** is Stage 1b: a hidden concept grammar that gains one concept per cycle. Concepts are built from primitives *and earlier concepts*, and reused with Zipf frequency (newest most popular). The world keeps getting harder, so the oracle (true concepts as the library, true frequencies as the prior) falls from 0.97 to 0.85 over the run.

## v1: a failure that became a design rule

The first run applied discovered rules to every window of a candidate program, including windows that cut across admitted library abstractions. In the grammar world the full system then did *worse* than library + compile alone (generation 3: 0.315 against 0.426).

- **Diagnosis.** The rules were sound: zero false rules on states reached by up to 6 random steps, and no sealed task made unsolvable. The damage came from **normal forms rewriting across concept boundaries**. The same world concept then appeared in different surface forms in different solutions, its chunk counts split, and library tokens containing non-canonical windows were blocked.
- **Fix.** Apply rules only to runs of primitives, and treat admitted abstractions as exempt macros. Search over primitives stays complete. The grammar-world full system then rose to 0.389–0.472 (generations 2–3).
- **Design rule:** *intrinsic normal forms must never cut across extrinsic abstractions.* (`results/cac_scale_sim/summary_v1_rules_span_library.md` vs `summary.md`.)

## v2: 5 seeds × 5 generations, 40 sealed tasks per cycle

Sealed solve rate, mean per generation. The last column is the difference from `base` in the final generation, with a paired bootstrap 95% CI over tasks (n = 600 per arm). Full table: `results/cac_scale_sim_v2/summary.md`.

**iid world** (no reusable world structure):

| Arm | g0 | g1 | g2 | g3 | g4 | vs base, g4 |
|---|---|---|---|---|---|---|
| base | 0.535 | 0.532 | 0.558 | 0.542 | 0.543 | – |
| exit (compile + grow, no library) | 0.535 | 0.535 | 0.548 | 0.502 | 0.538 | −0.005 [−0.033, +0.025] |
| lib (CAC Stage 1 analogue) | 0.535 | 0.527 | 0.532 | 0.523 | 0.505 | **−0.038 [−0.058, −0.018]** |
| cacg-nogrow | 0.535 | 0.553 | 0.605 | 0.603 | 0.618 | +0.075 [+0.042, +0.108] |
| cacg | 0.535 | 0.553 | 0.583 | 0.540 | 0.565 | +0.022 [−0.012, +0.058] |
| disc (self-discovery only) | 0.535 | 0.633 | 0.670 | 0.657 | 0.657 | **+0.113 [+0.088, +0.140]** |
| full | 0.535 | 0.627 | 0.700 | **0.713** | 0.673 | **+0.130 [+0.097, +0.167]** |
| base at 2× / 4× / 8× budget (final stream) | | | | | 0.605 / 0.620 / 0.645 | |

**grammar world** (growing world structure):

| Arm | g0 | g1 | g2 | g3 | g4 | vs base, g4 |
|---|---|---|---|---|---|---|
| base | 0.197 | 0.220 | 0.200 | 0.202 | 0.167 | – |
| exit | 0.197 | 0.372 | 0.383 | 0.320 | 0.240 | +0.073 [+0.033, +0.113] |
| lib | 0.298 | 0.397 | 0.472 | 0.402 | 0.275 | **+0.108 [+0.078, +0.140]** |
| cacg | 0.370 | 0.487 | 0.453 | 0.360 | 0.277 | +0.110 [+0.067, +0.157] |
| disc | 0.197 | 0.310 | 0.305 | 0.277 | 0.268 | **+0.102 [+0.078, +0.125]** |
| full | 0.370 | 0.457 | 0.452 | 0.352 | 0.258 | +0.092 [+0.048, +0.135] |
| **oracle** | 0.968 | 0.922 | 0.875 | 0.863 | 0.848 | +0.682 |
| base at 2× / 4× / 8× budget | | | | | 0.250 / 0.270 / 0.305 | |

### What v2 establishes

1. **Libraries work only where the world has reusable structure.** grammar +0.108; iid **−0.038** (significant). In iid, admitted chunks cost more in vocabulary dilution than they save. This confirms prediction P-S1 (`compounding_limits.md` §1) and the "single-use library" finding.
2. **Self-discovery works in both worlds**, about +0.10 to +0.11, *including* where libraries fail. It needs no world data.
3. **It beats raw compute.** In iid the full system at 1× budget (0.67–0.71) beats the base solver at 8× budget (0.645).
4. **Compounding is real but bounded in both worlds.**
   - iid full rises for three generations (Δ = +0.092, +0.073, +0.013), then **falls** at g4 (−0.040).
   - Every grammar learner peaks at g1–g2, then falls behind the world. cacg's share of the oracle's solve rate is 0.38 → 0.53 → 0.52 → 0.42 → 0.33.
   - E1's non-saturation criterion (Δ₃ ≥ 0.5·Δ₁) fails in both worlds.
5. **The binding constraints, as measured:**
   - **Verifier false positives grow with depth.** The false-rule rate is 0.7% with rules up to length 4 and 2.2% with length 5. Length-5 discovery cost ≈10× length 4 (overhead 1,177 → 12,137 task-budgets) and its admission was *not gated*, so a net-harmful level was kept. That caused the g4 drop.
   - **Absorption rate falls below the world's arrival rate.** The grammar world adds one concept per cycle. The library holds ≈7–8 entries against 18 concepts by the end; it absorbs too few candidates per cycle (4, minimum count 3, cap 24) and turns over too fast.
   - **Growth on few solutions overfits.** In iid cacg-nogrow (+0.075) beats cacg (+0.022): a bigram prior fitted on a few hundred solutions generalises worse than a unigram.

## v3: the mechanism fixes

Tested as new arms on the same streams and configuration:

| Arm | What changes |
|---|---|
| `disc-gated` | Each new discovery level is admitted only if it improves a 24-task gate stream (solved ≥, cost <); otherwise it is rolled back exactly and discovery stops. Confirmation states double per level beyond 4 |
| `cacg+` | Absorption capacity: 8 candidates per cycle, minimum count 2, library cap 48, turnover window 4 cycles. Admission is still compute-matched |
| `full-gated` | Both |

Results (5 seeds, final generation vs `base`, paired bootstrap 95% CI; overhead in task-budgets):

| Arm | iid | overhead | grammar | overhead |
|---|---|---|---|---|
| disc (v2) | +0.113 [+0.088, +0.140] | 11,908 | +0.102 [+0.078, +0.125] | 12,054 |
| **disc-gated** | +0.112 [+0.087, +0.138] | **3,164** | +0.100 [+0.077, +0.123] | 11,108 |
| cacg (v2) | +0.022 [−0.012, +0.058] | 430 | +0.110 [+0.067, +0.157] | 854 |
| cacg+ | +0.060 [+0.025, +0.095] | 657 | +0.000 [−0.038, +0.038] | 1,402 |
| full (v2) | +0.130 [+0.097, +0.167] | 12,137 | +0.092 [+0.048, +0.135] | 12,634 |
| full-gated | +0.080 [+0.047, +0.117] | 48,717 | +0.052 [+0.010, +0.092] | 22,285 |

- **Gating discovery is a free win when it rejects.** disc-gated keeps disc's gain at about a quarter of the overhead in iid. Its false-rule rate is 0.13% against 2.2%.
- **The gate is too loose.** Its criterion is "solved ≥, cost <" on 24 tasks. It admitted levels 4 and 5 for cost savings of 0.2% and 0.005%, which is noise. In full-gated, one iid seed kept level 5 (≈298M units, 3.1 GB RSS), which is why that arm's overhead is the largest of all. The fix is a margin, e.g. cost lower by ≥ 2% *after* charging the level's own discovery compute amortised over the next generation.
- **More absorption without a prior fix makes things worse.** cacg+ starts higher in grammar (0.51 at g0) and collapses to 0.17. More library tokens dilute a prior that is already wrong about what is new (see v4).

## v4: decomposing the gap to the oracle

New arms (grammar world, 5 seeds):
- `orclib`: the true concepts are the library, so library coverage is perfect, and the prior is learned as usual.
- `orclib-lag1`: the same library, one cycle behind the world.
- `-rec`: the prior is fitted on the last 4 cycles' solutions only, instead of all of them.
- `amp4`: the wake (amplify) search gets 4× the budget. Sealed evaluation stays at 1×, and the ledger charges the extra compute.

| Arm | g0 | g1 | g2 | g3 | g4 | vs base, g4 | share of oracle, g4 |
|---|---|---|---|---|---|---|---|
| oracle | 0.968 | 0.922 | 0.875 | 0.863 | 0.848 | +0.682 | 1.00 |
| orclib | 0.762 | 0.550 | 0.515 | 0.418 | 0.348 | +0.182 [+0.137, +0.228] | 0.41 |
| orclib-lag1 | 0.635 | 0.463 | 0.453 | 0.395 | 0.323 | +0.157 [+0.112, +0.200] | 0.38 |
| orclib-rec | 0.762 | 0.547 | 0.535 | 0.475 | 0.435 | +0.268 [+0.218, +0.320] | 0.51 |
| orclib-amp4 | 0.773 | 0.572 | 0.568 | 0.492 | 0.428 | +0.262 [+0.217, +0.307] | 0.50 |
| orclib-amp4-rec | 0.773 | 0.552 | 0.582 | 0.522 | 0.500 | +0.333 [+0.287, +0.383] | 0.59 |
| cacg+rec | 0.512 | 0.382 | 0.340 | 0.250 | 0.165 | −0.002 [−0.042, +0.038] | 0.19 |
| amp4 | 0.553 | 0.452 | 0.435 | 0.327 | 0.310 | +0.143 [+0.098, +0.187] | 0.37 |
| amp4-rec | 0.553 | 0.450 | 0.437 | 0.357 | 0.387 | +0.220 [+0.175, +0.268] | 0.46 |

1. **The library is not the ceiling; the prior is.** With a *perfect* library, the learned-prior system reaches 0.35, against the oracle's 0.85. Being a cycle behind the world costs only 0.025 more.
2. **The mechanism is survivorship bias in compile.** The prior is fitted only on *solved* tasks. The newest concepts are the most frequent in the world (Zipf, newest first), but tasks containing them are the ones that fail. So they get almost no prior mass, so they keep failing: an absorbing state. Accumulating *all* past solutions, recommended against model collapse, makes it worse, because the prior stays anchored to an old distribution.
3. **Recency and amplification each recover about half the lost ground, and they stack.** With both, the share of the oracle is 0.80, 0.60, 0.66, 0.60, 0.59 by generation: **flat after g1**. This is the first configuration whose lag behind the world stops growing.
4. **They need each other.** Recency alone hurts with a learned library (cacg+rec −0.002): a short window holds too few solutions unless amplification supplies them. amp4-rec is the only learned-library arm that rises in the last generation (0.357 → 0.387).

## v5: noisy verifier (unstructured-domain proxy)

Learning-time verifier with false positives. With rate τ = 0.1, a failed task is a "trap" that always yields the same wrong program (systematic). Otherwise, with rate ε = 0.3, a random wrong program is accepted. `noisy-agree` accepts a solution only if an independent re-solve agrees on 16 fresh inputs. Sealed evaluation is always exact.

| Arm | iid vs base, g4 | false accepts among wake solutions | grammar vs base, g4 | false accepts |
|---|---|---|---|---|
| cacg+ (clean) | +0.060 [+0.025, +0.095] | 0% | +0.000 [−0.038, +0.038] | 0% |
| noisy | +0.025 [−0.008, +0.058] | 16.2% | **+0.195** [+0.153, +0.235] | 33.7% |
| noisy-agree | +0.025 [−0.008, +0.060] | 5.2% | +0.120 [+0.078, +0.162] | 14.9% |

- **Agreement cuts false accepts 2–3×** (traps are uncatchable by construction).
- **But in grammar the noisy arm beats the clean one.** Random wrong programs spread prior mass over all primitives: involuntary exploration that counteracts the survivorship-biased prior of v4. This noise model is therefore *not* a fair test of unstructured domains, where errors are plausible and get reinforced. v6 replaces it with near-miss errors (fit the examples, fail the hidden tests) and makes the exploration explicit.

## v6: reach-preserving compile, and realistic verifier noise

New ingredients:
- **Reach floor (`smooth`).** The compiled prior is mixed with uniform, p = 0.7·p_fit + 0.3/n. Every token keeps at least 0.3/n of the mass, so on any task the compiled prior costs at most (1/0.3)^k times uniform search, while familiar structure can get arbitrarily cheaper.
- **Near-miss noise (`best-nm*`).** The learning-time verifier accepts the first program that fits the 4 examples but fails the hidden tests, which is plausible and systematic. In addition, 10% of failed tasks are traps that always yield the same wrong program.
- **Agreement.** `-agree` re-solves with the same prior; `-diverse` re-solves with a uniform prior. A solution is accepted only if the two agree on 16 fresh inputs.

Grammar world, 5 seeds:

| Arm | g0 | g1 | g2 | g3 | g4 | vs base, g4 | share of oracle by generation |
|---|---|---|---|---|---|---|---|
| cacg (v2) | 0.370 | 0.487 | 0.453 | 0.360 | 0.277 | +0.110 [+0.067, +0.157] | 0.38 … 0.33 (falling) |
| cacg+smooth | 0.663 | 0.697 | 0.618 | 0.598 | 0.483 | +0.317 [+0.277, +0.358] | 0.68, 0.76, 0.71, 0.69, 0.57 |
| **amp4-rec-smooth** | 0.692 | 0.697 | 0.672 | 0.660 | 0.603 | **+0.437 [+0.392, +0.480]** | **0.71, 0.75, 0.77, 0.76, 0.71** |
| orclib-amp4-rec-smooth | 0.902 | 0.857 | 0.812 | 0.760 | 0.740 | +0.573 [+0.530, +0.617] | 0.93, 0.93, 0.93, 0.88, 0.87 |
| best-nm (7.9% false accepts) | 0.692 | 0.683 | 0.680 | 0.615 | 0.545 | +0.378 [+0.335, +0.422] | 0.71, 0.74, 0.78, 0.71, 0.64 |
| best-nm-agree | identical to best-nm | | | | | +0.378 | (re-solve reproduces the error) |
| best-nm-diverse (9.4%) | 0.643 | 0.603 | 0.582 | 0.532 | 0.450 | +0.283 [+0.245, +0.322] | |

1. **The reach floor is the largest single fix found.** It takes cacg+ from +0.000 to +0.317.
2. **Amplify + recency + reach floor gives the first learned-library system whose lag behind the growing world does not grow over 5 generations.** Its share of the oracle is flat at about 0.71–0.77, against cacg's falling 0.38 → 0.33. Its gain is 4× cacg's, and its final sealed cost (3,239) is the lowest of any learned arm.
3. **Systematic verifier errors erode compounding slowly.** At 7.9% false accepts the share of the oracle starts falling after g2. The errors accumulate in the fitted prior and the library.
4. **Self-agreement is not verification.** Re-solving with the same prior changes nothing. Re-solving with a different prior rejects many *true* solutions (963 accepted against 1,309) and barely changes the false-accept rate. Errors that are systematic for the solver are not caught by re-deriving with the solver's own information. Only **new evidence** catches them (v7b tests external audit).

**Interpretation.** The ML-fitted compile step is the wrong objective for a compounding loop. It maximises likelihood of what was *solved*, which (a) narrows coverage, (b) is biased toward old structure (survivorship) and (c) lags a drifting world. The search-relevant objective keeps reach (a floor of mass everywhere), tracks the present (a recency window) and is fed by a stronger amplifier than the deployed policy (a wake-budget margin). This matches a reported LLM phenomenon: RL fine-tuning raises pass@1 but lowers pass@k at large k, below the base model's coverage (Yue et al. 2025, arXiv 2504.13837 [U]). That is the same loss of reach, observed in real models.

**v6, iid world** (no reusable world structure; 5 seeds, final generation vs base):

| Arm | vs base, g4 |
|---|---|
| cacg+ | +0.060 [+0.025, +0.095] |
| amp4-rec | +0.008 [−0.025, +0.045] |
| cacg+smooth | +0.077 [+0.042, +0.112] |
| amp4-rec-smooth | +0.067 [+0.033, +0.100] |
| best-nm / best-nm-diverse | +0.042 / +0.055 |
| disc (v2) | +0.113 [+0.088, +0.140] |
| full (v2) | +0.130 [+0.097, +0.167] |

- **Where the world has no reusable structure, the extrinsic fixes add little.** The reach floor helps a bit; amplification and recency on their own do nothing.
- **Intrinsic self-discovery stays the dominant mechanism there.** The two channels are complementary: extrinsic (library + reach-preserving compile) carries the growing-structure world, intrinsic (gated discovery) carries the structureless one. The integrated arm `cacg-r` (v7) combines them.

## v7b: noise tolerance of the reach-preserving learner (grammar, 5 seeds)

All noisy arms are amp4-rec-smooth with *every* near-miss accepted (fits the examples, fails the hidden tests) plus a varying trap rate τ: failed tasks that always yield the same random wrong program.

| Arm | false accepts among wake solutions | vs base, g4 | share of oracle by generation |
|---|---|---|---|
| clean (amp4-rec-smooth) | 0% | +0.437 [+0.392, +0.480] | 0.71, 0.75, 0.77, 0.76, 0.71 |
| near-miss + τ 0.1 (best-nm) | 7.9% | +0.378 [+0.335, +0.422] | 0.71, 0.74, 0.78, 0.71, 0.64 |
| near-miss + τ 0.2 | 11.7% | +0.385 [+0.342, +0.428] | 0.68, 0.73, 0.74, 0.76, 0.65 |
| near-miss + τ 0.4 | 16.5% | +0.372 [+0.330, +0.413] | 0.65, 0.78, 0.81, 0.76, 0.64 |
| near-miss + τ 0.4 + 25% audit | (17.7% before audit) | +0.380 [+0.338, +0.422] | 0.66, 0.77, 0.79, 0.74, 0.65 |

1. **The damage does not scale with the false-accept rate.** Doubling it (7.9% → 16.5%) leaves the cost at ≈0.06, and every noisy arm ends at share ≈0.64–0.65.
2. **What costs is the near-misses, which are constant across arms. Random wrong programs (traps) are nearly harmless.** The reach floor and the recency window treat them as exploration noise and flush them. Near-misses are close to the truth, so they enter the library and the prior as plausible structure. **For unstructured domains the error *type* matters more than the rate.** Plausible, truth-correlated errors are the dangerous ones, and they are exactly the errors LLM judges make.
3. **The audit test was underpowered.** A 25% audit removes only a quarter of the near-misses, so a gain of ≈0.015 was expected, well inside the CI. (Caveat: `train_false_accepts` is measured before the audit removes anything.) Audit-rate dose–response, with revocation of what failed solutions contributed to the library, is the open next test.

## v7: 10 generations (`results/cac_scale_sim_v7`, 5 seeds, discovery up to length 4)

`cacg-r` = amp4-rec-smooth + gated discovery with a fixed 2% margin. The last column is the mean over g8–9 vs base, paired bootstrap 95% CI.

**grammar**, share of oracle by generation:

| Arm | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 | g8–9 vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.20 | 0.24 | 0.23 | 0.23 | 0.20 | 0.26 | 0.27 | 0.24 | 0.28 | 0.30 | – |
| cacg | 0.38 | 0.53 | 0.52 | 0.42 | 0.33 | 0.36 | 0.23 | 0.21 | 0.24 | 0.17 | −0.062 [−0.092, −0.033] |
| disc-gated | 0.20 | 0.34 | 0.35 | 0.32 | 0.32 | 0.38 | 0.41 | 0.35 | 0.38 | 0.40 | +0.083 [+0.068, +0.099] |
| amp4-rec-smooth | 0.71 | 0.75 | 0.77 | 0.76 | 0.71 | 0.70 | 0.59 | 0.57 | 0.56 | 0.53 | +0.203 [+0.174, +0.233] |
| cacg-r | 0.71 | 0.76 | 0.79 | 0.74 | 0.69 | 0.68 | 0.61 | 0.57 | 0.53 | 0.54 | +0.195 [+0.164, +0.227] |

(The oracle's own solve rate falls 0.97 → 0.78 as the world grows harder.)

**iid**, g8–9 vs base: cacg −0.029 [−0.057, −0.002]; **disc-gated +0.126 [+0.107, +0.145]**; amp4-rec-smooth +0.062 [+0.037, +0.086]; cacg-r +0.040 [+0.013, +0.067].

1. **The 5-generation plateau of amp4-rec-smooth does not hold.** The share falls after g5. The fixes delay the decline by about 4 generations and keep a large absolute gain, but they do not bound the lag.
2. **Diagnosis: survivorship bias in mining.**
   - At g9 the learned library covers 11–16 of 32 concepts *behaviourally*: fingerprints on 64 reachable states. By exact match it covers only 0–5, because the same concept appears in equivalent surface forms.
   - It covers only **1–2 of the 10 newest** concepts, the most used, so usage-weighted coverage is 0.13–0.29.
   - Candidates are ranked by count × (length − 1) over *all* accumulated solutions, so old concepts always outrank new ones. → v8: mine from the last 4 cycles only.
3. **Intrinsic discovery is the non-decaying channel.** disc-gated's share *rises* (0.20 → 0.40) and it is the best arm in iid.
4. **The fixed-margin gate rejected a useful level.** In cacg-r, level 3's measured saving on the 24-task gate stream was only 0.8–1.5% next to the stronger extrinsic learner, so the 2% margin rejected it in 2 of 3 iid seeds (kept levels: 2, 2, 3). disc-gated keeps level 3 (saving 2.8–4.2%), and that is worth +0.126. → v9: an **amortised** gate. Admit if solved ≥ and (cost saving per gate task) × (tasks expected in the rest of the run) ≥ the level's discovery compute.

## v8: recency-windowed mining (`results/cac_scale_sim_v8`, grammar, 10 generations, 5 seeds)

`-mw` mines candidates from the last 4 cycles' solutions only. `cacg-r2` = cacg-r + mw. Coverage = usage-weighted share of the world's concepts whose behaviour (16 probes) matches a library entry.

| Arm | share of oracle g0 … g9 | usage coverage g0 … g9 | newest-5 concepts in library g0 … g9 | g8–9 vs base |
|---|---|---|---|---|
| amp4-rec-smooth | 0.71 0.75 0.77 0.76 0.71 0.70 0.59 0.57 0.56 0.53 | 0.35 0.44 0.35 0.27 0.29 0.25 0.24 0.26 0.22 0.19 | 1.8 2.7 1.5 0.8 0.8 0.6 0.5 0.6 0.5 0.3 | +0.203 [+0.174, +0.233] |
| amp4-rec-smooth-mw | 0.71 0.75 0.84 0.78 0.70 0.72 0.58 0.61 0.60 0.51 | 0.35 0.45 0.42 0.40 0.38 0.39 0.35 0.41 0.37 0.32 | 1.8 2.8 2.1 1.8 1.5 1.4 1.1 1.5 1.3 0.9 | +0.212 [+0.181, +0.242] |
| cacg-r2 | 0.71 0.76 0.87 0.80 0.70 0.73 0.60 0.60 0.60 0.54 | 0.35 0.44 0.49 0.48 0.38 0.35 0.36 0.40 0.37 0.36 | 1.8 2.7 2.5 2.1 1.5 1.1 1.3 1.3 1.3 1.3 | +0.222 [+0.191, +0.253] |

- **Recency in mining stops coverage decaying, but it stays low.** Coverage holds at ≈0.35–0.40 instead of falling to 0.19, and the share of the oracle still declines to ≈0.5–0.55. Peak share rises (0.84–0.87 at g2).
- **Absorption funnel** (`research/diag_absorption.py`, trace of amp4-rec-smooth-mw, 2 seeds, 294 (cycle, newest-5 concept) pairs):

  | Stage | Share |
  |---|---|
  | in library | 29% |
  | never in a wake solution (reach) | 21% |
  | **in wake solutions but never a candidate** | **42%** |
  | candidate rejected by the gate (mostly unused on validation) | 7% |

  **Candidate selection is the bottleneck.** Exact-surface chunk counts are split across behaviourally equivalent forms of a new concept, while fragments and old concepts take the 8 slots. → v10: **behavioural mining**. Merge chunks by execution fingerprint, skip behaviours the library or a single primitive already covers, and represent each group by its commonest form.

## v9–v10 and the decisive control (10 generations, 5 seeds)

**Control: true library + reach-preserving compile over 10 generations** (`results/cac_scale_sim_v8`, grammar):

| Arm | share of oracle g0 … g9 |
|---|---|
| orclib (true library, accumulate-all ML compile) | 0.79 0.60 0.59 0.48 0.41 0.45 0.31 0.28 0.28 0.24 |
| **orclib-amp4-rec-smooth** (true library + amplify + recency + reach floor) | **0.93 0.93 0.93 0.88 0.87 0.93 0.87 0.89 0.91 0.90** |
| amp4-rec-smooth-fp (learned library, behavioural + recent mining) | 0.71 0.80 0.84 0.78 0.68 0.72 0.58 0.59 0.60 0.54 |

**This is the cleanest result of the series.**
- **With adequate absorption, the reach-preserving compile keeps a bounded lag behind a growing world for all 10 generations.** The share of the oracle is flat at ≈0.9, while the world grows from 3 to 33 concepts and the oracle's own solve rate falls 0.97 → 0.78.
- **Without the compile fixes, even the true library collapses.**
- **So the prior-side mechanisms are sufficient, and absorption (C4) is the one remaining binding constraint** for the learned system.

**v10: behavioural mining** (`-fp`):
- Funnel (2 seeds, 294 pairs): in library 29% → 32%; seen-but-not-candidate 42% → 35%; rejected 7% → 9%.
- g8–9 vs base: +0.222 [+0.190, +0.253] against +0.212 for -mw. The share still ends at ≈0.54.
- The remaining leak:
  - Short (length-2) concepts are under-ranked by count × (length − 1). 29 of 52 missed concepts have length 2.
  - Many new concepts appear only 1–2 times in the 4-cycle window and lose the 8 candidate slots.
  - So absorption is capacity-limited relative to the arrival rate. → v11 sweeps candidates per cycle (8 / 16 / 32).

**v9: amortised discovery gate** (admit if solved ≥ and saving per task × future tasks ≥ the level's discovery compute):

| World | disc-gated (any saving) | disc-amort | cacg-r (2% margin) | cacg-r3 (amortised + mw) |
|---|---|---|---|---|
| iid, g8–9 vs base | **+0.126** [+0.107, +0.145], levels 3 | +0.096 [+0.079, +0.113], levels 1–2 | +0.040 | +0.026 |
| grammar | +0.083 | +0.044 | +0.195 | +0.222 [+0.191, +0.253] |
| discovery compute (iid) | 2,970 | 249 | 1,371 | 249 task-budgets |

- **At the simulator's horizon (≈2,300 tasks per run) the amortised gate is too strict.** It rejects level 3, which is worth ≈+0.03 solve rate.
- Level 3's value is mostly *solves*, not cost. On a 24-task gate stream that is under one task, so it is invisible. And the cost saving alone does not repay ≈3,000 task-budgets over 2,300 tasks.
- **Lesson:** the gate's criterion is horizon-dependent. At deployment scale (millions of tasks), any level with positive saving pays back. The gate must also be *statistically powered* (sequential test or larger stream) and must value solve-rate gains, not only cost. For the simulator, the any-saving gate with confirmation scaling (disc-gated) remains best.

## v11: absorption-capacity sweep, and a confound (grammar, 10 generations)

Behavioural + recent mining with 8 / 16 / 32 candidates tested per cycle (`fp-c16`, `fp-c32`; library cap 96).

| Arm | seeds | g8–9 vs base | share of oracle g0 … g9 | usage coverage g9 |
|---|---|---|---|---|
| amp4-rec-smooth-fp (8) | 5 | +0.222 [+0.190, +0.253] | 0.71 0.80 0.84 0.78 0.68 0.72 0.58 0.59 0.60 0.54 | 0.30 |
| fp-c16 | 3 | +0.263 [+0.224, +0.303] | 0.71 0.86 0.88 0.77 0.66 0.74 0.57 0.64 0.66 0.59 | 0.49 |
| fp-c32 | 3 | +0.279 [+0.239, +0.321] | 0.74 0.80 0.93 0.88 0.66 0.75 0.59 0.65 0.69 0.60 | 0.50 |
| cacg-r5 (full: + amortised discovery) | 5 | +0.211 [+0.180, +0.244] | 0.71 0.79 0.83 0.74 0.67 0.72 0.59 0.57 0.59 0.52 | 0.31 |

- *(Corrected in v14: with 5 seeds, 16 and 32 candidates give +0.225 and +0.228. The 3-seed dose–response below was seed noise.)* Early on, extra capacity can match the oracle library's coverage. fp-c32 reaches usage coverage **0.95–1.0 at g2–g3**, and share 0.93 at g2.
- **But coverage then collapses even with 32 candidates.** Admissions stall at 0 per cycle mid-run, there is little pruning, and training solve rates fall from 0.92 to ≈0.6.
- **The timing matches the prior growing to order 2.** Under the 4-cycle recency window, a bigram is fitted on very few solutions, which reproduces the v2 finding that growth on few solutions overfits.
- **The true-library control never grows** (oracle-library arms keep a unigram prior). So growth on a short window is a confound for the late decline, and possibly its cause. → v13: the same arms without growth.
- In iid the full cacg-r5 is again held back by its amortised gate (+0.037 vs disc-gated +0.126).

## v12–v13: integrated CAC-R and the growth check (10 generations, 5 seeds)

| World | Arm | g8–9 vs base | share of oracle (grammar) / solve (iid), g0 … g9 | overhead |
|---|---|---|---|---|
| grammar | fp-c16 (3 seeds) | +0.263 [+0.224, +0.303] | 0.71 0.86 0.88 0.77 0.66 0.74 0.57 0.64 0.66 0.59 | 4,607 |
| grammar | fp-c16-nogrow | +0.173 [+0.143, +0.203] | 0.72 0.71 0.76 0.74 0.61 0.72 0.54 0.50 0.53 0.48 | 4,996 |
| grammar | cacg-r6 (fp-c16 + disc-gated) | +0.217 [+0.187, +0.250] | 0.72 0.83 0.87 0.76 0.66 0.72 0.56 0.61 0.59 0.54 | 6,583 |
| iid | disc-gated | **+0.126 [+0.107, +0.145]** | 0.53 0.63 0.67 0.66 0.66 0.66 0.67 0.66 0.68 0.65 | 3,294 |
| iid | cacg-r6 | +0.022 [−0.003, +0.048] | 0.54 0.62 0.64 0.63 0.61 0.55 0.58 0.56 0.55 0.56 | 5,865 |

1. **Growth is not the cause of the late decline; it helps** (+0.263 with, +0.173 without). The v11 confound is resolved.
2. **In the structureless world the extrinsic channel undermines the intrinsic one.** cacg-r6 keeps discovery levels 3–4, yet gets +0.022 against +0.126 for discovery alone. Discovered rules prune only runs of primitives, and admitted library tokens are exempt macros. In iid the library holds chunks with no world structure, which add branching and reintroduce non-canonical forms through the macros. **The channels must be selected per domain.** That is the job of the structure half of CAC-G's domain gate (MDL compression of verified solutions): the library channel switches on only where it passes.
3. **The share of the oracle tracks usage coverage across every learned-library variant.** Coverage ≈ 0.75–0.8 gives a share of ≈ 0.88; coverage ≈ 0.5 gives ≈ 0.6.
   - Coverage decays because admissions lag arrivals.
   - The grammar is hierarchical: later concepts are built from earlier ones, so a missed parent makes its children longer and harder to reach (21% of new concepts never appear in wake solutions), and the lag compounds.

## Status after v2–v13

| Question | Answer in the simulator |
|---|---|
| Does as-specified CAC-G keep compounding? | No. It peaks at g1–g2; by g9 it is below base |
| What binds first? | Survivorship bias in compile (prior), then in mining (library) |
| Are reach floor + amplification + tracking sufficient when absorption is adequate? | **Yes.** True library: share flat at 0.87–0.93 over 10 generations |
| Does a learned absorber keep pace? | **Not yet.** Best: +0.279 (32 candidates), share ≈0.6 at g9 and declining. Capacity, recency and behavioural merging each help |
| Is intrinsic discovery non-decaying? | Yes. Rising share in grammar; best arm in iid |
| Do the channels combine additively? | No. Select per domain with the structure gate |
| Are the gates right? | The any-saving gate with confirmation scaling works. Fixed-% and amortised gates are underpowered at short horizons |
| Unstructured proxy | Error *type* matters; self-agreement ≠ verification |

**Open problem, with candidate mechanisms for v14+:** absorption that keeps pace with a hierarchical, growing world.
- **Anticipatory composition:** propose compositions of admitted entries as candidates *before* they are observed, which mirrors how the world builds concepts. Test them against the failed-task frontier.
- **Frontier-targeted wake:** spend amplification on *failed* tasks, where new structure is.
- **Absorption compute that scales with the measured arrival rate,** rather than a fixed per-cycle budget.

## v14: frontier-targeted amplification, a compute-matched control, and a correction (grammar, 10 generations, 5 seeds)

`-front`: wake at 1×, then *failed* training tasks re-solved at 16× budget. `-amp11`: every training task at 11× (control). Compute in task-budgets.

| Arm | wake compute | total overhead | g8–9 vs base | share of oracle g0 … g9 | usage coverage g9 |
|---|---|---|---|---|---|
| fp-c16 (4× uniform) | 1,323 | 4,653 | +0.225 [+0.194, +0.257] | 0.72 0.80 0.83 0.75 0.66 0.71 0.58 0.61 0.60 0.55 | 0.43 |
| fp-c32 (4× uniform) | 1,350 | 7,567 | +0.228 [+0.196, +0.260] | 0.75 0.78 0.88 0.79 0.65 0.73 0.57 0.61 0.60 0.55 | 0.42 |
| fp-c16-amp11 | 2,606 | 5,765 | +0.287 [+0.256, +0.318] | 0.85 0.76 0.88 0.78 0.70 0.78 0.64 0.67 0.67 0.64 | 0.47 |
| fp-c16-front | 3,578 | 6,677 | **+0.309 [+0.278, +0.341]** | 0.88 0.79 0.88 0.77 0.76 0.76 0.70 0.71 0.70 0.67 | 0.51 |
| fp-c32-front | 3,677 | 9,585 | +0.304 [+0.270, +0.339] | 0.89 0.80 0.89 0.78 0.72 0.78 0.67 0.71 0.71 0.64 | 0.50 |

1. **Correction to v11.** With all 5 seeds, 32 candidates per cycle equals 16 (+0.228 against +0.225). The 3-seed "capacity dose–response" (+0.222 → +0.263 → +0.279) was seed noise. **Candidate capacity is not the lever.**
2. **Amplification compute is the lever.** Wake compute 1.3k → 2.6k → 3.6k task-budgets gives +0.225 → +0.287 → +0.309, and the late share of the oracle rises 0.55 → 0.64 → 0.67.
3. **Targeting failed tasks adds nothing per unit of compute.** The targeted arm used 37% more wake compute than the uniform control. Extrapolating the uniform arm linearly to the same compute predicts ≈ +0.33, against the observed +0.309.
4. **The lag still grows.** Every arm's share falls from ≈0.85–0.89 to 0.64–0.67 by g9. More amplification slows the decline but does not stop it at these compute levels.
   - This is consistent with C1: the learner absorbs only what its amplifier reaches. In a hierarchical world the reach needed grows as the world deepens.
   - Unboundedness therefore requires amplification compute that *grows* with the world's depth, not a fixed multiple. This matches the report's "no ceiling fixed in advance while compute grows" (§6).

## v15–v17: anticipatory composition, recognition compounding, and twice the horizon

Full tables, controls and limits: `recognition_compounding.md`.

- **v15, anticipatory composition: falsified.** All its gain came from re-solving failed tasks within the cycle.
- **v16, recognition compounding: survives, 10 seeds.** A co-evolving, dream-trained, task-conditioned policy:
  - +0.068 [+0.046, +0.089] over amplification;
  - +0.086 [+0.068, +0.105] over a dream-volume control.
- **v17, 20 generations.** Its share of the strongest oracle shows no measurable decay: −0.0009 [−0.0068, +0.0050]
  per generation. Every earlier learner arm decayed.
- **v19, 40 generations, 123 concepts.** Stationary: −0.0007 [−0.0021, +0.0009] per generation. Carried by
  recognition, not vocabulary.
- **v18, iid world.** Task conditioning beats the previous best by +0.098; co-evolution ties there.
