# Literature sweep 2 (1 December 2026): making reach cheap, keeping novelty endless, making verifiers compound

**Coverage, stated plainly.** 18 web searches returned about 170 snippets, covering about 45 distinct primary works. Three papers were read in full: Song et al. "Mind the Gap", Searchformer, and Hughes et al. on open-endedness. Like sweep 1, this is far short of a 2,000-paper census.

For a real one, run `research/literature_crawler.py` on a machine that can reach api.openalex.org. The cloud workspace cannot. It runs about 70 queries across 8 topics and yields several thousand unique papers, triaged by keyword against conditions C1–C5.

## The 14 principles, in one line each

1. Without new information, self-improvement saturates in 2–3 rounds at every model size (Song et al.).
2. Self-verification only works above a scale threshold; 0.5B–7B models show non-positive gaps (Song et al.).
3. Test-time compute substitutes for parameters only inside the reach frontier (Snell et al.).
4. Breadth sampling follows a power law in k. That makes it cheap reach for shallow structure and the wrong tool for deep structure (Brown et al.; Schaeffer et al.).
5. Learned, on-policy search policies shrink the effective branching factor (CrossBeam, LambdaBeam).
6. Search can be self-distilled to run shorter than its teacher. Searchformer solves 93.7% of Sokoban optimally, with traces about 27% shorter than A*.
7. Adaptive subgoals change the depth-cost slope: AdaSubS 96% vs kSubS 90.7%, and generalises to twice the training depth; decomposition provers reach 89–99% on miniF2F.
8. Test-time training is temporary absorption. ARC 5% → 29% for a 1B model; it can hurt on domains the model already knows.
9. Discovery loops with exact evaluators work (AlphaEvolve), but their gains are per-problem rather than compounding.
10. Open-endedness means novel *and* learnable to an observer (Hughes et al.). Both can be computed with Medha's sealed models.
11. Verification is a learnable skill. Generative verifiers lift Best-of-N 5% → 45%. Prover–verifier games show a legibility tax, and sneaky provers harden verifiers.
12. Loss of plasticity in long continual runs is real and cheap to prevent: continual backprop, L2-to-init, shrink-and-perturb (Dohare et al.).
13. Replay is an expensive absorber; isolating parameters is cheaper. This agrees with our Lead 2 falsification and supports CPS.
14. A loop compounds only if returns on its own research exceed 1. Measured software returns sit near 1, so β < 0 on new domains is the number to watch.

## Leads, and what happened

| # | Lead | Targets | Status |
|---|---|---|---|
| 1 | Self-distilled search policy (Searchformer / CrossBeam style) | C1, C4 | **Implemented and tested: supported (modestly)** |
| 2 | Library abstractions as certified adaptive subgoal generators | C1 | **Implemented and tested: falsified** (weak probe; see below) |
| 3 | Verifier construction as a compounding, adversarially audited artifact | C5 | Next, after Lead 2 |
| 4 | Search depth allocated by predicted learning progress | C4 | Open |
| 5 | Observer-relative novelty gate (novel + learnable) on generated task streams | C4 arrival | Open |
| 6 | Plasticity maintenance in the compile step | C2, C3 | **Telemetry implemented** (`stable_rank`, `dormant_fraction`); act only if loss is measured |
| – | Measure the generation–verification gap before trusting self-verification | C5 | **Implemented** (`verification/gap.py`) |

### Lead 1 result

`research/reach_experiment.py`, using `medha/compounding/policy_search.py`:
- **World:** the same growing hierarchical world as the absorption experiment, 10 seeds, 12 generations.
- **Wake search:** up to depth 4, under a hard per-task budget of symbol applications.
- **Policy:** a bigram over symbols, refit each generation on the certified programs.

| Arm | Late share of the oracle (last 4 generations) | Total evals | Slope of log(evals to solve) vs program length |
|---|---|---|---|
| uniform, budget 150 | 0.643 | 28k | 1.63 |
| **policy, budget 150** | **0.733** | 24k | **0.92** |
| uniform, budget 600 | 0.733 | 70k | 1.51 |
| **policy, budget 600** | **0.827** | 55k | **1.11** |
| unlimited uniform (amp2 reference, 3 seeds) | 0.875 | 504k | 2.22 |

**Policy minus uniform** (paired bootstrap 95% CI):
- budget 150: +0.089 [−0.032, +0.205];
- budget 600: +0.093 [+0.002, +0.184].

**Verdict.** Not falsified. The pre-registered criteria were "policy ≤ uniform at both budgets" or "depth-slope reduction < 10%". The slope fell 27–44%. At budget 600 the policy reaches 95% of unlimited search's late share with about 9× less compute.

**Caveats.**
- The margin is thin: the budget-600 CI barely excludes 0, and the budget-150 CI includes it.
- It is a toy world.
- The policy is a bigram, the weakest learnable policy. A neural policy, trained in the compile step as a LoRA head on wake traces, is the real test (Rung 1).
- Next in code: give `CACRun` wake search a policy prior built from the ledger, then run Lead 2 (subgoals) in the same world.

### Lead 2 result

`research/subgoal_experiment.py`, using `SubgoalSearch`:
- **Training:** 12 generations, with the Lead 1 policy.
- **Probe:** in-distribution tasks (1–2 concepts) and tasks twice as deep (3–4 concepts), at equal per-task budgets, 10 seeds.

| Budget | Uniform (deep) | Policy (deep) | Subgoal (deep) | Subgoal − policy, deep (95% CI) |
|---|---|---|---|---|
| 600 | 0.762 | **0.802** | 0.758 | −0.045 [−0.102, −0.005] |
| 2400 | 0.790 | **0.823** | 0.812 | −0.010 [−0.028, +0.005] |

**Verdict: falsified as pre-registered.** Subgoals do not beat the policy on deep tasks.

**Caveat on the probe.** Even uniform search keeps about 90% of its in-distribution rate at twice the depth, because the mined library already turns deep tasks into short symbol sequences. The probe never forced the regime that subgoals are for: depth beyond what the library compresses. A fair retest needs worlds where new structure outruns the library, for example concepts deeper than any mined macro.
