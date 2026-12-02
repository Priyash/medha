# The absorption threshold (2 December 2026, v20–v25)

Continues `recognition_compounding.md` (v15–v19). There, a co-evolving recognition policy made the learner's share of
the strongest oracle stationary, but with a caveat: tasks were bounded at 8 steps, and recognition, not vocabulary,
carried it. This note tests that caveat in a world whose tasks lengthen without bound. It finds the condition under
which vocabulary has to carry compounding, and measures how far each absorption mechanism is from meeting it.

All runs: `research/cac_scale_sim.py`, 10 generations unless stated, `--n-sealed 40`, paired per-task CIs over the
last two generations (`research/compare_cac_sim.py --vs`). Every new mechanism was checked to reproduce the stored
`fp-c16-tcself-ps` run exactly (sealed results and ledger) when switched off.

## 1. v20: diverse wake solutions (the segmentation fix), falsified

**Design.** After the first verified wake solution, keep searching for up to 3 more distinct base programs, within
`div_mult` × the first solution's units, charged to wake. A verified solution is a leaf. Mining counts each task's
union of chunks; the prior fit sees only the first solution.

**Result (10 seeds, against `fp-c16-tcself-ps`):**
- `-dv` (2×): −0.007 [−0.023, +0.010]. Coverage at g9 *falls* from 0.35 to 0.28. Total compute +5%.
- `-dv4` (4×): −0.011 [−0.027, +0.005]. Coverage 0.23.
- `-dvr` (extras may only reinforce behavioural groups the main solutions already formed, once per task per
  function): −0.018 [−0.035, −0.002].

**Mechanism.** On 50 extras drawn from a fresh solver, 47 had the same length as the first solution. They are
commutations and arithmetic re-splits (`add(5) add(1)` → `add(3) add(3)` → `add(4) add(2)`), not refactorings through
a concept. Each one adds boundary-crossing chunk groups that crowd true concepts out of the candidate list. More
samples from the same search do not change how the search factors a task.

## 2. v21: the noisy verifier (unstructured-domain proxy)

Near-miss noise: on a failed task, the learning-time verifier accepts the first program that fits the 4 examples
but fails the hidden tests; 10% of failed tasks are traps (a fixed wrong program). Sealed evaluation stays exact.
False accepts in wake: 4.7–5.5%.

| comparison (10 seeds) | paired difference |
|---|---|
| `fp-c16-tcself-nm` − `fp-c16-nm` (recognition under noise) | **+0.100 [+0.079, +0.121]** (clean: +0.126) |
| `fp-c16-tcself-ps-nm` − `fp-c16-nm` | +0.083 [+0.063, +0.104] |
| `fp-c16-nm` − `fp-c16` | **+0.048 [+0.031, +0.063]** (coverage 0.43 → 0.51) |
| `fp-c16-tcself-nm` − `fp-c16-tcself` | +0.022 [+0.006, +0.038] |
| `fp-c16-tcself-ps-nm` − `fp-c16-tcself-ps` | −0.010 [−0.026, +0.005] |

Recognition compounding survives the noisy verifier. Noise *helping* the plain learner is new (in v5's `best-nm`
setup it cost about 0.06). Two candidate mechanisms: near misses are useful mining material from the frontier, or
noisy gates admit more. v24 separates them (§7).

## 3. v22: the deep world, where tasks lengthen without bound

`GrammarWorld(p_existing=0.75, len_every=4)`: the concept length cap grows by one every 4 concepts, and the task and
solver length bound is the longest available concept + 4. The task cap goes from 8 to 14 by cycle 29 (22 by cycle
59); median task length from 4–6 to 9. Base-step mining caps a new token at 4 steps, so `hier_mine` also proposes
2–4-token chunks of each solution's parse under the current library (macros of macros).

Results (5 seeds; share of `oracle-tcself`, the true library with the same co-evolving policy):

| arm | late vs base | share g0 … g9 | coverage g9 | overhead (task-budgets) |
|---|---|---|---|---|
| `fp-c16` | +0.297 | 0.58 0.81 0.71 0.73 0.65 0.56 0.58 0.60 0.56 0.50 | 0.20 | 4,738 |
| `fp-c16-tcself-ps` | +0.460 | 0.89 0.88 0.84 0.81 0.80 0.69 0.68 0.78 0.75 0.71 | 0.13 | 7,006 |
| `fp-c16-tcself-ps-hm` | +0.417 | 0.87 0.87 0.83 0.81 0.81 0.71 0.73 0.77 0.68 0.68 | 0.17 | 7,014 |
| `oracle-tcself` | +0.676 | 1.00 … | 1.00 | 3,868 |

The no-learning base collapses (0.20 → 0.12) as tasks lengthen; even the oracle declines (0.94 → 0.80). Every
learner's share of the oracle falls, so the v19 stationarity does not survive lengthening tasks. Hierarchical mining
alone builds macros of 5–9 steps but costs −0.043 [−0.063, −0.021] against `-ps`: it adds candidates the
pre-screen then rejects (§4).

## 4. Where absorption breaks: the funnel

`research/diag_absorption_funnel.py` follows every arriving concept for 4 cycles and records the furthest stage a
behaviourally equivalent chunk reached.

| arm (world) | covered on arrival | never a candidate | pre-screen reject | gate reject | admitted |
|---|---|---|---|---|---|
| `fp-c16` (grammar) | 9% | 28% | — | 17% | **46%** |
| `fp-c16-tcself` (grammar) | 8% | 29% | — | 30% | 33% |
| `fp-c16-tcself-ps` (grammar) | 7% | 18% | 33% | 10% | 32% |
| `fp-c16-tcself-ps` (deep) | 7% | **54%** | 22% | 5% | 12% |
| `fp-c16-tcself-ps-hm` (deep) | 9% | 25% | **44%** | 9% | 13% |

- Hierarchical mining halves "never a candidate" in the deep world. The loss moves to the pre-screen.
- **97% of rejections of true concepts are "pre-screen, used = 0"** (deep `-hm`: 886 of 912; grammar `-ps`: 1,572
  of 1,644). The pre-screen asks whether the solver used the token on 4 random validation tasks. A concept is in a
  minority of random tasks, so the test mostly measures whether a relevant task happened to be sampled. Mining has
  already measured usage over ~96 recent solutions; the gate discards that evidence.
- **The usage gate is not precise either.** Of admitted tokens, only 42–57% are true concepts (fingerprint-equal to
  one), 8–28% are pieces of one, and 29–42% are neither.

## 5. The absorption threshold

A concept made of k parts, each an existing concept with probability r and otherwise a primitive, has, in the
learner's own tokens, length τ = 1 if absorbed and the sum of its parts' τ otherwise. If each concept is absorbed
with probability p, then E[τ] at composition depth d grows like (k r (1 − p))^d. So:

> **Token depth stays bounded as the world deepens iff p > 1 − 1/(k r).**

Search cost is exponential in τ, so below the threshold reach falls behind any fixed budget, and above it the cost
of a new concept stays bounded however deep the world gets. For k = 2: the deep world (r = 0.75) needs p > 1/3; the
grammar world (r = 0.6) needs p > 1/6. Recognition shortens search at a given τ; only absorption keeps τ bounded.

Measured (`research/diag_token_depth.py`: p = covered within 4 cycles of arrival; τ = fewest library tokens for the
concepts that arrived in the last 4 cycles):

| arm (world) | p | τ g0 → g9 | base length g0 → g9 |
|---|---|---|---|
| oracle-tcself (deep) | 1.00 | 1.00 → 1.00 | 3.1 → 6.7 |
| `fp-c16-tcself-ps` (deep) | 0.20 | 1.70 → 2.60 (peak 3.04) | 3.1 → 6.8 |
| `fp-c16-tcself-ps-hm` (deep) | 0.22 | 1.73 → 2.52 (peak 3.25) | 3.1 → 6.8 |
| base (deep) | 0 | 3.13 → 6.70 | 3.1 → 6.7 |
| `fp-c16` (grammar) | 0.56 | 1.47 → 1.90 | 3.0 → 3.2 |
| `fp-c16-tcself-ps` (grammar) | 0.39 | 1.85 → 2.06 | 3.0 → 3.2 |

Every learner is below threshold in the deep world, and token depth climbs with it; in the grammar world all are
above it. This is the precise form of v19's caveat: recognition kept pace there because the world's concepts stopped
lengthening, not because absorption kept up.

## 5a. Why it is not unbounded: absorption depends on token depth, so the threshold is unstable

Measured on the 20-generation deep runs (§6a) and the traced run (`trace-mdls`). Analysis inline in the session; the
helpers are in `diag_segmentation_trace.py`.

1. **Reach is set by token length, not base length.** Wake solve rate by the task's length in the learner's own
   tokens: 1: 0.99, 2: 0.93, 3: 0.66, 4: 0.48, 5: 0.50, 6: 0.32, 7: 0.23. By base length it barely moves
   (2 steps: 0.99 … 14 steps: 0.50). The fixed per-task budget is a horizon of about 3–4 tokens.
2. **So absorption falls with a concept's token depth on arrival.**

   | arm | τ = 2 | τ = 3 | τ = 4 | τ ≥ 5 |
   |---|---|---|---|---|
   | `mdls` | 0.46 | 0.32 | 0.14 | 0.00 |
   | `-ps-cap24` | 0.16 | 0.06 | 0.04 | 0.02 |

   A concept is learnable only from tasks the learner can already solve. A missed part raises τ for every
   descendant, which lowers their absorption, which raises τ further. This is positive feedback: the §5 threshold
   is an unstable equilibrium, not a dial.
3. **Exposure falls with length.** Wake tasks containing a new concept in its first 4 cycles (of 96), by length:
   2–3: 27.8, 4–5: 24.6, 6–7: 15.7, 8–9: 13.8, 10–11: 6.6, 12–13: 5.6. This is a world property (long concepts fit
   only beside short partners). It shifts the whole curve down as concepts lengthen.
4. **Mean field.** Parts are concepts with probability r = 0.75, each known with probability q (coverage). Take
   τ = 2 + the number of unknown parts, with the measured curve, and solve q = p(q):
   - `mdls`: predicted **p\* = 0.303** (measured late-window p = 0.29);
   - `-ps-cap24`: predicted **p\* = 0.059** (measured 0.02–0.07).

   The steady state is just below 1/3. **The whole `mdls` curve would need to rise by only ×1.08** to cross it. If
   absorption did not depend on τ (flat 0.46), p\* = 0.46.

**The blocker, precisely.** A learner that learns only from its own solved tasks, at a fixed search budget per
task, has an absorption probability that decreases with token depth. That makes the threshold unstable.
- MDL with the stratified gate raised the curve about 3× (p\* 0.06 → 0.30), but not past the critical point, so the
  collapse is slower, not absent.
- The exposure decline means a fixed uplift buys only a fixed number of generations.
- Durable unboundedness needs absorption that does not fall with token depth or length. That means decoupling
  learning from solving the whole task:
  - learning from failed tasks by decomposition at intermediate states;
  - budget that targets the frontier (τ ≈ 3–4), where the curve drops;
  - segmentation that recovers concepts from re-expressed solutions (equational normal forms), which raises p at
    τ = 2.

This is a property of the learning loop, not a provable limit. The measured gap to criticality is 8%.

## 6. v25–v26: MDL lexicon selection and a stratified gate

**MDL selection** (`mdl_select`). The pool is the top 64 behavioural groups from (hierarchical) mining. Greedily add
the group that most shortens the solution corpus, measured as tokens in its cheapest parse, plus the tokens to
spell the new entry, plus one. A pattern matches every surface form with its fingerprint, and selection stops when
nothing compresses. On a toy corpus it picks the three true words and one frequent phrase. It rejects the fragments
and straddling decoys that frequency × length ranked above a true word. Up to 16 picks per cycle replace the
48-candidate pre-screen, which is why admission compute falls.

**Three gates for the MDL picks:**
- `-mdlu`: the old usage gate (used on validation, and better);
- `-mdl`: no harm only (validation solves do not drop, cost within 5%);
- `-mdls`: **stratified (importance-sampled) gate.** Up to 3 recent wake tasks whose verified solution contains one
  of the candidate's forms (its evidence) are re-solved with and without it, giving Δ_rel. p_rel is the share of
  corpus programs containing a form. The dilution Δ_val is the validation cost change per task. Admit if
  validation solves do not drop and p_rel·Δ_rel + (1 − p_rel)·Δ_val < 0, or if it solves an evidence task the
  current library cannot.

  The usage gate asks whether a random sample happened to contain a relevant task. The stratified gate measures the
  token where it is relevant, and weights that by how often it is.

**Deep world** (5 seeds, 10 generations; τ and p from `diag_token_depth.py`):

| arm | p | τ g0 → g9 | coverage | vs `-ps` | overhead |
|---|---|---|---|---|---|
| `tcself-ps` | 0.21 | 1.69 → 2.73 (rising) | 0.13 | — | 7,006 |
| `tcself-ps-hm` | 0.21 | 1.67 → 2.65 (rising) | 0.17 | −0.043 [−0.063, −0.021] | 7,014 |
| `tcself-mdlu` | 0.34 | 2.05 → 2.40 (rising slowly) | 0.33 | −0.030 [−0.052, −0.008] | 5,439 |
| `tcself-mdl` | 0.64 | 1.89 → 1.80 (flat) | 0.44 | −0.064 [−0.088, −0.042] | 5,507 |
| **`tcself-mdls`** | **0.56** | **1.89 → 1.97 (flat)** | **0.44** | **−0.003 [−0.025, +0.021]** | **5,570** |
| `fp-c16` | 0.29 | 2.18 → 2.45 | 0.20 | (ref) | 4,738 |
| **`fp-c16-mdl`** | **0.64** | **2.47 → 2.00 (falling)** | 0.43 | **+0.068 [+0.043, +0.092] vs `fp-c16`** | **1,947** |

On 2 seeds, MDL picks admitted through the usage gate cut junk from 32% to 14%. Through the 5% no-harm gate they
doubled the library at the old precision (40% true concepts), and the branching cost ate the gain.

**Grammar world** (10 seeds): `tcself-mdls` against `tcself` **+0.024 [+0.008, +0.041]**; against `-ps` +0.009
[−0.007, +0.025]; overhead 5,514 against 6,744 (−18%). p 0.71 (`tcself` 0.40). 60% of arriving concepts admitted
(32%). Gate rejections of true concepts fall from 30% to 7%. τ is flat at 1.5–1.8.

**Reading.**
- The threshold's prediction holds in both worlds: every arm above p = 1 − 1/(kr) keeps τ flat while base length
  doubles, and every arm below it shows τ climbing.
- The stratified gate is the first absorption mechanism to clear the threshold without a cost: more absorption, the
  best solve rate in both worlds, and about 20% less compute.
- For the plain learner the gain is large and immediate (+0.068 at 41% of the compute).
- For the recognition learner the 10-generation gain in the deep world is a tie. At this horizon the τ gap is only
  ~0.8 tokens, which recognition bridges. Below threshold τ grows geometrically and above it τ stays flat, so the
  theory predicts the gap widens with horizon. §6a tests that.

## 6a. v27: 20 generations in the deep world (5 seeds; `results/cac_scale_sim_v27_deep_g20`)

The comparison carries the class cap (§8), because `-ps` without it degrades at 20 generations.

| | `-ps-cap24` | `mdls` | `mdls-cap24` | oracle-tcself |
|---|---|---|---|---|
| paired vs `-ps-cap24`, last 2 generations | — | **+0.071 [+0.048, +0.093]** | **+0.061 [+0.037, +0.084]** | |
| share, 5-generation blocks | 0.84 0.72 0.58 0.47 | 0.84 0.73 0.65 0.58 | 0.84 0.72 0.63 0.58 | 1 |
| share slope g5–g19 | −0.023 [−0.031, −0.017] | −0.016 [−0.025, −0.008] | −0.015 [−0.022, −0.008] | |
| coverage g18–19 | 0.06 | 0.32 | 0.30 | 1.00 |
| total compute (task-budgets) | 17,919 | 14,128 (−21%) | **12,734 (−29%)** | 11,385 |
| compute per generation, g5–9 → g15–19 | 5.0 → 6.7 M (×1.34) | 4.0 → 5.1 M (×1.28) | **3.8 → 4.1 M (×1.08)** | 2.8 → 4.9 M |
| p by arrival window (g0–4, 5–9, 10–14, 15–19) | 0.30 0.07 0.07 0.02 | 0.64 0.45 0.37 **0.29** | 0.66 0.49 0.28 0.29 | 1 |
| τ g9 → g19 (base length 6.7 → 11.0) | 2.73 → 4.55 | 1.97 → 2.83 | 1.90 → 2.92 | 1 |

**Reading.**
- The prediction holds: a 10-generation tie becomes +0.07 at 20 generations. Below threshold, `-ps`'s absorption
  collapses to zero and its token depth explodes.
- With the cap, compute per generation is nearly flat (×1.08). Together with the stratified gate's cheap admission,
  this closes the bounded-compute question (§8).
- **It is not unbounded.** Absorption decays as concepts lengthen, and crosses below 1/3 in the last window.
  Exactly then τ starts rising (1.97 → 2.83), and the share keeps falling, a third more slowly than `-ps`. The
  method moves the onset of supercriticality back by about 10 generations; it does not remove it.
- Why p decays (`diag_segmentation_trace.py` on a traced run, `trace-mdls`, seeds 0–1). For the 29 late concepts
  (length 9.6) that never became candidates:
  - 8 never appeared in a wake task (the world rarely shows them; this understates late p);
  - 4 appeared but were never solved;
  - 10 were solved but no solution contained an equivalent span;
  - 4 had exactly one span;
  - 3 had two or more spans and were still not picked.

  Their tasks are solved 26% of the time (58% for concepts that did become candidates), because their parts are
  missing (τ at arrival 3.8 against 2.2): the branching chain. Only 16% of their solutions contain an equivalent
  span: segmentation. Inspected extras (§1) suggest the re-factorings are arithmetic and filter re-expressions
  (`add(5) add(1)` ≡ `add(3) add(3)`; `keep_gt(0) add(2) keep_gt(6)` ≡ `add(2) keep_gt(6)`), not commutations.
- **The remaining 20-generation arms (v27b).**
  - `mdls` against plain `tcself` (the 20-generation grammar-world champion): **+0.058 [+0.034, +0.082]**;
    `mdls-cap24`: +0.048 [+0.025, +0.071].
  - Plain `tcself` collapses in the deep world: p by window 0.30, 0.09, 0.05, 0.07; τ 2.0 → 4.7; total compute 18,078.
  - Without recognition, `fp-c16-mdl` against `fp-c16`: +0.022 [−0.002, +0.047] (+0.068 at 10 generations), at 44% of
    the compute (5,870 against 13,383). Its p falls below threshold sooner (0.70, 0.51, 0.23, 0.20): with a steeper
    solve-versus-τ curve, the feedback of §5a bites earlier.
- **v30, MDL over the commutation closure** (`-mdlsc`: each corpus entry is the set of programs reachable by
  swapping commuting adjacent steps, scored by its best variant; pool 128). Falsified: −0.032 [−0.061, −0.004] vs
  `mdls` (3 seeds); p unchanged (0.53 vs 0.56); mining compute ×10. Commutation is not the main form of
  re-factoring.

## 7. v24: near-miss mining with an exact verifier

Arms `fp-c16-nmm`, `fp-c16-nma`, `fp-c16-tcself-ps-nmm`, `fp-c16-tcself-ps-nma` (near misses of failed wake tasks
feed mining only, or mining and the prior fit; every gate and sealed evaluation exact). Paused after 2 of 40 jobs to
give the cores to v25–v27; resume with `--skip-existing`.

**v28, the stratified gate under the noisy verifier** (`fp-c16-tcself-mdls-nm`, grammar, 10 seeds):
- −0.006 [−0.021, +0.008] against clean `mdls`, with coverage kept at 0.48;
- ties `tcself-nm` (−0.005);
- against `-ps-nm`: +0.013 [−0.004, +0.029].

The evidence tasks include false accepts, but the importance-sampled estimate is not visibly hurt.

## 8. v23: bounded policy capacity over 20 generations (grammar, 5 seeds, `results/cac_scale_sim_v17_g20`)

- `StepPolicy.reclass` keeps classes for at most 24 library tokens (the most used under the prior; ties to the
  newest), warm-starting kept columns. Dream labels of unclassed tokens fall back to the first step.
- **Correction:** over 20 generations `-ps` turns harmful against plain `tcself`: −0.042 [−0.067, −0.015]
  (+0.020 at 10 generations). Its policy classes grow without bound (68 by g18).
- `-ps-cap24` against `-ps`: **+0.038 [+0.014, +0.062]**; against `tcself`: −0.003 [−0.030, +0.024]. Classes hold
  at 47.
- Compute per generation still rose 1.15× from g5–9 to g15–19, mostly admission. Policy training fell 13%. In the
  deep world, `mdls-cap24` reaches ×1.08 (§6a): cheap admission was the missing half.

## 9. Status and next

**What survives today:**
- the absorption threshold, as a theory with a measured, predictive diagnostic;
- MDL lexicon selection + the stratified gate, which clears the threshold where the old gate could not. It gives
  the best solve rate in both worlds, about 20–30% less compute, nearly flat compute per generation with the cap,
  and it is robust to the noisy verifier.

**What it is not:** unbounded. In the deep world, p decays below 1/3 after about 15 generations as concepts lengthen.

**Next, in order:**
1. **Library learning modulo a learned equational theory.** Rewrite solutions into normal form under equalities
   discovered on probes (the `Discovery` module already finds equivalent programs up to length 4), e-graph style,
   and run MDL over the normal forms. Target: the 16% span rate for long concepts.
2. **Break the branching chain.** When a task containing a recently popular unknown is failed, re-attempt it with
   the MDL picks that were rejected (their spans exist but are unsolved). This is frontier re-solving, but with
   candidates chosen by evidence rather than random compositions (v15's failure).
3. A p-tracking controller. Since p must stay above 1 − 1/(kr), measure p online (the learner can estimate it:
   the share of new recurring groups it absorbs) and spend admission and wake compute to hold it above threshold.
4. Resume v24 (near-miss mining); port the stratified gate and MDL selection to `medha/compounding`.

## Files

- `research/cac_scale_sim.py`: `diverse`/`div_mult`/`div_reinforce`, `nm_mine`, `hier_mine`, `tc_cap`
  (`StepPolicy.reclass`), `mdl` (`mdl_select`), the `deep` world (`GrammarWorld(len_every=…)`, `task_len`).
- `research/compare_cac_sim.py`: `--world NAME` now combines with `--vs`, `--oracle` and `--trend`.
- `research/diag_absorption_funnel.py`, `research/diag_token_depth.py`.
- Results: `results/cac_scale_sim_v8` (grammar, 10 generations), `results/cac_scale_sim_v22_deep`,
  `results/cac_scale_sim_v17_g20` (20 generations); logs `results/cac_scale_sim_v2[0-5]*.log`.
