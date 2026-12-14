# Recognition compounding: the lever that changes reach (1 December 2026, v15–v17)

**Where this starts.** v14 ended with "amplification compute is the lever; the lag still grows". `main`'s
UnboundednessMeter work ended with "the binding constraint is C2: reach cost grows with the depth of the world's
structure", and listed one untested candidate: *a policy conditioned on the task's examples, not only on the
previous symbol*. This note tests that candidate and its rivals. Scripts and data are listed at the end.

## 1. Why the remaining lever had to be task-conditioning

**Discovery cost per concept.** Every search prior tested so far is p(next token | previous tokens): it never looks
at the task. Take a new concept c = a + b over absorbed parts. Best-first search under such a prior pays about
1/p(a)·1/p(b | a) evaluations to find it. A Markov prior has no evidence for the novel pair (a, b), so b gets only
smoothing mass. The cost is therefore about exp(H), where H is the entropy of the world's choice of parts given what
the learner knows. When parts are drawn from all of history, H grows like log(pool): the cost grows with the world.
More compute only buys time.

**What can beat it.** Only information that is not in the prior can, and the task's own examples are such
information.

**The diagnostic** (`research/diag_composition_entropy.py`). How well can any proposal ranking anticipate the next
concept? The test assumes perfect absorption so far, so the library is the world's first k concepts, over 5 seeds
and concepts 3–32. The pool of candidate pairs is about 650 after fingerprint deduplication.

| World's concept formation | Ranking | Next concept in a screen of 48 | In 200 | Median rank / pool |
|---|---|---|---|---|
| uniform over history (GrammarWorld) | random | 0.06 | 0.38 | 0.46 |
| uniform | usage (what a unigram learner can know) | 0.14 | 0.46 | 0.32 |
| uniform | **Bayes-optimal** (true genesis distribution) | **0.22** | 0.54 | 0.31 |
| recency-biased (weight 1/(r+1)^2) | usage | 0.53 | 0.69 | 0.06 |
| recency-biased | Bayes-optimal | 0.56 | 0.73 | 0.05 |

**Reading:** anticipation can work only where concept formation is itself predictable. In a uniform-genesis world
even the optimal ranking finds the next concept in a 48-wide screen 22% of the time.

## 2. v15: anticipatory composition, falsified as an absorption mechanism

**Mechanism.** Each cycle, propose A+B over primitives and library entries (length ≤ 4, fingerprint-deduplicated),
ranked by prior mass. Screen the top 48 at once on the tasks the wake just failed, at the wake's own budget. Promote
the compositions the screen used to the front of the admission queue. Admission is unchanged and compute-matched.

**Review fixes before running.**
- The screen used 1× budget on tasks that had already failed at 4×; it now uses the wake budget.
- With an unfitted prior every composition tied, and the tie broke lexicographically toward primitive 0; it now
  breaks at random.
- A stale-`res` re-add bug in the admission loop is fixed. It is behaviour-neutral for every past run: no baseline
  ever reached the library cap.
- A control arm was added: `-noadd` promotes compositions but discards the screen's solutions.

**Results** (grammar, 10 generations, 5 seeds; compute in task-budgets).

| Arm | Overhead | Late vs base | Paired vs its parent (last 2 generations) | Compositions admitted per cycle |
|---|---|---|---|---|
| fp-c16-comp | 5,205 | +0.281 | **+0.056 [+0.035, +0.077]** vs fp-c16 | 0.11 |
| fp-c16-comp-noadd | 5,716 | +0.223 | **−0.003 [−0.018, +0.013]** vs fp-c16 | 0.09 |
| fp-c16-amp11-comp | 7,131 | +0.329 | +0.043 [+0.019, +0.066] vs fp-c16-amp11 | 0.09 |

comp − noadd = +0.058 [+0.036, +0.082].

**Verdict: falsified as an absorption mechanism.**
- The whole gain comes from the screen re-solving failed tasks, which is amplification.
- Promoted compositions are almost never admitted, and without the re-solved solutions the arm ties its parent.
  This matches §1.

**Side lead.** The re-solve uses a prior refit on the current cycle's solutions. It buys +0.056 for +552
task-budgets, about twice the late gain per unit compute of uniform amplification (+0.062 for +1,112): a
within-cycle refit re-solve. Untested beyond this.

## 3. The world matters: `main`'s world can plateau while learning stops

**Setup.** `research/genesis_entropy_run.py` reproduces `research/unboundedness_run.py` exactly (same RNG stream;
checked bit-for-bit on scores and bits) and adds three things:
- reuse regimes for parts and old task elements: default, a bounded working set, and power-law in age;
- a steady-growth option: exactly 2 concepts per generation, retrying compositions the length cap rejects;
- a discovery-cost probe.

**Findings** (20 seeds; window-30 policy; fixed compute).
- **The default world partly stops growing.** It adds about 29 concepts in 30 generations and only 58 in 100,
  because the length cap of 8 rejects deep compositions. Over 60 generations the window-30 learner reproduces
  `main`'s blocks through generation 30, then plateaus at about 0.85. Late − early is −0.033 [−0.107, +0.037]. The
  "horizon" is partly a world that stops presenting new structure.
- **Steady growth to a pool of 128.** The share drops once (0.836 → 0.735) and then stays flat at about 0.75 for 50
  generations. But the learner's vocabulary stalls at about 30. Verified bits per generation dry up (78.6 → 14.5;
  C1 exponent −0.66). Only 3% of new concepts have both parents absorbed by the late generations.
- **Why both can hold.** Compositions of these 8 list primitives often collapse behaviourally (rev∘rev, neg∘neg,
  sort after a permutation). A depth-2 sealed search then solves tasks without the structure being absorbed. The
  share can stay flat while learning stops; the meter's C1 catches it.
- **The regime manipulation is inconclusive.** Every steady regime shows an early drop and then a plateau of about
  0.6–0.78, and every late − early CI includes 0. A power-law recency activation prior raises verified information
  per cycle (C1 exponent −0.45 → −0.25 bounded, −0.10 → +0.10 power) without moving the share. It is worse than
  the Laplace bigram in the default world, as a matched-prior argument predicts: in a uniform-reuse world the
  matched prior is near-uniform, and window-30 Laplace is near-uniform (escape mass about 0.75).

**So the decisive tests run in `cac_scale_sim`.** It has 23 primitives, informative tasks, coverage measured by
behavioural fingerprint, and compute-matched baselines.

**Where its learned absorber loses** (fp-c16, 5 seeds; each new concept followed for 4 cycles after it arrives):

| Outcome | Share |
|---|---|
| admitted (lag 0–3 cycles) | 50% |
| mined but rejected by the gate (47 of 62 rejections: not used on validation) | 16% |
| **never mined: not solved often enough** | **34%** |

Reach is the largest single loss.

## 4. The dream-trained task-conditioned policy

**The model.** p(next step | current outputs, goal outputs) is a multinomial logistic model over the 23 primitive
steps, on 57 binary state–goal relations: length relations, order, multiset and subsequence relations, parity,
thresholds, and exact one-step detectors. It is trained **only on dreams**: random programs executed on random
inputs, exact by construction, with no world data.

**In search** it adds β·(log q(s) − log p(s | state, goal)) to each child's cost, where s is the child's first step
and q is the dream marginal. Evaluating the model is charged 23 units per expansion, as much as executing every
primitive child. That is a pessimistic charge.

**Offline information** (`research/diag_task_conditioning.py`; 2,626 hidden steps of fresh GrammarWorld tasks).

| Policy | Nats per step |
|---|---|
| uniform | 3.14 |
| dream marginal | 3.12 |
| task-conditioned | **2.28** |

- The true next step ranks first 32% of the time and is in the top 5 66% of the time (median rank 2 of 23).
- By steps to go: 0.6 nats on the last step (nearly exact), 2.2–2.9 nats on earlier steps.
- 4× more dreams barely help, so the model is not data-limited.

**Reach inside the actual Solver** (`research/reach_task_conditioning.py`; 240 tasks, mean hidden length 5.6, no
library).

| Solver (budget) | Solve | Mean cost | Hidden length 6 / 7 / 8 |
|---|---|---|---|
| plain 1× | 0.192 | 5,149 | 0.07 / 0.03 / 0.05 |
| plain 4× | 0.292 | 18,540 | 0.19 / 0.03 / 0.07 |
| plain 16× | 0.421 | 64,055 | 0.31 / 0.09 / 0.15 |
| task-conditioned 1×, model charged 2 units | 0.575 | 3,119 | 0.44 / 0.28 / 0.23 |
| **task-conditioned 1×, model charged 23 units** | **0.388** | 4,264 | |
| task-conditioned 4×, model charged 23 units | 0.496 | 13,963 | |

Even with the pessimistic charge, the policy at 1× is worth about 11× plain compute (log-interpolated), and at 4×
it beats plain 16×. The gain grows with program depth.

## 5. v16: the policy inside the CAC loop, and co-evolution

**Arms** (grammar, 10 generations, 5 seeds). All use fp-c16's absorption: behavioural mining, 16 candidates per
cycle, 4× wake.

| Arm | Policy |
|---|---|
| `-tc` | dream-trained policy, fixed after initial training on 6,000 uniform dreams |
| `-tcself` | **co-evolving policy.** At each generation boundary it is retrained (warm start) on 3,000 dreams sampled from the learner's own library and prior, plus 3,000 uniform dreams. Each library token gets its own output class, used once it has at least 20 training examples. |
| `-tcunif` | dream-volume control for `-tcself`: retrained on the same number of dreams, all uniform |
| `oracle-tc`, `oracle-tcself` | the true concepts with the same policies (upper bounds) |

**Accounting.**
- Dreaming is charged per executed step.
- Policy evaluation is charged 23 units per expansion.
- Policy training is charged 2 × (active features × classes) / 32 units per SGD example per epoch. That is
  pessimistic; with it, `-tcself` is **compute-matched** to the best amplification arm (6,733 against 6,677).
- Outcomes are bit-identical with and without the training charge. The full-ledger reruns replaced the `-tc` and `-tcself` seed 0–4 files in `results/cac_scale_sim_v8`.

| Arm | Overhead (training charged) | Late vs base (95% CI) | Share of oracle g0 … g9 | Coverage g9 |
|---|---|---|---|---|
| fp-c16 | 4,653 | +0.225 [+0.194, +0.257] | 0.72 0.80 0.83 0.75 0.66 0.71 0.58 0.61 0.60 0.55 | 0.43 |
| fp-c16-front (best before v16) | 6,677 | +0.309 [+0.278, +0.341] | 0.88 0.78 0.88 0.77 0.76 0.76 0.71 0.71 0.70 0.66 | 0.51 |
| fp-c16-tc | 4,737 | +0.304 [+0.276, +0.333] | 0.83 0.76 0.85 0.78 0.77 0.72 0.78 0.67 0.67 0.69 | 0.33 |
| fp-c16-tcunif | 8,814 | +0.282 [+0.254, +0.310] | 0.83 0.76 0.90 0.82 0.73 0.74 0.75 0.67 0.67 0.63 | 0.31 |
| **fp-c16-tcself** | **6,733** | **+0.369 [+0.338, +0.399]** | 0.83 0.77 0.90 0.85 0.84 0.82 0.80 0.82 0.74 0.78 | 0.29 |
| oracle-tc | ~660 (462 + ~197 training, estimated) | +0.464 | 0.98 0.98 0.96 0.97 0.91 0.92 0.92 0.91 0.88 0.89 | 1.00 |
| oracle-tcself | 3,670 | +0.636 | 0.98 1.02 1.03 1.04 1.02 1.05 1.05 1.11 1.11 1.10 | 1.00 |

**Paired comparisons** (last 2 generations, same seeds and sealed tasks).

| Comparison | Difference |
|---|---|
| tcself − front | **+0.060 [+0.032, +0.087]**, compute-matched |
| tc − front | −0.005 [−0.033, +0.023], at 71% of the compute |
| tcself − tc | **+0.065 [+0.039, +0.091]** |
| tcself − tcunif (the dream-volume control) | **+0.087 [+0.062, +0.114]** |
| tcunif − tc | −0.022 [−0.046, −0.002]: more uniform dreaming is slightly harmful |

**Reading.**
1. **Co-evolution is the mechanism.** The gain comes from what the dreams are about: the learner's own verified
   abstractions. It does not come from dreaming more. The library generates the dreams, the dreams train the
   policy, the policy extends reach, and the extended reach grows the library. Every step is exact: dreams are
   executed, wake solutions are verified, and admission is compute-matched.
2. **Reach compounds at the upper bound too.** With the true library, the co-evolving policy's advantage over
   plain search *rises* as the world grows (share of the plain oracle 0.98 → 1.10).
3. **Not yet flat for the learner.** Against the stronger oracle-tcself, fp-c16-tcself's share is
   0.85 0.75 0.88 0.82 0.82 0.78 0.76 0.73 0.67 0.71. That is the slowest decline of any learner arm (front:
   0.90 → 0.61; fp-c16: 0.81 → 0.50), but it is a decline.
4. **The gap is absorption, located precisely.** Recognition raises the training solve rate (0.64 → 0.77) but
   lowers admission of true new concepts (50% → 36%). More are rejected as unused on validation (47 → 77), because
   the recognition-guided solver passes validation without them. Coverage is 0.29 against the upper bound's 1.0.
   Today's redundant concept is tomorrow's parent, so a gate that asks only "does it help now" is myopic in a
   hierarchical world.

**Tried and not working** (each run on the same footing):

| Variant | Result |
|---|---|
| Neutral scoring of unclassed multi-step tokens (`-tcn`, `oracle-tcn`) | Worse: primitives with evidence outcompete the right concept tokens (oracle share 0.82 against 0.89; learner +0.230 against +0.304). With co-evolution it ties (+0.010 [−0.019, +0.039], 3 seeds). |
| Admission gated by plain search (`-tcself-pa`) | Coverage rises (0.29 → 0.41) but late performance falls: −0.050 [−0.090, −0.010] at 59% more compute. Absorbing concepts the policy cannot recognise does not pay. |
| Dreaming each candidate in before its gate (`-tcself-di`) | Three calibration variants (all weights; incremental counts; one-class fit with calibrated marginal), smoke-tested on the pilot seed 9. None beat `-tcself`; admissions fell. Not pursued. Two calibration traps were found and fixed on the way: a class absent from a training batch gets a ~0 marginal and a spurious bonus; a class fit only on its own forced dreams is over-represented. |

**Replication at 10 seeds** (seeds 0–8 and 10; seed 9 was the smoke-test seed, so it is excluded).

| Comparison | Difference |
|---|---|
| tcself − amp11 | **+0.068 [+0.046, +0.089]** |
| tcself − tcunif | **+0.086 [+0.068, +0.105]** |
| tcself − tc | **+0.076 [+0.058, +0.094]** |
| tc − amp11 | −0.008 [−0.030, +0.013], at 86% of the compute |
| tcunif − tc | −0.010 [−0.026, +0.007] |

| Arm (10 seeds) | Overhead | Late vs base |
|---|---|---|
| fp-c16-amp11 | 5,640 | +0.301 [+0.280, +0.323] |
| fp-c16-tc | 4,846 | +0.293 [+0.275, +0.314] |
| fp-c16-tcunif | 8,869 | +0.284 [+0.265, +0.303] |
| **fp-c16-tcself** | 6,744 | **+0.370 [+0.350, +0.389]** |

**Also falsified: the persistence gate** (`-pg`). A candidate mined in two or more cycles is admitted on a no-harm
test even if unused.
- fp-c16-pg − fp-c16 = −0.041 [−0.063, −0.018].
- tcself-pg − tcself = −0.018 [−0.043, +0.006], at 45% more compute.
- The library bloats toward the cap of 96. Recurrence alone does not separate structure from junk.

## 6. v17: twice the horizon. The share of the oracle stops decaying

**Setup.** 20 generations (60 cycles, 60 concepts arrived), 5 seeds, same configuration. The first 10 generations
are bit-identical to the 10-generation runs. Trend test: per seed, the OLS slope of the per-generation share over
g5–g19, and late (g15–19) minus mid (g5–9). Bootstrap CIs are over seeds.

| Arm | vs plain oracle: slope per generation | late − mid | vs oracle-tcself: slope per generation | late − mid |
|---|---|---|---|---|
| **fp-c16-tcself** | +0.0053 [−0.0011, +0.0115] | +0.063 [+0.002, +0.129] | **−0.0009 [−0.0068, +0.0050]** | **+0.0006 [−0.054, +0.062]** |
| fp-c16-tc | −0.0046 [−0.0101, +0.0021] | −0.034 [−0.087, +0.052] | −0.0087 [−0.0136, −0.0020] | −0.077 [−0.128, +0.008] |
| oracle (true library, plain search) | — | — | −0.0068 [−0.0083, −0.0053] | −0.068 [−0.084, −0.053] |
| oracle-tcself | +0.0086 [+0.0067, +0.0105] | +0.086 [+0.065, +0.108] | — | — |

**Share of the plain oracle by generation.**

| Arm | g0–g9 | g10–g19 |
|---|---|---|
| fp-c16-tcself | 0.83 0.77 0.90 0.85 0.84 0.82 0.80 0.82 0.74 0.78 | 0.88 0.82 0.87 0.93 0.91 0.86 0.91 0.86 0.82 0.83 |
| fp-c16-tc | 0.83 0.76 0.85 0.78 0.77 0.72 0.78 0.67 0.67 0.69 | 0.72 0.66 0.71 0.72 0.73 0.73 0.72 0.64 0.67 0.60 |

Paired over the last 2 generations of 20: tcself − tc = **+0.133 [+0.107, +0.160]**.

**Reading.**
- For the first time in this research line, a learner's share of the oracle shows **no measurable decay over a
  long horizon**. It is stationary against the strongest upper bound and rising against the plain one.
- The learner without co-evolution, and even the true library with plain search, keep falling behind.
- The level is a constant gap of about 25% to the recognition oracle. That gap is incomplete absorption
  (coverage 0.38 against 1.0). It is a question of efficiency, not of a ceiling.
- 5 seeds cannot exclude a decline of up to 0.007 per generation against the recognition oracle; v19 (40
  generations) and more seeds will tighten this.

**Compute.** Every component has a fixed per-generation ceiling: task counts and per-task budgets are fixed, and
the library cap of 96 bounds the policy's classes. Actual non-sealed use grew in the second decade:

| Component (fp-c16-tcself) | g10–19 / g0–9 |
|---|---|
| policy training (as charged, proportional to library classes) | ×1.49 |
| admission | ×1.17 |
| wake | ×1.12 |
| dreams | ×0.98 |
| **total** | **×1.22, about 2% per generation** |

The non-co-evolving arm's search compute grew more (wake ×1.24, admission ×1.23) and it still declined. The
honest phrase is therefore "capped per-generation compute, with actual use growing about 2% per generation as the
library grew", not "constant compute". For comparison, `main`'s window-30 learner needed an *imposed* 1.03–1.05
per generation to hold its frontier.

## 6a. v19: 40 generations (120 cycles, 123 concepts arrived; `--concepts 128`), 5 seeds

The first 64 concepts are identical to the 64-concept world; the world just keeps growing.

| Trend over g5–g39 | vs **oracle-tcself**: slope per generation | late5 − g5–9 | vs plain oracle: slope per generation | late5 − g5–9 |
|---|---|---|---|---|
| **fp-c16-tcself** | **−0.0007 [−0.0021, +0.0009]** | **+0.015 [−0.024, +0.064]** | **+0.0021 [+0.0007, +0.0036]** | +0.112 [+0.060, +0.160] |
| fp-c16-tc | −0.0015 [−0.0029, −0.0003] | −0.030 [−0.055, −0.013] | +0.0007 [−0.0010, +0.0020] | +0.047 [+0.013, +0.079] |
| oracle | −0.0028 [−0.0034, −0.0022] | −0.093 [−0.123, −0.063] | — | — |
| oracle-tcself | — | — | +0.0038 [+0.0031, +0.0046] | +0.126 [+0.085, +0.166] |

**By 5-generation block (seed means).**

| Quantity | g0–4 … g35–39 |
|---|---|
| share of oracle-tcself, **fp-c16-tcself** | 0.822 0.732 0.781 0.732 0.712 0.714 0.717 0.746 |
| share of oracle-tcself, fp-c16-tc | 0.785 0.651 0.627 0.574 0.564 0.553 0.578 0.621 |
| share of the plain oracle, fp-c16-tcself | 0.838 0.792 0.883 0.856 0.836 0.875 0.856 0.905 |
| absolute solve, oracle | 0.895 … 0.594 (the world gets harder for everyone) |
| absolute solve, oracle-tcself | 0.912 … 0.716 |
| absolute solve, fp-c16-tcself | 0.749 … 0.535 |
| compute per generation, fp-c16-tcself | 621 726 773 865 927 991 1,023 1,028 (it plateaus as the library saturates) |

**Reading.**
- Over 35 generations the co-evolving learner's share of the strongest upper bound is **stationary**. The CI now
  excludes any decline faster than 0.0021 per generation.
- Its share of the plain oracle **rises** significantly.
- The learner without co-evolution and the true library under plain search keep falling behind the recognition
  oracle.

**Caveats the data itself shows.**
1. **Recognition, not vocabulary, carries it.**
   - The library saturates at about 38 entries, and coverage *falls* (0.49 → 0.23) while the share holds.
   - GrammarWorld tasks never exceed 8 primitive steps, so a strong enough task-conditioned searcher can keep pace
     without absorbing every concept.
   - In a world whose tasks lengthen without bound, absorption must also keep up. That makes the segmentation
     half of the absorption gap (§8.3) the critical next fix.
2. **Compute per generation rose 1.65× over 40 generations, then plateaued.**
   - It is capped: fixed budgets and the library cap bound the policy's classes.
   - The non-co-evolving arm's compute grew 1.13× and it still declined.
   - Stationarity at a strictly constant budget is untested.

## 6b. v18: the structureless world (iid steps, 10 generations, 5 seeds)

The iid world draws each step independently: no hierarchy and no reusable concepts. Until now its best arm was
discovery alone (`disc-gated`), and the library channel hurt there.

| Arm | Overhead | Late vs base (95% CI) | Solve rate g0 … g9 |
|---|---|---|---|
| base | 328 | — | 0.53 0.53 0.56 0.54 0.54 0.55 0.55 0.54 0.57 0.51 |
| disc-gated (best before) | 3,294 | +0.126 [+0.107, +0.145] | 0.53 0.63 0.67 0.66 0.66 0.66 0.67 0.66 0.68 0.65 |
| fp-c16 | 2,908 | +0.028 [+0.005, +0.052] | 0.54 0.59 0.59 0.59 0.60 0.57 0.58 0.57 0.58 0.55 |
| **fp-c16-tc** | **2,372** | **+0.224 [+0.198, +0.249]** | 0.77 0.76 0.75 0.77 0.75 0.76 0.74 0.74 0.78 0.74 |
| fp-c16-tcself | 4,352 | +0.211 [+0.185, +0.235] | 0.77 0.77 0.79 0.77 0.78 0.76 0.74 0.73 0.78 0.72 |

**Paired** (last 2 generations).

| Comparison | Difference |
|---|---|
| tc − disc-gated | **+0.098 [+0.077, +0.120]**, at 72% of the compute |
| tcself − disc-gated | +0.085 [+0.062, +0.107] |
| tcself − tc | −0.013 [−0.032, +0.005]: a tie, at 83% more compute |

**Reading.** The two parts of the mechanism separate by domain type, as the structure argument predicts.
- **Task-conditioned reach helps in both worlds.** It is now the best arm in each.
- **Co-evolution helps only where there is structure to co-evolve with:** +0.076 [+0.058, +0.094] in the
  hierarchical world, a tie in the structureless one.
- This is CAC-G's per-domain channel selection again: the structure half of the domain gate (MDL compression of
  verified solutions) should switch co-evolution on.

## 7. What this is, and what it is not

**The mechanism, stated plainly: recognition compounding.**

    verified solutions --> library + prior --> dreams (programs from the learner's own knowledge, executed: exact)
          ^                                                   |
          |                                                   v
    wider reach <-- search guided by p(token | state, goal) <-- recognition policy (one class per library token)

- Every link is checked by execution.
- There are no oracle labels and no world data in the policy's training.
- All compute is charged, including dreams, policy evaluation and policy training.
- It is "self-evolving" in a precise sense: the learner improves its own inference machine with supervision it
  generates from its own verified knowledge. The dream-volume control shows that the content of that knowledge,
  not the amount of dreaming, is what helps.

**Why it can change the scaling where amplification could not.**
- A prior that ignores the task pays about exp(H) per new concept (§1).
- A task-conditioned policy removes part of H using information in the task's own examples.
- Co-evolution keeps the policy's vocabulary aligned with the library, so the removal applies to the learner's
  abstractions, not only to primitives.
- Amplification multiplies compute; recognition divides the search space.

**What the evidence supports** (simulator, GrammarWorld, compute-matched).
1. **Reach.** About 11× compute-equivalent at 1× budget, under a pessimistic charge for the policy.
2. **In the loop.** +0.068 [+0.046, +0.089] over amplification at 10 seeds; +0.060 [+0.032, +0.087] over the
   compute-matched best arm at 5 seeds; +0.086 [+0.068, +0.105] over the dream-volume control.
3. **Over 20 generations.** No measurable decay of the share of the strongest upper bound:
   −0.0009 [−0.0068, +0.0050] per generation. Every earlier learner decayed.

**What it does not show.**
- **Not unbounded in general.** It covers two world families (§6a–6b) over a finite horizon: 40 generations and
  123 concepts, 5 seeds. In GrammarWorld, tasks are bounded at 8 steps, so recognition can substitute for
  vocabulary (§6a caveat 1).
- **Not "constant compute".** Capped per-generation compute, with actual use growing about 2% per generation as
  the library grew.
- **Not complete absorption.** There is a constant gap of about 25% to the recognition oracle (coverage 0.38).
  Three admission fixes were tried, and all failed (plain-search gate, dreaming candidates in, persistence gate).
- **A fixed-capacity policy cannot separate unboundedly many tokens.** 57 binary relations and one linear scorer
  per class will eventually saturate as the library grows. Prediction: the slope turns negative once the classes
  outgrow what the features can discriminate. Truly unbounded recognition compounding needs policy capacity that
  grows with the library (learned or conjunctive features); this condition is new and testable.
- **The provable limits still apply.**
  - The gain exists because list-function examples are informative about programs. Where examples carry little
    information about the solution, it shrinks (no free lunch).
  - The verifier false-positive cap and Löb are untouched: the policy only reorders search, and every accepted
    solution is still verified.

## 8. Next

1. **Done:** v19 (40 generations, §6a) and v18 (iid world, §6b). Next: a noisy verifier as the unstructured
   proxy, and a world whose tasks lengthen without bound, where absorption must keep up (§6a caveat 1).
3. **The absorption gap is mostly segmentation, not reach and not the gate.** Diagnosed with a per-task wake
   trace (`trace-tcself`, seeds 0–1, 10 generations):
   - 22 of 54 new concepts were never mined.
   - Over the 4 cycles after each arrived, 518 wake tasks contained them, and **67% of those tasks were solved**.
   - But only **24%** of the solving programs contain a chunk behaviourally equivalent to the concept. The search
     finds the task's function through programs that factor it differently, so the concept never recurs as a
     contiguous chunk.
   - So the fix belongs in mining: extract a function shared across *differently factored* solutions. Candidates:
     several diverse solutions per task, or factoring through intermediate states.
   - A forward-looking gate alone cannot help these concepts, because they never become candidates. Of the
     concepts that did become candidates, half were admitted.
   - **Where the never-mined concepts go.** Re-running the mining on the traced wake solutions, with the library
     reconstructed per cycle, over 88 concept-cycles in which the concept was never a candidate:
     - 35: its group was present (count 2–7) but **ranked 25–45**, below the top-16 cut (candidate capacity).
     - 53: its count stayed below 2, or it was covered (segmentation).
   - **Next experiment, precisely specified:**
     - a cheap pre-screen (about 4 validation tasks) so 48+ candidates can be tried at about the same admission
       compute;
     - several diverse verified solutions per task, so a concept recurs as a chunk;
     - compute-matched against `-tcself`.
   - Both raise the *level* of absorption (the constant gap of about 25%); co-evolution already fixes the
     *trend*.
   - **First half tested: survives.** `fp-c16-tcself-ps` tries 48 candidates, each pre-screened on 4 validation
     tasks with the same criterion; only survivors get the full 12-task test. Against `-tcself` (paired, 5
     seeds): **+0.024 [+0.002, +0.046]** at the same compute (admission 2,708 against 2,596 task-budgets; total
     6,817 against 6,733). Coverage at g9 rises from 0.30 to 0.35. It is the first admission change under
     recognition that survives, and it confirms that part of the gap is candidate capacity. Diverse solutions
     (the segmentation half) is next.
4. **Growing policy capacity:** conjunctive or learned features, with the saturation prediction above as the
   test.
5. **Port to the real loop:** a task-conditioned `SearchChannel` in `medha/compounding/policy_search.py`, trained
   on dreams from the certified library. Measure it with the UnboundednessMeter in `research/unboundedness_run.py`.
   That world is degenerate for share (§3), so judge it on C1 and C2 there.

## Files

- `research/cac_scale_sim.py`. v15 arms (`-comp`, `-comp-noadd`). v16 arms (`-tc`, `-tcself`, `-tcunif`, `-tcn`,
  `-tcselfn`, `-tcself-pa`, `-tcself-di`, `-tcself-pg`, `-pg`, `oracle-tc`, `oracle-tcn`, `oracle-tcself`).
  `--concepts` sets the horizon.
- `research/compare_cac_sim.py`: table; `--vs REF` paired CIs; `--oracle ARM` share of another bound;
  `--trend ORACLE` slope and late-minus-mid tests.
- `research/diag_composition_entropy.py`, `research/diag_task_conditioning.py`, `research/reach_task_conditioning.py`.
- `research/genesis_entropy_run.py`: regimes in `main`'s world (§3); reproduces `unboundedness_run.py` exactly.
- Results:
  - `results/cac_scale_sim_v8` (10 generations)
  - `results/cac_scale_sim_v17_g20` (20 generations)
  - `results/cac_scale_sim_v19_g40` (40 generations)
  - `results/cac_scale_sim_v18_iid`
  - `results/genesis_entropy/*`
