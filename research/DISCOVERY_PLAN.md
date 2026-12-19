# Discovery track: design and registration draft (15 Dec 2026, before any code)

Sources: `research/digests/{alphaevolve,math_discovery_at_scale,shinka_evolve,funsearch}.md`. Every number cited below
is from those digests and carries their line references. `funsearch.md` digests Ellenberg et al. 2025, a re-implementation
of FunSearch. The Nature paper is still needed.

## The question (what the paper would claim)

**Can open 4-32B models on free GPUs reproduce AlphaEvolve-style discoveries, and at what sample cost?** Small models
can work: Ellenberg et al. found that tiny models matched GPT-4o at an equal token budget. AlphaEvolve and its maths
follow-up use Gemini, report almost no compute, and say small-model-only runs did worse. ShinkaEvolve never tried an
open model.

Planned contributions:
1. A compute-accounted, multi-seed study. For each problem it reports samples to the record, tokens, GPU-hours and
   dollars, with seeded ablations of every component. None of the three papers reports this.
2. How yield scales with model size from 4B to 32B, and whether a cheap+strong ensemble beats either model alone.
3. At least one matched or improved record on a problem from the maths catalogue.

## The agent loop, as an explicit graph

Each node reads and writes one shared, typed run state: the archive, the scratchpad and the budget ledger. Every
transition is logged, so any run can be replayed and its parts ablated. There is no external framework; the reasons
are below.

```
 select ──> prompt ──> propose ──> check ──> evaluate ──> archive ──┐
   ^      (parent,   (LLM pool:  (applies?  (cascade:   (islands +  │
   │       inspira-   bandit over  novel?    smoke ->    MAP-Elites │
   │       tions,     model x temp  embedding  full, time-  cells,     │
   │       scores,    x patch type) < 0.95)   budgeted)   offspring  │
   │       notes)                                          counts)   │
   └──────────── reflect (every N generations: scratchpad of what worked) <─┘
```

| node | what it does | source |
|---|---|---|
| select | parent ∝ sigmoid(10·(F − median F)) × 1/(1 + offspring), within an island; resets the worst islands | Shinka (L151-158), FunSearch islands |
| prompt | the parent, 2-4 scored inspirations, rendered evaluation feedback, the scratchpad, optional expert hints | AlphaEvolve (L258-274); maths paper: hints matter a lot (L357-367) |
| propose | LLM pool served by vLLM: a fast model (Qwen3-4B/8B) for volume, a strong one (Qwen3-14B/32B or Coder-14B, NF4) for occasional proposals; UCB bandit over (model, temperature, diff/full/crossover), with reward per GPU-second | AlphaEvolve Flash+Pro (L390-398); Shinka bandit (L257-264); per-cost reward is ours |
| check | does the diff apply (full-block fallback), static sandbox check, and novelty rejection when embedding cosine to the island is > 0.95 (small local embedder) | AlphaEvolve (L381-387); Shinka (L732-735) |
| evaluate | the program is a **time-budgeted search heuristic** that starts from the best construction so far; scoring runs as a cascade (smoke test, then full budget); scorers are exact; secondary metrics are kept for diversity | AlphaEvolve (L1067-1080, L408-446); maths paper on cheating (L352-355, L893-895) |
| archive | islands plus MAP-Elites cells on secondary metrics, every program with its lineage | AlphaEvolve (L456-457, underspecified: our ablation) |
| reflect | every ~10 generations the strong model writes at most 5 recommendations into the scratchpad | Shinka meta-scratchpad (never ablated there: we ablate it) |

**LangGraph, with the nodes kept framework-free (decision of 15 Dec).** Each node is a plain Python function that takes
the run state and returns an update to it. That way the nodes can be tested, ablated and run in a fast CPU loop without
any framework. A thin adapter wires the same nodes into a LangGraph `StateGraph`, which adds four things:
- conditional edges;
- fan-out of many proposals at once (`Send`);
- checkpointing, so a killed Kaggle session resumes;
- MCP later, through the LangChain MCP adapters.

The LLM is our vLLM server through its OpenAI-compatible endpoint (`base_url=http://127.0.0.1:...`), so the loop stays
offline and keyless on Kaggle. A test runs every node through both paths and checks they give the same archive on a
scripted model. The framework is then a convenience, not a source of differences between runs.

**CPU and GPU.** The GPU serves the LLM (vLLM) and, for the RL track, trains it. The CPU runs the sandbox. In AlphaEvolve's
search mode each candidate heuristic gets a fixed CPU budget (about 100-1000 s), so CPU becomes the bottleneck once
generation is fast. A Kaggle session has about 4 CPU cores, which gives roughly 150 evaluations an hour at 100 s each.
The plan has three parts:
- short budgets (10-30 s) in early generations;
- the stage-wise scoring, with a cheap test first;
- for long runs, an optional CPU farm of free GitHub Actions runners (about 4 vCPUs each, many jobs in parallel), fed
  through the archive.

**Shared with the RL track.** Both tracks use the sandbox, the vLLM server, the cost ledger, the runners and the
statistics. The RL track adds the GRPO trainer, which already exists, and the controlled task world. The tracks meet
where training a model on the programs the discovery loop found becomes an RL-science experiment: does that training
teach new skills?

**"Beating AlphaEvolve", defined before any run.** Either of:
- (a) a construction better than the one AlphaEvolve published, on any of its problems;
- (b) matching an AlphaEvolve result at a stated, measured fraction of its compute.

AlphaEvolve does not report its compute, so (b) is stated as samples and GPU-hours against its "thousands of samples".

## Targets (feasibility from the maths digest; record values as stated there)

0. **Calibration: 6.2, the autocorrelation sup (upper bound).** The bound was 1.50992 before AlphaEvolve, and the paper
   reached 1.5032 "with the cheapest model for a few USD". **Pass:** we get below 1.50992. This tests the loop before any
   target spend.
1. **6.6, the minimum-over-shifts correlation (lower bound).** Best is 0.37 from a closed form; the upper bound is
   0.411. The authors never ran their standard search mode on it and name that as the setup that "improved all the
   previous bounds in this section" (L897-898). The scorer is a few milliseconds, but it must be exact, because a
   numerical-integration cheat is documented (L893-895).
2. **6.59, the largest isosceles-free subset of the 100×100 grid.** Best is 164 points, which the authors "believe is
   still not optimal" (L3456). The scorer is exact integer arithmetic. AlphaEvolve needed symmetry hints and "a few
   days" (L3451-3455).

Reserves: 6.42 (an exponent of 1.1219, scored in under a millisecond), 6.61 (1.119 with m = 15), Heilbronn (n = 11, 13 and 14).

**Literature check needed before targeting.** The maths paper is arXiv 2511.02864 (November 2025), and records may have
moved since: one already did (6.44, L2877-2879). We cannot browse from here. Before a target run, check the problem
repository the paper links, and arXiv, for each chosen problem.

## Budget and stop rules (to be fixed before any run)

- Calibration: at most 2 Kaggle sessions. If 6.2 is not below 1.50992 after 2 sessions with the full graph, the loop is
  not yet competitive. Debug on calibration only; do not spend on targets.
- Each target: at most 3 sessions per seed and 3 seeds. Report the best score found and the samples it took, whatever
  they are. A non-improvement is still a result (an "AlphaEvolve-hard for small open models" label).
- Ablations, on calibration plus one target, with 3 seeds each:
  - no evolution
  - no context
  - no novelty rejection
  - no bandit (uniform)
  - no scratchpad
  - fast model only, strong model only, and the ensemble

## Build order (each step tested before the next)

1. The problem interface: scorer, best-known value and exactness tests. Then 6.2's exact scorer, checked against the
   published 1.50992 and 1.5032 constructions where they are given.
2. The graph with a scripted LLM, run end to end on CPU: archive, selection, cascade and ledger.
3. vLLM proposer pool, the diff/full fallback and novelty rejection (local embedder). A canary rung on Kaggle.
4. The calibration rung, then the decision.

Open decisions for the user:
- approve the targets;
- approve the budget;
- whether to add expert hints from the paper's text (AlphaEvolve used them, and reporting runs with and without hints is fair).

## Results

### Calibration, session 1 (`discovery-6.2-4b-s1-20261215-191322`, Kaggle 2x T4, 11.5 h; read 16 Dec)

**Not passed.** The best value was 1.56361 against the bar of 1.50992; the record is 1.5032.

Run facts:
- Qwen3-4B, 16-bit, on one T4 (the second T4 was idle). LangGraph driver; 4 islands × 4 children; 30 s per program; hints on.
- **54 of 140 generations ran, and 864 LLM calls.** Generations took 4 min at first, then 10-19 min.
- The cost model planned about 4 min per generation, so throughput, not the session, ended the run.
- The run was launched before commit 05af769, so its per-generation valid counts read 0 (that bug).

Best value by generation:

| generation | best |
|---|---|
| 1 | 1.65012 |
| 5 | 1.59152 |
| 9 | 1.57678 (then flat for 8 generations) |
| 25 | 1.56823 |
| 45 | 1.56362 |
| 54 | 1.56361 |

**The control that should have come first.** The no-LLM optimiser in `scripts/eval/baseline_6_2.py` is 40 lines:
smoothed max plus Adam, on one Mac CPU core. It reaches:
- 1.51691 in 30 s (n = 200);
- 1.51504 as the best of 10 runs of 60 s (n from 100 to 400, 2 seeds each).

So the LLM loop, after 11.5 GPU-hours, is far behind a trivial optimiser. Even the baseline does not reach 1.50992, so the
calibration bar still means something. That baseline should have been measured before any GPU was spent; it is now a
standing control.

Pre-registered rule: two sessions, then debug if failed. Changes for session 2, fixed before it runs:
1. **The seed program is the baseline optimiser.** AlphaEvolve too starts from a user-written initial program. The pass
   bar is unchanged (below 1.50992). A second bar is added: the loop must beat the seed's own score at the same CPU
   budget, or the LLM added nothing.
2. **Throughput.** A second vLLM replica on the idle T4, with the gateway spreading each batch across both. Prompts are
   capped at about 3,000 characters per shown program. The time split comes from state.json (generation vs evaluation
   seconds) before session 2 is sized.

**Correction (16 Dec), from the source paper** (Matolcsi and Vinuesa 2010, now in research/paper):
- Their published n = 208 construction scores **1.5097202** with our exact scorer, the value their paper states
  (1.50972...). It is saved in data/constructions/, and a test pins it.
- The AlphaEvolve paper quotes this bound as 1.50992. The pre-AlphaEvolve bar is therefore 1.50972, which is a little
  stricter than registered.
- Their method (Kolountzakis and Matolcsi): for fixed f, an LP finds g >= 0 maximising Σg subject to f*g <= ||f*f||_inf;
  then h = (1-t)f + t·g; iterate to a fixed point.

### No-LLM optimisers (16 Dec, CPU, parallel agents; constructions in data/constructions/)

- **1.5064486 at n = 3200**, certified exactly (rational arithmetic). It beats Matolcsi-Vinuesa's 1.50972 and is still
  above AlphaEvolve's record 1.5032. The quasi-Newton agent found it; the method is recorded when its report arrives.
- The value falls as n grows: 1.50701 (n = 800), 1.50658 (1600), 1.50645 (3200).
- The prox-linear minimax agent reached 1.50715 at n = 800.
- What this means: the 2010 bound is beaten by a standard modern optimiser in minutes of CPU, with no LLM. The open
  question is the 0.0032 between this result and AlphaEvolve's.
- Pushing n with the L-BFGS method (now scripts/eval/lbfgs_6_2.py):

  | n | R |
  |---|---|
  | 6400 | 1.506288 |
  | 12800 | 1.506216 |
  | 25600 | 1.506195; certified 1.5061953 with integer heights (data/constructions/6.2_medha_lbfgs_n25600_int.json) |

  The gain per doubling of n falls from 8e-5 to 2e-5. Resolution alone converges near 1.5062, about 0.003 above
  AlphaEvolve's 1.5032.
- Three agents, about 215k tokens in total:
  - structured / CMA-ES search: no gain on the published construction;
  - prox-linear minimax with an exact interior-point QP: 1.50715 at n = 800; its local minima are deep, isolated basins;
  - quasi-Newton: the best, as above.
- **Reading.** Every local method we tried converges into a family of basins near 1.5062. AlphaEvolve's 1.5032 sits in a
  different region. Davis's meta-analysis of many optimisers also failed to beat it. Closing the gap needs a different
  kind of move, which is exactly the claim an LLM-guided search has to earn.

### The record moved, and refining AlphaEvolve's construction (16 Dec)

The AlphaEvolve problem repository (downloaded to data/constructions/, git-ignored, read as data and never executed)
and TTT-Discover (Yuksekgonul et al. 2026, research/paper/discover.pdf, Table 2) give the record history:

| bound | source |
|---|---|
| 1.50973 | Matolcsi-Vinuesa |
| 1.50530 | AlphaEvolve |
| 1.50317 | AlphaEvolve V2; its n = 1319 construction scores 1.50316355 here |
| 1.50314 | ThetaEvolve, by refining V2 |
| **1.50286** | **TTT-Discover**: gpt-oss-120b with test-time RL, LoRA r = 32, 50 steps × 512 rollouts, about $500; a 30,000-piece function found from scratch |

TTT-Discover's method went Adam to about 1.510, then the Matolcsi-Vinuesa LP to about 1.504, then LP and gradient steps
restricted to the near-tight convolution positions.

Ours: L-BFGS with zero-refill started from AlphaEvolve V2's construction gives 1.503159 (n = 1319), 1.502998 (2638) and
**1.502882 (5276)**. All three are below AlphaEvolve and ThetaEvolve, and all still above TTT-Discover's record.
Constructions with no zero heights are the better basin: V2 has none, and ours from scratch had 27%.

### A certified new bound for problem 6.2 (16 Dec 2026)

**C_6.2 <= 1.5028014867.** The previous best was 1.50286 (TTT-Discover, Jan 2026; its Table 2 prints 1.50287).

- Construction: data/constructions/6.2_record_n21104_int.json, 21,104 non-negative integer heights (22% zero).
- Certificate: the score is the exact rational 112626325439866496 / 74944246753021827, computed in integer arithmetic
  (products below 2^40, sums below 2^55).
- Independent checks agree: the float FFT scorer gives 1.5028009801, and a direct O(n^2) convolution gives
  1.5028009801. The integer rounding of the heights costs 5e-7.
- Pinned by tests/test_discovery.py.
- How:
  1. AlphaEvolve V2's published n = 1319 construction (1.50316355) is the start.
  2. scripts/eval/lbfgs_6_2.py runs L-BFGS on a log-sum-exp surrogate, with a = x², zero-refill and restart kicks.
  3. Continuation in n: 1319 → 5276 (1.502882) → 21104 (1.502801).
  4. About 40 minutes of one Mac CPU core in total. No LLM and no GPU.
- Honest scope:
  - It refines AlphaEvolve's construction, as ThetaEvolve did. TTT-Discover found its 1.50286 from scratch.
  - The method is a standard optimiser; the basin came from AlphaEvolve.
  - Literature after January 2026 has not been checked from here.
  - The margin is 5.85e-5, which is the scale of every recent improvement on this problem.

## Session 2 registration: LLM discovery from scratch (written 16 Dec 2026, before any session-2 run)

The question for the paper: **can an open model in our loop find, from scratch, what AlphaEvolve found, on free or cheap
GPUs?** Refining a published construction (which gave our certified 1.5028014867) does not count here.

- **From scratch.** No published construction is in the prompts, the archive or the starting state. The start is the
  problem's baseline (a constant function), as TTT-Discover's was.
- **Seed program.** A standalone version of our L-BFGS search, which reaches 1.5062 from scratch. AlphaEvolve and
  TTT-Discover also start from given programs and prompts; TTT-Discover's prompts describe the Matolcsi-Vinuesa LP.
- **The control that decides whether the LLM helped.** The seed program alone, rerun with fresh seeds, at the same CPU
  budget and wall-clock. The LLM loop must beat this control.
- **Passes:**
  1. certified below AlphaEvolve V2's 1.50317 (AlphaEvolve level, from scratch);
  2. better than the seed-only control at equal compute.

  Stretch: below TTT-Discover's 1.50286 (from scratch, as theirs was), then below our 1.5028014867.
- **Loop:**
  - PUCT parent selection (merged);
  - 120 s per program (the optimiser needs minutes at large n);
  - full-program and diff edits;
  - hints: the LP, near-tight constraints, continuation in n, zero-refill. Reported with and without hints.
- **Models:**
  - the bake-off decides between Qwen3-8B, Qwen3-14B and Qwen2.5-Coder-14B;
  - Qwen3-32B in NF4, generation only, fits both T4s;
  - for reference, TTT-Discover's frozen-model-plus-RL result with Qwen3-8B was 1.50525.
- **Compute:**
  - one Kaggle session (~10 h) per arm;
  - control arm and LLM arm, each with 3 seeds; seed 1 first;
  - an optional paid A100 for a 32B arm, capped by max_usd.
- **Later, the RL-science bridge:** test-time RL (TTT-Discover's objective in our GRPO trainer) against the frozen-model
  loop, at equal compute.

**Session 2, as built (16 Dec, before any run):**
- Seed program: medha/discovery/seeds/autocorrelation_lbfgs.py, run as text in the sandbox. From the constant start it
  gives 1.5163 in 2 s and 1.5149 in 60 s (n doubles once per call when stalled, capped at 32768).
- Loop:
  - PUCT selection over one archive;
  - 60% of children asked for SEARCH/REPLACE edits;
  - 2 islands × 4 children per generation, 60 s per program;
  - answers up to 3,072 tokens; prompts about 4,100 tokens; context 8,192.
- Arms: discovery2-6.2-{qwen3-8b, qwen3-14b}-s{1,2,3}, each 200 minutes (one watched Colab L4 job, about 13 units). The
  canary is discovery2-canary.
- **The seed-only control runs on a CPU with the same parameters:** `--control`, the same islands, children, budget and
  200 minutes, `--workers 8`. Run on a Mac core it is faster than a Colab core, which favours the control, so the test of
  the LLM is conservative.
- Memory: serving-only placement (Qwen3-8B 16-bit on one L4 or over 2 T4s; 14B in NF4). If vLLM fails to start, it steps
  down to NF4 at the same context, then to a shorter context.

## Session 3 registration: test-time RL against the frozen-model loop (written 16 Dec 2026, before any run)

This is where the two tracks meet: does training the model during the search (TTT-Discover's idea,
research/digests/ttt_discover.md) find better constructions than the same loop with a frozen model, at equal compute?

- **Arms**, both from scratch and both starting from the same seed program, PUCT and prompts as session 2:
  1. the frozen loop, which is session 2's best model;
  2. the same model, LoRA-trained between generations with TTT-Discover's objective.
- **The RL objective:**
  - an entropic, reward-tilted advantage A_n = exp(β(r_n − r_max)) / (leave-one-out mean + ε) − 1, where β is set per
    group so that the KL to uniform is ln 2, with a KL penalty of 0.1 to the base;
  - added to medha/core/rl.py's GRPOTrainer as a second advantage;
  - the reward is the problem's exact fitness of each child.
- **Scale**, sized to our GPUs, which TTT-Discover's 50 steps × 512 rollouts on gpt-oss-120b are not:
  - Qwen3-8B, LoRA r = 32;
  - Kaggle 2×T4 (QLoRA training on one T4, an NF4 vLLM rollout server on the other) or a Colab A100;
  - steps × rollouts fixed so the RL arm's GPU-hours equal the frozen arm's.
- **Passes:** the RL arm's best certified value beats the frozen arm's in at least 2 of 3 seeds, on Problem 6.2 and on
  Problem 6.6.

  For reference, TTT-Discover reported 1.50525 with Qwen3-8B on 6.2, and frozen-model PUCT with no training beating
  best-of-N 2.6× on its kernel task.
- **Order:** after session 2 has a result. The RL arm reuses the rollout server and the GRPO trainer built for self-play.

### Session 3 amendment (17 Dec 2026, written with the code, before any run)

- **The frozen arm** is the same TTRL path with the update switched off (`--ttrl --no-train`), not session 2's gateway arm:
  - the same LoRA-enabled vLLM server, groups, temperature 1 and prompts;
  - so the RL update is the only difference.

  Session 2's arm stays a separate reference point.
- **Groups:**
  - 2 groups of 8 children per generation; each group shares one PUCT parent and one prompt;
  - 30 s per program, 200 minutes per arm on the same GPU flavour (equal wall-clock, so the RL arm pays for its training
    time in fewer generations).
- **Objective, as in the digest:**
  - adaptive β with KL(q‖uniform) = ln 2 and a leave-one-out advantage;
  - an invalid child has weight 0 (A = −1). A lone valid child's advantage is capped at N − 1, the full-group-mean value,
    instead of 1/ε.
  - One step per generation: AdamW with lr 4e-5 and β₂ 0.95; LoRA r = 32 with α = 64 on the attention projections; a
    k3 KL penalty of 0.1 to the base.
- **Hardware:** HF a100-large (80 GB) only.
  - Training plus a LoRA server for Qwen3-8B does not fit 2×T4 (training needs both GPUs) or a 40 GB A100.
  - About $9 an arm, so about $18 for each seed's pair.
- **Problem 6.6** joins once it has a seed program in the loop (port of scripts/eval/lbfgs_6_6.py). Until then the
  verdict is on 6.2 alone and is reported as such.
- **Code and rungs:**
  - code: medha/core/rl.py (`entropic_advantages`), medha/discovery/ttrl.py, and LoopConfig.group_size;
  - rungs: `ttrl-canary`, then `ttrl-6.2-qwen3-8b-{train,frozen}-s{1,2,3}`.

### Session 2 control, result (16-17 Dec 2026, Mac, 8 workers, 200 min)

- Seed-only, from scratch: 209 generations, 1,672 programs, all valid.
- Best C ≤ 1.5147583526 (certified, n = 19,200).
- Trajectory: 1.514924 at generation 1, 1.514787 at 21, 1.514758 at 209. The arm is flat after about 20 generations.
- The LLM arm must clearly beat this at equal time to show the model contributes.
- Files: results/discovery/control2-6.2-s1/ (git-ignored run output).

## Session 4 registration: the 6.60 policy track (written 18 Dec 2026, before any run)

The pivot in research/DIRECTION_REVIEW.md. Problem 6.60 (no five points of [n]^3 on a common sphere or plane), n = 12
(record 33, AlphaEvolve) and n = 11 (record 31). The model writes only a short local-search policy; a fixed exact
engine, the same in every arm, runs it (medha/discovery/problems/no_five_sphere_policy.py; engine tampering is rejected
before evaluation).

- **Arms, equal wall-clock and equal CPU workers (4 each) on the same Mac:**
  - L: Qwen3-8B (4-bit, MLX on the Mac's GPU), proposal-quality flags on, diff edits, answers capped at 800 tokens;
  - S: the seed policy only (`--control`);
  - R: random mutation of the seed policy's constants (`--mutation-control`).
- **Budget and seed (amended 18 Dec 2026, before any run):** every arm evaluates programs with a 60 s full budget
  (`--budget-s 60`, the 6.60p default; this replaces DIRECTION_REVIEW's 10 s, which is mostly construction). The seed
  policy is conflict-driven tabu search at size best+1 with min-blocking growth and ruin restarts (31-32 at n = 12 in
  20 s); the first, feasible-only seed froze at its first maximal set and is kept only as the `plateau` variant.
- **Order:** a 20-minute seed-policy check at n = 11 and 12 first. If the seed policy alone already beats a record there,
  that is reported as the engine's result, and the LLM claim moves to the other n.
- **Seeds:** L and S run in pairs, one pair a night, at 8 hours each; seeds 1-3. R runs 3 seeds after them.
- **Pass (an LLM-credited record), all of:**
  - L certifies a set larger than the record (exact check of every 5-subset);
  - no S or R run reaches that size;
  - the winning policy, re-run 10 times from scratch for 8 minutes, reaches the record size at least 3 times, and the seed
    policy at most 0 times out of 10.
- **Reported in any case:** valid share, near-duplicate share, gain per proposal, the best size per arm and seed.

### Session 4 amendment 2 (18 Dec 2026, before any LLM run on 6.60)

Three investigations (results/investigate/{mechanics,structure,methods}/) changed the design; recorded before any LLM run:
- **Start from scratch, not from the record.** The n = 11 and n = 12 records are rigid: +1 at n = 12 needs at least 6
  removals and 7 additions (exhaustive), so a warm start cannot be improved by local moves.
- **Seed and control = the strong tabu seed** (commit f6d1df4; 32 at n = 12 and 30 at n = 11 from scratch in ~40 s). The
  first seed froze at its first maximal set, which would have made any LLM gain a rediscovery of textbook tabu search.
- **Fitness = the program's grade** (`--fitness graded`, commit ba1209e): the sum of sizes reached from scratch at
  n = 8, 9, 10, 11 (15 s each, fixed seeds), with a sub-point tie-break. In the value mode, 95% of children tied
  their start, and selection could not rank programs. Record attempts at n = 12 go through promotion (the top graded
  child each generation, 300 s from scratch).
- **Arms:** L = an LLM with these flags (`discovery4-6.60p12-<model>-s<seed>`: gpt-oss-120b on one H200 as the paid
  arm, Qwen3-8B 4-bit on the Mac as the free one); S = the same command with `--control` (graded identically), at
  equal wall-clock. The pass rule is unchanged.

### Session 4 amendment 3 (18 Dec 2026, before the run): the Mac arm uses Qwen3-14B

- **What the 8B showed** (1-hour pilot, and a 50-sample controlled study, scripts/eval/proposal_study.py): Qwen3-8B
  4-bit copies the example programs in the prompt and tweaks constants. 29-60% of its proposals are valid, and none
  beat the seed policy.
- **The Mac arm L therefore uses Qwen3-14B 4-bit** (MLX; the largest model this 16 GB Mac can hold), with the
  small-model fixes (`--small-model`): idea summaries instead of example code, a different search direction per
  child, rewriting one named function at a time, safe helpers, and prose guidance.
- **Benchmark and noise floor:** graded fitness with the recalibrated benchmark (n = 10, 11, 12 x 3 seeds, 6 s; noise
  floor 1.0).
- **Arm S:** the same command with `--control`, at the same time, 3 workers each, 2 hours.
- **Unchanged:** the pass rule, and the record attempt at n = 12 through promotion. The 8B results are reported as
  the small-model baseline.

### Session 4, result of the registered 14B pair (19 Dec 2026)

Qwen3-14B 4-bit with `--small-model`, against the seed-only control. Both arms: 2 hours, graded with deterministic
800-step cases, noise floor 1.2.
- **L:** 18 generations, 72 children, 37.5% valid. The best grade was +0.05 over the seed; no child beat it.
- **S:** 38 generations; reached 33 at n = 12 (equal to AlphaEvolve's record).
- **The pass rule is not met.** On 6.60 a 14B open model does not beat the strong classical seed. The remaining
  registered test of the LLM is a much stronger model (gpt-oss-120b on one H200).

### Two changes after the failure decomposition (19 Dec 2026, before any further 6.60 run)

The headroom and failure-decomposition studies (results/headroom/, results/failure_decomp/) found two defects. Both
change the baseline of the seed-only control (arm S) for every run from now on; runs before this note used the old
seed and the old filter.
- **The tabu seed's ruin was dead code.** Its trigger, `STUCK = 800`, never fired within the 800-step graded cases. The
  seed now uses `STUCK = 120`, the best value in a paired check of 60, 90, 120, 150, 200 and 800 on the official seeds
  and one fresh seed set. Its official grade is 262.53 (old 260.70) and its fresh grade (SEED_BASE 11600) is 262.65 (old
  261.67). Over the five calibration seed sets, though, the mean is 261.63 against the old 261.83 (sd 1.16; the noise
  floor stays 1.2): the trigger fires now, but the seed is no better on average. The old seed is kept, byte for byte,
  as variant `tabu_stuck800`. To reproduce an earlier run, use `--seed-program problem:tabu_stuck800`.
- **Graded mode has no text near-duplicate filter.** The filter (`--novelty`) discarded all five correct one-line
  fixes the 14B wrote, at similarity 0.998. In graded mode the check is now behavioural. Exact repeats are still
  refused and every other child is graded. A child whose grade is bit-identical to its parent's is labelled
  "behaviourally identical to its parent" (detail `behaviour`). It is archived, but it never counts as beating its
  parent, and the grade statistics count it (`identical_to_parent`). Value mode keeps the text filter.
