# Literature sweep 3 (1 December 2026): cheap reach at depth, endless learnable novelty, compounding verifiers

**Coverage.** About 75 primary works were skimmed and 6 read in full: POET, Enhanced POET, PLR, PLR⊥ and AI Control, plus abstract-level reads for the rest. About 50 background items were not verified. The real 2k+ breadth is in `../Crawl 2k/`.

## The intuition update, in brief

1. Amortised search beats hand-built structure. Both falsified leads lost to plain search, and the one survivor was a learned search policy.
2. The objective should be search cost itself. The Levin tree search (LTS) bound d/π gives that cost directly, and it can be trained as a loss.
3. Depth cost multiplies along a search; execution subgoals make it add instead.
4. Novelty is bounded by the encoding, not the generator. Original POET plateaued after about 20,000 iterations; Enhanced POET, with an encoding that grows, kept going almost linearly. For Medha, the growing certified library is that encoding.
5. Verifiers compound only when their error rate is measured.

## Leads tested

### Lead 1: an LTS-loss search policy

`policy_search.LevinPolicy`, `LevinSearch`; `research/reach_experiment.py --arms uniform policy lts lts-search`; 10 seeds.

| Budget | CE bigram policy (late share) | LTS-loss policy | LTS policy + LTS priority |
|---|---|---|---|
| 150 | **0.733** | 0.677 (−0.055 [−0.102, −0.013]) | 0.678 |
| 600 | **0.827** | 0.819 (−0.007 [−0.023, +0.006]) | 0.817 |

**Verdict: falsified.** The pre-registered bar was "beats the CE policy by ≥ 0.03". It is worse at the small budget and level at the larger one. The search-cost objective puts weight on the hardest certified programs, and in a world whose newest concepts arrive every generation, those are the noisiest guide. The plain counted policy stays.

### Lead 4: consensus certification with Learn-then-Test

`verification/consensus.py`; `research/verifier_experiment.py`.
- Each task shows 2 visible examples (ambiguous on purpose) and keeps 8 hidden tests as ground truth.
- 10 seeds × 10 generations.

| Arm | False accepts among certified | Generation-seeds with false accepts > 5% | Correct certified per generation | Late true-solve share |
|---|---|---|---|---|
| first fit (= Occam: BFS finds the shortest first) | 9.5% | 46% | 24.3 | **0.895** |
| consensus + LTT, pre-registered (30 calibration tasks) | 0% | 0% | **0** | 0.498 |
| consensus + LTT, exploratory (150 calibration tasks) | **2.9%** | 19% | 18.5 | 0.788 |

**Verdict: falsified on its pre-registered criteria.**
- With 30 calibration tasks, LTT cannot certify any threshold: a 5% error bound needs at least 45 consecutive correct accepts. So nothing was certified.
- With 150, false accepts fall by about 70%, but the bound fails in 19% of generation-seeds, because the task stream drifts away from the calibration set.
- Fewer certified programs also means a smaller library, so the true-solve share falls (−0.107 [−0.159, −0.051]).

**What it is good for.** Domains where one false certificate costs more than a smaller library, such as WACS fact writes. Even there, recalibrate every generation. CAC needs none of it, because it already checks hidden tests.

### Not tested here

- **Lead 2 (policy + learned heuristic + execution subgoals):** the subgoal half was already falsified in sweep 2.
- **Lead 3 (regret-curated task edits, measured by ANNECS):** queued.
- **Lead 5 (memory-layer side slots):** for H100 scale only.

## What is integrated into Medha

The two leads that survived their compute-matched controls are now in the real CAC loop, as a symbolic search channel (`compounding/search_channel.py`; `Config.search_channel`; `run_cac.py --all-leads`):

1. **Reach.** Before the LLM is sampled, Medha searches its certified vocabulary to depth 4, beyond the deployed solver's reach (the amplification margin), under a hard budget of 600 symbol evaluations.
2. **The self-distilled search policy.** A bigram policy is refit each cycle on certified programs. Library helpers enter the search as macros once a behavioural fingerprint matches them to a step chunk.
3. **Verification and cost.** Every hit is verified by the sandboxed executor on examples plus hidden tests, exactly like an LLM answer. It costs symbol evaluations instead of tokens, and both are logged.

`--all-leads` also switches on CAC-R: amplification margin 4, 8 candidates per cycle, hard-won recency mining and the structure gate. The Rung 1 job (`infra/skypilot/rung1.yaml`) runs baseline vs `--all-leads` on both the latent and the i.i.d. stream. `.github/workflows/sims.yml` reruns every CPU experiment at 20 seeds on GitHub's runners.
