# Medha through a frontier lab's eyes: where it stands, and how a lab would build it (14 Dec 2026)

Written in answer to: "think of yourself as a scientist at DeepMind / Anthropic / OpenAI ... evaluate the current level of this
codebase for the breakthrough ... design it the way the industry builds things". Sources: the stored results on the
`gpu-results`, `ladder-results` and `lead-results` branches, `research/UNBOUNDED.md`, `research/LEADS.md`, and the published
systems summarised in `research/UNBOUNDED.md` sections 2 and 9 (the paper sites were blocked from this machine, 14 Dec;
numbers about other systems are from those notes or from memory, and marked so where it matters).

## 1. The honest level, by the criteria a lab review would use

| criterion a lab review asks | Medha today | grade |
|---|---|---|
| Exact verifier | Yes: hidden programs executed; a sandbox for model code | strong |
| Pre-registration, paired seeds, multiple-comparison control | Yes, unusually disciplined (judge scripts written before results) | strong |
| Compute accounting and orchestration | Cost model calibrated on real runs, Kaggle/Colab fallback, deadline-aware jobs, canaries, a memory planner up to 32B | strong |
| An external benchmark the authors did not design | **None.** Every claim is about worlds Medha's own generator builds | **missing** |
| Where learning goes | Mostly a symbolic library of fixed routines plus a bigram/conditioned search prior; the LLM's weights change only in the expert-iteration studies | weak |
| Evidence that learning generalises beyond what was taught | One signal: the compile-pilot student solved 11 of 36 tasks no corpus program computes (base 0, random-program control 0). The 3-generation selfteach run solved 1-2 of 30 such tasks: its "PASS" was recall | weak, unreplicated |
| Evidence of improvement that keeps going | In a hand-built chain world (one lineage, each level = the last + one step) the price per level stayed roughly flat to level 85 (confirm4). Width or randomness removes it | narrow |
| Scale | 4B (and 8B gates) on free T4s, one seed per model-level study; 14B now placeable | small |
| Replication across models | None yet (three 14B families registered 14 Dec) | missing |
| Statistical power at model level | 96-140 tasks, one LoRA fit per arm | low |

**Verdict.** The engineering and the experimental hygiene are at the level of a good lab project. The scientific claim is at
the **exploratory** stage: the strongest results are statements about worlds the project built, and the one result that is
about the model (generalisation past the corpus) is a single unreplicated run. A lab would not call this a breakthrough
candidate yet; it would call it a well-instrumented testbed with one lead worth a properly powered study.

What does NOT need fixing: the verifier, the bookkeeping, the honesty of the write-ups, the GPU plumbing. What does: what is
measured, where the learning goes, and how much evidence a claim rests on.

## 2. How the systems that worked were built (the common recipe)

| ingredient | AlphaZero / AlphaProof | AlphaGeometry | AlphaEvolve / FunSearch | DreamCoder | STP / Absolute Zero | Medha |
|---|---|---|---|---|---|---|
| learning lands in | network weights (RL) | LM weights | nothing (frontier LLM + archive) | parametric library + recognition net | prover / proposer weights | fixed-routine library; LoRA in studies |
| task source | self-play; ~1M human problems auto-formalised, test-time variants | 100M synthetic theorems | one hard problem | real task set + dreams | the learner proposes tasks it can barely solve | our generator |
| signal | exact | exact | graded score | exact | exact | exact, pass/fail only |
| judged on | Elo / IMO | olympiad set | the problem's best known value | held-out tasks | public benchmarks | our worlds |
| compute | very large | large | large | CPU-days | 51B tokens (STP) | free T4s |

Three things every one of them has that Medha does not: **a task supply that does not run out and is not ours** (self-play,
human corpora, or tasks the learner proposes), **learning that generalises** (weights, or abstractions with arguments), and **a
yardstick outside the system** (a benchmark, Elo, a known best value).

## 3. The redesign (how a lab would structure the codebase)

```
            +-------------------- task supply --------------------+
            |  external benchmark (frozen held-out split)          |
            |  + tasks the model proposes (kept if solved 10-60%)  |
            +---------------------------+--------------------------+
                                        v
   +---------------- actor (generation, vLLM, multi-LoRA) ----------------+
   |  policy model (4B/8B/14B; compute.memory picks 16-bit or NF4)         |
   |  + library as tools (parametric templates, helpers with arguments)    |
   |  + search (symbolic, conditioned) as an amplifier                     |
   +-----------------------------------+----------------------------------+
                                       v
              verifier (sandbox, hidden tests; exact; never a model)
                                       v
   +---------------- learner ---------------------------------------------+
   |  expert iteration (rejection-sampling fine-tuning, STaR / ReST-EM)   |
   |  -> RL with verifiable rewards (GRPO) once the eval harness is fixed |
   |  library: anti-unification + MDL (Stitch / DreamCoder); admission    |
   |  by the compute-matched search test (kept)                           |
   +-----------------------------------+----------------------------------+
                                       v
   +---------------- evaluation harness (frozen before training) --------+
   |  held-out external split; contamination filter ("uncovered" tasks);  |
   |  base vs every generation vs frozen and random-program controls;     |
   |  >= 3 seeds or 3 model families; sign test + bootstrap; scaling      |
   |  curves over 4B / 8B / 14B; compute-matched baselines                 |
   +-----------------------------------------------------------------------+
```

Concretely, in this repository:

| module | role | state (14 Dec) |
|---|---|---|
| `medha/compute/memory.py` | one placement per model x GPU: 16-bit if it fits, else NF4 for training, judging and serving alike | **new**, tested |
| `medha/compounding/backends.py` | HF and vLLM follow the placement; vLLM multi-LoRA (`use_adapter`) | **new**, tested on CPU; GPU path checked by the 14B canary |
| `scripts/eval/judge_students.py` | judge on tasks chosen by coverage (`--uncovered`), multi-LoRA engine, placement recorded | **new** |
| `scripts/run/run_selfteach.py` + `selfteach_report.py` | expert iteration over generations; frozen + random-program controls; pooled verdict H1-H3 | **new** |
| `medha/compounding/symbolic.py` (`mine_templates`) | abstractions with arguments (anti-unification + MDL) | **new**, tested; pilot: inert, nothing to mine at the reachable depth (`research/UNBOUNDED.md` 20b) |
| `medha/compounding/benchmarks.py`, `scripts/eval/bench_listfn.py`, rung `listfn-bases` | the yardstick that is not ours (BIG-bench list_functions) | **new**, tested on fixtures; needs `data/list_functions` (`scripts/infra/fetch_list_functions.py`) |
| `medha/stats.py`, `scripts/{run,eval,infra,analysis}/`, `scripts/infra/repo_map.py` | one home for the statistics; scripts by role; a generated repository map | **restructured 14 Dec**; dead code and pre-14-Dec results under tag `archive/pre-restructure-2026-12-14` |
| `medha/compounding/rl.py` | GRPO on the verifier's graded reward, KL to the base (adapters off), flat groups skipped | **new 14 Dec**, tested (the policy moves toward rewarded answers; the reference stays the base) |
| `medha/compounding/proposer.py` | tasks the model proposes, correct by construction; behavioural novelty; learnability 10-60%; Absolute Zero's proposer reward | **new 14 Dec**, tested |
| `medha/compounding/selfplay.py`, `scripts/run/run_selfplay.py` | the loop: propose, filter, roll out, update the weights; arms sft / GRPO / + library tasks / + own tasks | **new 14 Dec**, tested end to end on a tiny model; registered (`research/UNBOUNDED.md` 21) |
| `medha/compounding/ttt.py`, `scripts/eval/judge_ttt.py` | test-time training on leave-one-out variants, against plain sampling at matched samples | **new 14 Dec**, tested; rung `ttt-4b` (pilot) |
| `scripts/eval/judge_selfplay.py`, `selfplay_report.py`, `canary_check.py --selfplay` | the batched yardstick judge (base cached per seed), the registered reader, the canary's checks | **new 14 Dec** |
| `medha/stats.py` (`sign_test_power`, `tasks_needed`) | exact power of the paired sign test, used to size every study before it runs | **new 14 Dec**: the 12 Dec selfteach run had power 0.33 / 0.15 |

## 4. The plan, with go / no-go gates (what a lab would fund, in order)

0. **Settled 14 Dec (CPU):** routines with parameters do not help the wide ladders, because the structure they could share is
   absent from the depth the loop reaches (0% of 6-step windows in the first 12 steps; 30% only over all 96). Two routes
   (miners, templates) now stop at the same wall: abstraction from one's own solutions cannot reach structure beyond the
   frontier. That moves the weight onto the model (step 1) and onto structure from outside (steps 2 and 4).
1. **Now, free (Kaggle/CPU):** the 4B generalisation study (`selfteach5-s1..s3`), the 14B canary, then the three 14B families
   (`selfteach3-*-s1`), and the template study (section 20 of `research/UNBOUNDED.md`).
   *Go* if the pooled H1-H3 rule passes on uncovered tasks for 4B or for the 14B families. *No-go* means expert iteration in
   this DSL teaches recall, not generalisation: then the next steps change the learner, not the scale.
2. **The external yardstick.** BIG-bench `list_functions` (Rule et al.: 250 human-designed list functions; the same input/output
   shape as Medha's DSL, but not generated by it) as the held-out benchmark, base models measured first, contamination
   checked. Out of domain, ARC-AGI (the benchmark where program search + test-time training is the state of the art).
   *Go* if a Medha generation beats its base on held-out `list_functions` at matched compute.
3. **The learner a lab would use, and 4. the supply that does not run out: BUILT 14 Dec, registered as one study**
   (`research/UNBOUNDED.md` section 21): self-play where the model proposes tasks (kept if new and solved 10-60% of the
   time), GRPO on the verifier's graded reward, against expert iteration on the same rollouts, scored on `list_functions`.
   **Amended before any data (section 21b), after reading the papers:** 250 updates per arm with a local vLLM rollout
   server (the v1 arms had ~1/1000 of Absolute Zero's training and were withdrawn unrun), STP-style anchored proposals,
   KL 0.001, two arms. Order: `selfplay2-canary`, then `selfplay2-4b-s{1,2,3}-{world,anchored}`. **Scale-up decided
   14 Dec:** only if the 4B arms give the signal, Qwen3-8B in NF4 on a Colab A100 40 GB (training and the rollout server
   share it; ~$1.5 an arm, ~$10 for the study; the base loses a little absolute precision, every comparison stays paired
   on the same NF4 base). Not built until then: a per-rung precision setting and its canary (~1 h, ~$2).
   *Go* (to scale and to longer runs) if the headline is made; *no-go* means the model's own tasks do not teach beyond our
   world at this scale, and the next lever is the proposer itself (train it: `grpo-selfplay-az`) or a bigger model.
5. **Only then** the scaling curve (4B -> 8B -> 14B -> 32B in NF4 on 2 T4s), which is the figure a breakthrough claim needs.

What would count as a breakthrough, stated before the data: a curve where each generation improves on a frozen external
benchmark, on tasks nothing in its training set computes, by more than the compute-matched controls, replicated over model
families, with no sign of flattening across the generations run. Nothing short of that should be called one, and nothing in
the plan above can promise it.

## 5. Papers to read in full (the PDFs worth having)

1. **AlphaProof** — "Olympiad-level formal mathematical reasoning with reinforcement learning", Nature (2025). Test-time RL, auto-formalised curriculum.
2. **DreamCoder** — Ellis et al., PLDI 2021 / Phil. Trans. R. Soc. A 2023. Wake-sleep library learning with abstractions that take arguments.
3. **Stitch** — Bowers et al., POPL 2023 ("Top-down synthesis for library learning"). Fast anti-unification + MDL; the template miner follows it.
4. **LILO** — Grand et al., ICLR 2024. LLM + library compression + auto-documentation.
5. **STP** — Dong & Ma 2025, "Beyond limited data: self-play LLM theorem provers with iterative conjecturing and proving". The learnability filter.
6. **Absolute Zero** — Zhao et al. 2025. One model proposes and solves its own verifiable tasks.
7. **ReST-EM** — Singh et al. 2023/24, "Beyond human data: scaling self-training for problem-solving with language models". Expert iteration at scale; how many iterations help before it saturates.
8. **DeepSeek-R1** — Nature (2025) / arXiv 2501.12948. GRPO with verifiable rewards; what RL adds over SFT.
9. **The surprising effectiveness of test-time training for abstract reasoning** — Akyürek et al. 2024 (ARC).
10. **AlphaEvolve** — Novikov et al. 2025. Evolution with a frontier LLM and graded evaluators.
11. **Rule et al. 2020**, "The child as hacker" (list functions benchmark; also BIG-bench `list_functions`). The external yardstick.
12. **QLoRA** — Dettmers et al., NeurIPS 2023. The precision basis for the 14B path.
