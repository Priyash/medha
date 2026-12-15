# Archive of past attempts (the anti-convergence reference, 15 Dec 2026)

Used with the "Recursive Hypothesis & Capability Architect" prompt: a new proposal must not share more than ~70% of its
structure with an entry below (same reasoning pattern or tool structure, however renamed). Numbers are from
`research/UNBOUNDED.md` and `research/LEADS.md`; section references point there.

## TARGET_PROBLEM
Make Qwen3-4B (free 2 x T4 on Kaggle, occasionally an A100 on Colab; no third-party APIs) improve on BIG-bench
`list_functions` (a benchmark Medha did not generate), and keep improving as rounds continue, with an exact verifier
(sandbox + hidden tests) as the only teacher. In flight: GRPO with anchored, self-proposed tasks (`UNBOUNDED.md` 21b).
Decided by H4 (anchored beats its base) and H2 (anchored beats world-only), pooled over 3 seeds.

## Entries (name | structural signature | outcome)
1. **Macro mining** | count repeated chunks of solved programs, admit by a search-cost test (flat, hierarchical,
   anchored, composition, association-filtered, token-space) | five miners inert on fresh seeds (token miner +0.012
   [-0.024, +0.051]); the library holds 2-3 of 86 true routines; a perfect proposer would add +0.26 (LEADS)
2. **Library management** | prefix-closed search, finishing lookup, retirement, cap, audit | price per level flat to
   level 85 in a one-chain ladder (confirm4, 20 seeds); gone with 4-8 chains (8.85 levels) or random tasks (4.0)
3. **Parametric templates** | anti-unification over solved programs, constants as holes, MDL | inert: the shared
   structure first appears deeper than the loop reaches (0% of 6-step windows in the first 12 steps; 20b)
4. **Search policy** | bigram + task-conditioned prior over symbols, hindsight relabels, dreams, top-k pruning |
   +0.103 [+0.067, +0.142] deployed pass at fixed budget; a level, not compounding
5. **Amplification** | search with a larger wake budget, then distil | withdrawn: a measurement artifact
6. **Expert iteration** | LoRA student on its own verified programs, KL to the base, generations | 0.56 vs base 0.11, but
   1-2 of 30 tasks no corpus program computes: recall (the 12 Dec "PASS" was recall; power 0.33 / 0.15)
7. **Memory slots (CPS)** | certified pattern-separated slots, subject keys; LoRA + replay | retention 0.98-1.0,
   paraphrase generalisation 0.000 (lora-replay 0.23 with 22% damage)
8. **Self-play RL** | the model proposes tasks (learnability band 10-60%), GRPO on graded hidden-test reward,
   anchored proposals (STP), vLLM rollouts | IN FLIGHT; canary: 10 of 24 proposals new, 1 learnable
9. **Test-time training** | per-task LoRA on leave-one-out variants | withdrawn unrun (ARC study: the budget is what matters)
10. **Thinking mode** | Qwen3 thinking, 4096 tokens | gate pass@8 0.10 vs 0.06 no-thinking (different tasks and k:
    unmatched, unresolved)

## Round 1 (15 Dec): read-only agents, CPU-measured, none validated on a GPU
11. **Sequential sampling in a group** | probe 2 answers per task, extend only if promising, top up to 8 | +20-55% gradient-bearing
    signal at mean pass rate 0.1 (+7% at 0.25); the whole gain is spending 2 draws, not 8, on p~0 tasks; loses when most tasks
    are exactly p=0 (97 -> 87); costs 2-3 generate calls per update. Bound: allocation alone cannot give a multiple.
12. **Cheat-subtracted output-distance credit** | reward = 1 if all pass, else (hidden passes + 0.999 g)/(n+1), g = output
    similarity to the target minus the best trivial-program baseline | groups with spread among FAILED answers 45% -> 83% on DSL
    mutants; best shallow cheat ratio 1.25 vs 1.31 (no extra hack headroom); more rank inversions (10/40 vs 5/40); untested on a
    model or on list_functions (low-entropy inputs are its stated weakness).
13. **Executor-grounded repair tree** | 4 drafts, one repair each from the failing shown-pair trace, answer = first fit to the
    shown pairs | 1.5x the time of one-shot k=8; Qwen3 thinking costs 27x per task on a T4 (3,350 tokens, 48 s, decode depth is the
    scarce resource); in the DSL a program fitting the 4 shown pairs is right on hidden tests 90% of the time (0.95-0.99 for the
    shortest fit): the shown pairs are a near-verifier. Matched A/B design: 350 tasks, <0.3 GPU h. Falsified if repair success <=
    resample success, or >30% of shown-pair fits fail hidden tests on list_functions.
14. **Yardstick facts** | our DSL search solves 39/250 (15.6%) of list_functions at depth <= 4 (slice/index functions), so world-only
    training can touch <= 16% and H2 mostly tests whether proposals leave the DSL; the same 250 functions repeat across seeds, so
    effective n is ~250, and pass@4 detects only >= +4..6 points; contamination probes designed (BIG-bench canary GUID; the
    ordering test, count >= 35 of 250 is a worry).
15. **Pre-mortem defects** (verified in code, fixed before launch, see UNBOUNDED 21c): no retry / SIGTERM / deadline handling,
    NaN weights from an inf gradient under fp16, held-out world tasks overlapping training behaviours (25-45%), the anchored arm
    training on 4 tasks per update when its pool is empty (world arm: 8), dead pool tasks never retiring.
Existing in the repo, not new: in-context exemplars of solved tasks (Solver.attempt exemplars=, CAC arm `exemplars`).

## Measured facts that any new proposal must respect (canary 3, Kaggle 2 x T4, 15 Dec)
- Base on list_functions: 2 of 20 at pass@2 (about 10%); on world tasks 1 of 8.
- Of the 5 task groups per update, 1-2 carried any reward spread; 3-4 were flat (all answers equal reward) and give no gradient.
- Answers are about 90 tokens (cap 384). KL to the base reached only 2e-5 in 3 updates; entropy 0.05-0.10 nats.
- 250 updates per arm is the most one free Kaggle session holds; ~18 GPU hours remain this week.
