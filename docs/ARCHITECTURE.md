# Architecture

The target design, the reasons for it and the order in which to build it are in
[`research/FRONTIER_REVIEW.md`](../research/FRONTIER_REVIEW.md), section 3. This page describes the code as it is.

## The CAC loop (`medha/compounding/`)

```
 world (dsl.TaskGenerator: growing / ladder / iid)       external benchmark (benchmarks.py: BIG-bench list_functions)
          |  tasks: input/output examples, hidden tests             |
          v                                                         v
 wake   solver.Solver  -- LLM (backends: vLLM / HF / MLX)  +  search_channel.SearchChannel (symbolic search,
          |              conditioned policy, macros, templates)       |
          v                                                         |
 verify sandbox.Executor (hidden tests; never a model)  <-----------+
          |
 sleep  symbolic.mine_chunks / mine_token_chunks (macros, macros of macros) / mine_templates (routines with parameters)
          -> symbolic.SearchAdmission (compute-matched: more solved or fewer evaluations at the same budget)
          -> library, retirement, audit (loop.CACRun)
          |
 weights expert.py + compile.ReachPreservingDistiller: verified programs -> LoRA student (KL to the base)
          -> scripts/run/run_selfteach.py (generations, frozen and random-program controls)
          -> scripts/eval/judge_students.py (tasks no corpus program computes) / scripts/eval/bench_listfn.py
```

Config switches live in `loop.Config`; every arm a study runs is a named dictionary of switches in `leads.ARMS`, so an
arm differs from its control by exactly the switches it names (tested).

## CPS and CSE (`medha/cortex/`, `hippocampus/`, `consolidation/`, `evolution/`, `experiments/`)

- `hippocampus/`: episodic store, sharded by owner, forgettable.
- `consolidation/`: writing a memory into weights. There are targets (CPS certified slots, overlays, LoRA), objectives (dream, supervised) and replay.
- `cortex/`: the test-bench transformer, and the adapter that retrofits the memory layer onto a pretrained base.
- `evolution/` and `autonomy/`: label-free triage, transactional writes with self-test and exact undo, and the unattended cycle.
- `safety/` and `privacy/`: the frozen suite that gates every self-update, rollback, exposure tests and the cross-owner gate.
- `experiments/pretrained_stream.py`: the CPS/CSE benches on a real model (`scripts/run/validate_at_scale.py`).

## Compute (`medha/compute/`)

| module | role |
|---|---|
| `models.py` | the model registry (size, layers, KV cache per token, embedding size) |
| `hardware.py` | GPU flavours (memory, host RAM, bf16, price, session cap) |
| `memory.py` | the placement: 16-bit if training and serving fit, else NF4 (QLoRA) for all three; merge or LoRA kernels |
| `timing.py`, `profile.py`, `replay.py`, `estimate.py` | the cost model: workloads profiled on a CPU, priced per flavour, calibrated on real runs |
| `plan.py` | the rungs: what a GPU job runs, step by step |
| `runners/` | Kaggle and Colab submission, the job template (periodic sync, deadline stop), launch with fallback |

## Rules the code keeps

- **A verifier, not a model, decides.** Hidden tests run in the sandbox, and model-written tests may only reject.
- **Every switch is off by default.** Adding a mechanism never changes an earlier study, and the tests check this arm by arm.
- **A study's judge is code written before its data:** `scripts/eval/judge_ladder.py`, `selfteach_report.py`, `canary_check.py`.
- **Results are artifacts, not source.** They live on the `gpu-results`, `ladder-results` and `lead-results` branches, and under the `archive/pre-restructure-2026-12-14` tag.
