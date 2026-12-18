# Architecture: the discovery ecosystem (design, 15 Dec 2026)

This adopts the LocalMesh plan (`~/Documents/Projects/LocalMesh/localmesh-plan.html`, v3) for research work, with three
changes:
1. **No cloud tier.** There is no Claude escalation rung, and every model is open-weight and served locally.
2. **The tasks are research.** The workers are discovery and RL-science agents, and their work is judged by an exact
   sandbox.
3. **The router is a research instrument.** Which open model to use is decided by a measured bake-off and a bandit
   over models, not by taste.

## LocalMesh's four contracts, kept as they are

| contract | LocalMesh | here |
|---|---|---|
| Models | OpenAI-compatible API (Ollama, MLX, vLLM) | the same: vLLM on Kaggle, Colab and HF GPUs; Ollama or MLX on a Mac. `medha/gateway/` |
| Tools | MCP | the same: the capability hub serves its tools over MCP and imports others through LangChain's MCP adapters |
| Agents | typed job in, typed result out | LangGraph graphs whose state is a typed RunState; a worker = one role entry |
| State | checkpoint + store | RunState JSON per generation, LangGraph checkpoints, an append-only journal |

## Planes

```
 request ("improve 6.6 within 10 GPU-hours", "which open model is best for 6.2?")
    │
    ▼
 ORCHESTRATOR (LangGraph supervisor)  dispatcher: rules first, then the fast model for an enum choice, then the heavy
    │                                 model for a team plan (JSON); only the orchestrator spawns workers (no recursion)
    ├── evolver workers (AlphaEvolve loop: medha/discovery/loop.py nodes, each its own LangGraph subgraph)
    ├── analyst (reads the archive, writes scratchpad notes)   reviewer (re-scores and certifies any record exactly)
    └── librarian (keeps cross-run memory: which strategies worked, as skills)
    │                                      │
    ▼ every LLM call                       ▼ every tool call
 GATEWAY / MODEL ROUTER  (medha/gateway)          CAPABILITY HUB (registry, risk and role labels, top-k retrieval)
   aliases: fast, heavy, coder, embed            scorer + sandbox, archive query, certifier, solvers (LP/ILP/SAT),
   routing before each call:                     paper digests (offline), skills (SKILL.md strategy bundles),
     rules: role -> tier, context size           any MCP server (LangChain MCP adapters); served as an MCP server
     bandit: model x temperature, reward =
       improvement per GPU-second
   budgets per agent: calls, tokens, seconds
   failover: retry -> other node -> other model of the tier -> park (no cloud rung)
    │
    ▼
 NODE POOL: Kaggle 2x T4 (vLLM) · Colab A100 · HF A100 (paid, capped) · Mac mini (Ollama / MLX), when there is one

 SANDBOX per worker: medha.core.runner (process limits, import allow-list, no file writes); the job's VM is the hard
 boundary. The exact scorer is the only judge.
 CROSS-CUTTING: cost ledger (calls, tokens, GPU-s, CPU-s, tool calls) · journal · golden-task evals before any model
 swap · degradation modes (a dead model server drops to the other tier, never a silent failure)
```

## LocalMesh pieces, and what each becomes here

| LocalMesh | here | status |
|---|---|---|
| LiteLLM gateway, aliases, virtual keys | `medha/gateway`: aliases and endpoints, a per-call router, per-agent budgets, ledger. The OpenAI contract is kept, so LiteLLM can sit in front on a Mac later | building now |
| Router: rules, then the fast model if ambiguous | rules, then a UCB bandit over (model, temperature) for proposer calls; the reward is the child's improvement over its parent per GPU-second | building now |
| Stage 0 bake-off, golden tasks | the **model bake-off rung**: each candidate model on problem 6.2 for equal GPU time and 3 seeds; scored on improvement per GPU-hour, valid-program rate and best value. It answers "which offline model". It doubles as the golden test before any model swap | after the canary |
| Dispatcher, expert roles in roles.yaml | roles: evolver, analyst, reviewer, librarian; each is a prompt, an alias, a tool allowlist, a budget and an output schema | v2 built (`medha/orchestrator`, `scripts/run/run_orchestrator.py`): a LangGraph supervisor over a role catalog (coder, alias evolver; debugger; strategist; researcher, offline over research/digests; analyst; reviewer, the only record-marker; librarian). Each round a dispatcher staffs roles from measured state (low valid share: debugger; plateau: strategist + researcher; early: analyst; new best: reviewer), optionally from a validated LLM plan (`--llm-plan`), and logs why; coders are sized from KV memory, token budget and throughput, with distinct PUCT parents and one direction each; every role is charged to one budget and can be switched off. CPU-tested with scripted models; no measured result yet |
| Capability hub: registry, labels, top-k | the same, with research tools; risk labels; MCP in and out | after the roles |
| Journal, checkpoints, resume and recall | RunState per generation (resume works today), LangGraph SqliteSaver, a JSONL journal | partly done |
| Failover ladder | retry, then shrink, then another node, then another model, then park. The cloud rung is removed | building now (in the router) |
| Personalization, native macOS bridge | not used for research runs | out of scope |

## Candidate open models for the bake-off (fit checked by medha/compute/memory.py on 2x T4)

Initial entries are Qwen3-4B (fast) and Qwen3-8B (fast) in 16-bit; Qwen3-14B and Qwen2.5-Coder-14B in NF4 (heavy);
Qwen3-32B in NF4, generation only (heavy+). Phi-4 14B (MIT) is the other-lineage control.

LocalMesh's heavy picks still need checks before joining:
- Qwen3-Coder-30B-A3B (MoE): vLLM's bitsandbytes support for MoE on T4s is unverified.
- gpt-oss-20b: its MXFP4 kernels may not run on a T4 (compute 7.5).
- Devstral 24B.

Each joins only after the memory planner and a one-model canary pass. The router treats every model as an endpoint, so
adding one is one registry entry.

## Rules that keep it a research system

- Every component can be switched off, and a run records what it used. The claims come from ablations at equal LLM
  calls and GPU time: the router vs a fixed model, the orchestrator vs one worker, hub tools on vs off.
- The exact scorer is the only judge. Tools and models propose; the sandbox decides.
- Offline: models are served locally, and no third-party API is needed for any run.
- Over-engineering is the main risk, as LocalMesh itself says. Each layer is built only after the layer under it has
  produced a measured result: canary, then calibration, then bake-off, then roles, then hub.
