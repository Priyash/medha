# Architecture: the discovery ecosystem (design, 15 Dec 2026)

A user request goes to an orchestrator agent. The orchestrator spawns worker agents. Each worker runs an AlphaEvolve-style
loop: an LLM proposes programs and an exact sandbox scores them. Workers call shared capabilities (MCP servers, skills,
solvers) through a capability hub. Everything is LangGraph graphs and LangChain models and tools, over the
framework-free core in `medha/`.

```
 user request ("improve 6.6 within 10 GPU-hours")
        │
        ▼
 ┌──────────────── Orchestrator (LangGraph supervisor graph) ────────────────┐
 │ plan: problem(s), budget split, worker strategies   ◄── reads results ─┐   │
 │ spawn workers (Send fan-out), migrate elites, stop on budget or record │   │
 └───────┬──────────────────────┬──────────────────────┬──────────────────┘   │
         ▼                      ▼                      ▼                      │
  Worker 1 (subgraph)    Worker 2 (subgraph)    Worker k ...                  │
  select → prompt → LLM → check → sandbox → archive → reflect  (medha/discovery/loop.py nodes)
         │   ▲                                   │                            │
         │   └──── tool calls ───┐               ▼                            │
         │                       │        shared program archive ────────────┘
         ▼                       │        (islands; elites migrate between workers)
  LLM pool (LangChain chat models over our vLLM server: fast 4-8B for volume, 14-32B NF4 for depth;
            a bandit picks model x temperature x patch type by improvement per GPU-second)
                                 │
  Capability hub (LangChain tools; MCP servers through langchain-mcp-adapters):
     scorer / sandbox tool (medha.core.runner + Problem.evaluate)   archive query (best programs, lineage)
     skills: reusable strategy bundles (prompt fragment + tool), e.g. "Newton line search", "impose symmetry",
             "continuation in n", mined from what worked in earlier runs, each with its measured effect
     solvers: SAT / ILP / LP, sympy, exact arithmetic certifiers
     paper digests (research/digests): offline, no web
```

## Layers (each one usable without the one above it)

| layer | where | depends on |
|---|---|---|
| core: sandbox, program runner, vLLM backends, GRPO, statistics | `medha/core` | numpy, torch (GPU parts) |
| problems: exact scorers, records, hints | `medha/discovery/problems` | core |
| worker loop: nodes over one RunState, plain driver | `medha/discovery/loop.py` | problems, core |
| LangGraph worker graph, LangChain model pool | `medha/discovery/graph.py`, `llm.py` | worker loop + `langgraph`, `langchain-*` |
| capability hub: tools and MCP adapters, skills registry | `medha/hub/` (next) | LangChain tools, MCP |
| orchestrator: supervisor graph over workers | `medha/agents/` (next) | worker graph, hub |
| RL science: train / evaluate graphs that reuse the core and the hub | `medha/rlscience/` (after its digests) | core, hub |

## Rules that keep it a research system

- **Every capability can be switched off,** and a run records what it used. The paper's claims come from ablations:
  orchestrator vs single worker, hub tools on vs off, skills on vs off, each at equal LLM calls and GPU time. AlphaEvolve's
  own ablations say evolution and context matter most. An agent layer that adds cost without a measured gain is reported
  as such.
- **The exact scorer is the only judge.** No tool and no LLM can set a score. Tools may propose; the sandbox decides.
- **The cost ledger covers everything:** LLM calls, tokens, GPU-seconds, CPU-seconds and tool calls. "Beating
  AlphaEvolve" option (b) is measured in these units.
- **Offline by default.** Models are served locally; MCP servers run in the job. No third-party API is needed for a run.

## Build order

1. Done: problems, runner, worker loop, LangGraph driver, LangChain proposer (tests 246 passed; the LangGraph and
   LangChain tests run where the packages install).
2. vLLM model pool through LangChain plus a Kaggle canary rung: calibration on 6.2 with one worker.
3. The capability hub with the scorer and archive as LangChain tools, served as an MCP server; skills registry.
4. The orchestrator graph: k workers, elite migration, budget-aware stopping.
5. Ablations and the calibration decision (`research/DISCOVERY_PLAN.md`).
