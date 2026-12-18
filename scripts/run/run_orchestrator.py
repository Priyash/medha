"""Run the agent orchestrator (medha/orchestrator) on one problem: each round a dispatcher staffs the sub-agents the run's
state calls for (coders, a debugger, a strategist, a researcher, an analyst, the reviewer) within one budget, and writes
what it did and why.

    python scripts/run/run_orchestrator.py --problem 6.2 --scripted --generations 3 --out /tmp/o        # no GPU
    python scripts/run/run_orchestrator.py --problem 6.2 --model Qwen/Qwen3-8B --llm-calls 400 --target-gen-s 120 \
        --skills-dir results/skills --out results/orchestrator/x                                          # vLLM here
    python scripts/run/run_orchestrator.py --problem 6.2 --model Qwen/Qwen3-8B --server-url http://host:8000/v1 \
        --context-capacity 200000 --llm-calls 400 --out /tmp/o                                            # a server elsewhere
    ... --no-orchestrator          the ablation: one coder and the reviewer, nothing else, the same budget
    ... --disable debugger --disable researcher     switch single roles off
    ... --llm-plan                 the heavy model proposes each round's team (validated; the rules when it is invalid)

The model flags mirror scripts/run/run_discovery.py (its server start-up and gateway are reused): each --model gets a
local vLLM server unless --server-url names one, and every LLM call goes through the gateway, whose router picks the model.
The team size needs the server's KV-cache capacity: the memory planner's figure for a local server, --context-capacity
for an external one (without either, memory does not limit the team).

Writes into --out: state.json (the archive, after every round), best.json, report.json (the result: switches and disabled
roles, the coders' sizing rows with their inputs, each round's team with its reasons and every worker's report, the
ledger per role, the reviewer's certificate and marks, the librarian's skills, the config).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, str(Path(__file__).resolve().parent))

import run_discovery as rd  # noqa: E402

from medha.discovery.loop import LoopConfig  # noqa: E402
from medha.discovery.problems import PROBLEMS, get  # noqa: E402
from medha.orchestrator import Budget, DispatchConfig, Request, Switches, TeamConfig, run  # noqa: E402
from medha.orchestrator.team import kv_capacity_here  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--problem", required=True, choices=sorted(PROBLEMS))
    # the model, as in run_discovery.py
    ap.add_argument("--model", action="append", default=None, help='"hf-id" or "hf-id@heavy"; repeat for a pool')
    ap.add_argument("--server-url", action="append", default=None,
                    help="an OpenAI-compatible server already running (one per --model, in order): no local vLLM")
    ap.add_argument("--router", default="fixed", choices=["fixed", "rules", "bandit"])
    ap.add_argument("--temperatures", default="0.8")
    ap.add_argument("--scripted", action="store_true", help="a scripted model, no GPU: tests the pipeline only")
    ap.add_argument("--control", action="store_true", help="the seed-only control (needs --seed-program problem)")
    ap.add_argument("--driver", default="graph", choices=["graph", "plain"])
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    # each evolver's generation
    ap.add_argument("--generations", type=int, default=50, help="the most rounds (one generation each)")
    ap.add_argument("--islands", type=int, default=2)
    ap.add_argument("--children", type=int, default=2, help="children per island per evolver")
    ap.add_argument("--inspirations", type=int, default=2)
    ap.add_argument("--selection", default="weighted", choices=["weighted", "puct"])
    ap.add_argument("--seed-program", default="")
    ap.add_argument("--diff-prob", type=float, default=0.0)
    ap.add_argument("--budget-s", type=float, default=30.0)
    ap.add_argument("--smoke-s", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--hints", action="store_true")
    ap.add_argument("--reset-every", type=int, default=20)
    ap.add_argument("--reflect-every", type=int, default=0, help="the loop's own reflection (the analyst is the default)")
    ap.add_argument("--patience", type=int, default=0)
    # the budget (0: no cap)
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--llm-calls", type=int, default=0)
    ap.add_argument("--gpu-seconds", type=float, default=0)
    ap.add_argument("--cpu-seconds", type=float, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="wall clock")
    ap.add_argument("--reserve-min", type=float, default=10, help="minutes kept before MEDHA_DEADLINE for the report")
    # the team
    ap.add_argument("--max-agents", type=int, default=4, help="the cap on concurrent evolvers")
    ap.add_argument("--context-capacity", type=float, default=0, help="KV-cache tokens of an external server")
    ap.add_argument("--target-gen-s", type=float, default=0, help="seconds a generation should take (0: no limit)")
    ap.add_argument("--prior-tokens-per-call", type=float, default=3000)
    ap.add_argument("--analyst-every", type=int, default=2)
    ap.add_argument("--debug-fixes", type=int, default=0, help="fix requests a debugger sends a round (0: one coder's)")
    ap.add_argument("--low-valid", type=float, default=0.5, help="valid share below which a debugger is staffed")
    ap.add_argument("--plateau", type=int, default=3, help="flat generations that staff a strategist and a researcher")
    ap.add_argument("--llm-plan", action="store_true", help="the heavy model proposes the team (validated)")
    ap.add_argument("--digests-dir", default="", help="the researcher's digests (default: research/digests)")
    ap.add_argument("--skills-dir", default="", help="the librarian's directory (empty: no librarian)")
    # the ablations
    ap.add_argument("--no-orchestrator", action="store_true", help="one coder and the reviewer, no other role")
    ap.add_argument("--disable", action="append", default=[], help="switch a role off (repeatable)")
    ap.add_argument("--no-analyst", action="store_true")
    ap.add_argument("--no-librarian", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problem = get(a.problem)
    deadline = float(os.environ.get("MEDHA_DEADLINE") or 0)
    deadline = deadline - a.reserve_min * 60 if deadline else 0.0
    cfg = LoopConfig(islands=a.islands, children_per_island=a.children, inspirations=a.inspirations,
                     generations=a.generations, budget_s=a.budget_s, smoke_s=a.smoke_s,
                     workers=a.workers or os.cpu_count() or 2, hints=a.hints, reset_every=a.reset_every,
                     reflect_every=a.reflect_every, seed=a.seed, deadline=deadline, selection=a.selection,
                     diff_prob=a.diff_prob, patience=a.patience,
                     seed_programs=(problem.seed_program(),) if a.seed_program == "problem" else ())
    if a.seed_program == "problem" and not cfg.seed_programs[0]:
        sys.exit(f"problem {problem.key} has no seed program")
    if a.control and not cfg.seed_programs:
        sys.exit("--control reruns the seed program: give --seed-program problem")
    a.model = a.model or ["Qwen/Qwen3-4B"]
    models = rd.parse_models(a.model)
    servers, kv, gpus, used = [], a.context_capacity or None, 1, ""
    try:
        if a.control:
            from medha.discovery.propose import ControlProposer

            proposer, used = ControlProposer(cfg.seed_programs[0]), "control"
        elif a.scripted:
            from medha.discovery.propose import ScriptedProposer

            proposer = ScriptedProposer([rd.SCRIPTED.replace("STEP", s) for s in ("0.2", "0.05", "0.01")])
            used = "scripted"
        else:
            if a.server_url:
                if len(a.server_url) != len(models):
                    sys.exit("give one --server-url per --model")
                urls = a.server_url
            else:
                servers = rd.start_servers(models, out, a.max_model_len)
                urls = [srv.base + "/v1" for srv in servers]
                kv = kv or kv_capacity_here(models[0][0])
                gpus = max(1, len(servers))
            proposer, _ = rd.make_gateway(a, models, urls)
            used = "gateway"
        team = TeamConfig(max_agents=a.max_agents, kv_tokens=kv, max_answer_tokens=a.max_tokens,
                          prior_tokens_per_call=a.prior_tokens_per_call, target_gen_s=a.target_gen_s, gpus=gpus,
                          debug_fixes=a.debug_fixes, **({"digests_dir": a.digests_dir} if a.digests_dir else {}))
        dispatch = DispatchConfig(low_valid=a.low_valid, plateau=a.plateau, analyst_every=a.analyst_every,
                                  llm_plan=a.llm_plan)
        budget = Budget(a.tokens, a.llm_calls, a.gpu_seconds, a.cpu_seconds, a.minutes * 60)
        switches = Switches(not a.no_orchestrator, not a.no_analyst, not a.no_librarian, tuple(a.disable))
        req = Request(problem.key, budget, cfg, switches, team, a.skills_dir, run_id=f"{out.name}-{int(time.time())}",
                      dispatch=dispatch)
        res = run(req, proposer, save_to=out / "state.json", driver=a.driver)
        (out / "best.json").write_text(json.dumps(res.state.best_construction))
        rep = {**res.to_dict(), "proposer": used, "models": a.model, "config": vars(a)}
        if hasattr(proposer, "ledger"):
            rep["gateway"] = proposer.ledger()
        (out / "report.json").write_text(json.dumps(rep, indent=1, allow_nan=True, default=str))
        print(f"[orchestrator] best {res.best_value:.6g} (prior {problem.prior_best}, record {problem.best_known}); "
              f"stopped: {res.stop_reason}; marks: {res.marks}", flush=True)
    finally:
        for srv in servers:
            srv.close()


if __name__ == "__main__":
    main()
