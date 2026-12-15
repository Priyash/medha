"""Run the discovery loop on one problem with an open model served by a local vLLM server (or a scripted model on a CPU).

    python scripts/run/run_discovery.py --problem 6.2 --model Qwen/Qwen3-4B --generations 60 --hints --out results/discovery/x
    python scripts/run/run_discovery.py --problem 6.2 --scripted --generations 2 --out /tmp/d      # the pipeline, no GPU

The vLLM server runs on this machine (127.0.0.1) and speaks the OpenAI API. The model pool is LangChain's ChatOpenAI over
it, and the loop is the LangGraph graph (medha/discovery/graph.py). Without those packages it falls back to the standard
library client and the plain driver, which run the same nodes, and the report records which ran.

Writes into --out:
  - state.json: every program, saved after each generation (a rerun with the same --out resumes from it);
  - best.json: the best construction;
  - report.json: the record check, the exact certificate, history and cost ledger;
  - vllm-server.log.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.loop import Loop, LoopConfig  # noqa: E402
from medha.discovery.problems import PROBLEMS, get  # noqa: E402
from medha.discovery.state import RunState  # noqa: E402

SCRIPTED = '''
import numpy as np, time

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    def r(x):
        return 2 * len(x) * np.convolve(x, x).max() / x.sum() ** 2
    cur, t0 = r(a), time.time()
    while time.time() - t0 < budget_s:
        b = np.clip(a + STEP * rng.standard_normal(len(a)), 0, None)
        if b.sum() > 0 and r(b) < cur:
            a, cur = b, r(b)
    return a.tolist()
'''


def start_server(model: str, out: Path, max_model_len: int):
    """A vLLM server for `model` on this machine's GPUs, placed by the memory planner (16-bit, or NF4 if it must)."""
    from medha.compute.memory import placement_for
    from medha.core.device import cuda_native_bf16
    from medha.core.rollout_server import RolloutServer

    p = placement_for(model)
    srv = RolloutServer(model, memory=0.88, max_model_len=max_model_len, enable_lora=False,
                        tensor_parallel=p.vllm_tp if p is not None else 1,
                        quantization="bitsandbytes" if p is not None and p.quantized else None,
                        dtype="auto" if cuda_native_bf16() else "half", log=str(out / "vllm-server.log"))
    print(f"[discovery] starting vLLM for {model} ({p.weights if p else '16bit'}, tp={srv.tensor_parallel})", flush=True)
    return srv.start()


def make_proposer(a, base_url: str):
    """LangChain over the local server, or the standard-library client if LangChain is not installed."""
    try:
        from medha.discovery.llm import LangChainProposer, local_vllm

        chat = local_vllm(a.model, base_url=base_url, temperature=a.temperature, max_tokens=a.max_tokens)
        return LangChainProposer(chat, name=a.model), "langchain"
    except ImportError:
        from medha.discovery.propose import ChatServerProposer

        return ChatServerProposer(a.model, base_url, a.temperature, a.max_tokens), "stdlib"


def run_loop(loop: Loop, state, save_to: Path, driver: str):
    if driver == "graph":
        try:
            from medha.discovery import graph

            return graph.run(loop, state, save_to=save_to), "langgraph"
        except ImportError:
            print("[discovery] langgraph is not installed: the plain driver runs the same nodes", flush=True)
    return loop.run(state, save_to=save_to), "plain"


def report(problem, st: RunState, a, used: dict, seconds: float) -> dict:
    kids = [p for p in st.programs if p.patch not in ("seed", "migrant")]
    rep = {"problem": problem.key, "title": problem.title, "direction": problem.direction, "model": a.model,
           "hints": a.hints, "seed": a.seed, **used, "best_value": st.best_value, "prior_best": problem.prior_best,
           "best_known": problem.best_known, "beats_prior": problem.beats(st.best_value, problem.prior_best),
           "beats_record": problem.beats(st.best_value), "generations": st.generation, "programs": len(kids),
           "valid_share": sum(p.valid for p in kids) / max(1, len(kids)), "ledger": vars(st.ledger),
           "history": st.history, "seconds": round(seconds), "config": {k: v for k, v in vars(a).items()}}
    certify = getattr(sys.modules[type(problem).__module__], "certify", None)
    if certify is not None and st.best_construction is not None:
        try:
            exact = certify(st.best_construction)
            rep["certified"] = {"exact": str(exact), "value": float(exact)}
        except ValueError as e:
            rep["certified"] = {"skipped": str(e)}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--problem", required=True, choices=sorted(PROBLEMS))
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--scripted", action="store_true", help="a scripted model, no GPU: tests the pipeline only")
    ap.add_argument("--driver", default="graph", choices=["graph", "plain"])
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--islands", type=int, default=4)
    ap.add_argument("--children", type=int, default=4, help="children per island per generation")
    ap.add_argument("--inspirations", type=int, default=2)
    ap.add_argument("--budget-s", type=float, default=30.0, help="each program's full search budget")
    ap.add_argument("--smoke-s", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=0, help="programs evaluated at once (0: the CPU count)")
    ap.add_argument("--hints", action="store_true", help="include the expert hints from the problem's source")
    ap.add_argument("--reset-every", type=int, default=20)
    ap.add_argument("--reflect-every", type=int, default=5)
    ap.add_argument("--max-llm-calls", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--reserve-min", type=float, default=10, help="minutes kept before MEDHA_DEADLINE for the report")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problem = get(a.problem)
    deadline = float(os.environ.get("MEDHA_DEADLINE") or 0)
    cfg = LoopConfig(islands=a.islands, children_per_island=a.children, inspirations=a.inspirations,
                     generations=a.generations, budget_s=a.budget_s, smoke_s=a.smoke_s,
                     workers=a.workers or os.cpu_count() or 2, hints=a.hints, reset_every=a.reset_every,
                     reflect_every=a.reflect_every, max_llm_calls=a.max_llm_calls, seed=a.seed,
                     deadline=deadline - a.reserve_min * 60 if deadline else 0.0)
    server, t0 = None, time.time()
    try:
        if a.scripted:
            from medha.discovery.propose import ScriptedProposer

            proposer, used = ScriptedProposer([SCRIPTED.replace("STEP", s) for s in ("0.2", "0.05", "0.01")]), "scripted"
        else:
            server = start_server(a.model, out, a.max_model_len)
            proposer, used = make_proposer(a, server.base + "/v1")
        loop = Loop(problem, proposer, cfg)
        state_path = out / "state.json"
        st = RunState.load(state_path) if state_path.exists() else None
        if st is not None:
            print(f"[discovery] resuming at generation {st.generation} from {state_path}", flush=True)
        st, driver = run_loop(loop, st, state_path, a.driver)
        (out / "best.json").write_text(json.dumps(st.best_construction))
        rep = report(problem, st, a, {"proposer": used, "driver": driver}, time.time() - t0)
        (out / "report.json").write_text(json.dumps(rep, indent=1, allow_nan=True))
        print(f"[discovery] best {st.best_value:.6g} (prior {problem.prior_best}, record {problem.best_known}); "
              f"beats prior: {rep['beats_prior']}, beats record: {rep['beats_record']}", flush=True)
    finally:
        if server is not None:
            server.close()


if __name__ == "__main__":
    main()
