"""Judge a base model and its students on the external yardstick, BIG-bench `list_functions` (medha.compounding.benchmarks).

    python scripts/eval/bench_listfn.py --data data/list_functions --model Qwen/Qwen3-14B \\
        --adapters g1=results/selfteach/qwen3-14b-g3-s1/g1/adapter g3=... --engine vllm --out results/listfn/qwen3-14b

Each model writes a solve() from the shown pairs alone (no library, no search: most of these functions are outside the DSL)
and a solve counts only if it passes the hidden pairs in the sandbox. Every model sees the same tasks (a fixed split), so
students are compared with their base task by task: exact two-sided sign test on the tasks exactly one of the two solves.
The placement (precision) is recorded. Writes <out>/listfn.json.
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from medha.compounding.benchmarks import list_function_tasks, load_list_functions  # noqa: E402
from medha.compounding.expert import judge, task_fingerprint  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.solver import Solver  # noqa: E402
from medha.stats import sign_test  # noqa: E402


def models_for(args):
    """(name, make_solver) pairs on the chosen engine, and the engine's placement."""
    pairs = [a.split("=", 1) for a in args.adapters]
    if args.engine == "vllm":
        from medha.compounding.backends import VLLMBackend

        eng = VLLMBackend(args.model, lora_slots=bool(pairs), max_model_len=4096)   # LoRA kernels only with students

        def served(path):
            def make():
                eng.use_adapter(path)
                return Solver(eng, Executor(), args.k, args.max_tokens, 0.8)
            return make
        return [("base", served(None))] + [(n, served(p)) for n, p in pairs], eng.placement
    from medha.compounding.backends import HFBackend

    hf = HFBackend(args.model)
    hf.prompts_per_call = 2
    state = {"model": hf.model}

    def solver():
        b = HFBackend.from_model(state["model"], hf.tok)
        b.prompts_per_call = 2
        return Solver(b, Executor(), args.k, args.max_tokens, 0.8)

    def adapter(path):
        def make():
            from peft import PeftModel
            if hasattr(state["model"], "unload"):
                state["model"] = state["model"].unload()
            state["model"] = PeftModel.from_pretrained(state["model"], path).eval()
            return solver()
        return make
    return [("base", solver)] + [(n, adapter(p)) for n, p in pairs], hf.placement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/list_functions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", nargs="*", default=[], help="name=path pairs, judged after the base")
    ap.add_argument("--engine", default="vllm", choices=["hf", "vllm"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--shown", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N functions only (0: all)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fns = load_list_functions(args.data)
    if not fns:
        sys.exit(f"no list_functions data under {args.data}: run scripts/infra/fetch_list_functions.py")
    tasks = list_function_tasks(fns, shown=args.shown)
    if args.limit:
        tasks = tasks[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    models, placement = models_for(args)
    scores = judge(models, tasks, args.k)
    tests = {n: sign_test(scores[n]["solved"], scores["base"]["solved"]) for n in scores if n != "base"}
    result = {"benchmark": "list_functions", "model": args.model, "tasks": len(tasks),
              "tasks_fingerprint": task_fingerprint(tasks), "k": args.k, "shown": args.shown,
              "names": [t.uid for t in tasks], "scores": {n: {"overall": s["overall"], "solved": s["solved"]}
                                                          for n, s in scores.items()},
              "vs_base": tests, "placement": dataclasses.asdict(placement) if placement else None,
              "seconds": round(time.time() - t0), "settings": vars(args)}
    (out / "listfn.json").write_text(json.dumps(result, indent=1, default=str))
    for n, s in scores.items():
        extra = f"  vs base {tests[n]['wins']}/{tests[n]['losses']} p={tests[n]['p']:.3f}" if n in tests else ""
        print(f"[listfn] {n:8s} pass@{args.k} {s['overall']:.3f}{extra}", flush=True)


if __name__ == "__main__":
    main()
