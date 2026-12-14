"""Judge the base and every student of a multi-generation run on the same fresh tasks of one world.

    python scripts/judge_students.py --world results/selfteach/qwen3-4b/g3-cac/cac__s0.json --model Qwen/Qwen3-4B \
        --adapters g1=results/selfteach/qwen3-4b/g1/adapter g2=... frozen=... --depths 1 2 3 4 5 6 7 8 9 10 \
        --out results/selfteach/qwen3-4b/judge

The tasks are a stream the runs never used (expert.final_world) of the given run's world; each model writes a
solve() alone (no library, no search) and a solve counts only if it passes the hidden tests. One adapter is on the
GPU at a time (loaded onto the base, judged, unloaded). Writes <out>/judge.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding.backends import HFBackend
from medha.compounding.expert import covered, final_world, judge, merge_records, task_fingerprint
from medha.compounding.sandbox import Executor
from medha.compounding.solver import Solver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True, help="the run record whose final world the tasks come from")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", nargs="*", default=[], help="name=path pairs, judged after the base")
    ap.add_argument("--corpus", nargs="*", default=[], help="records whose solves define 'covered' (recall)")
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--depths", type=int, nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--prompts-per-call", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    record = json.loads(Path(args.world).read_text())
    tasks = final_world(record).batch([d for d in args.depths for _ in range(args.tasks)])
    backend = HFBackend(args.model)
    backend.prompts_per_call = args.prompts_per_call
    primitives = record["config"].get("llm_primitives", False)
    state = {"model": backend.model}

    def solver_for(model):
        b = HFBackend.from_model(model, backend.tok)
        b.prompts_per_call = args.prompts_per_call
        return Solver(b, Executor(), args.k, args.max_tokens, 0.8, primitives=primitives)

    def base():
        return solver_for(state["model"])

    def adapter(path):
        def make():
            from peft import PeftModel
            if hasattr(state["model"], "unload"):          # the previous adapter off the GPU first
                state["model"] = state["model"].unload()
            state["model"] = PeftModel.from_pretrained(state["model"], path).eval()
            return solver_for(state["model"])
        return make

    models = [("base", base)] + [(n, adapter(p)) for n, p in (a.split("=", 1) for a in args.adapters)]
    scores = judge(models, tasks, args.k)
    seen = covered(tasks, merge_records([json.loads(Path(r).read_text()) for r in args.corpus])) if args.corpus else None
    result = {"world": args.world, "model": args.model, "tasks": len(tasks), "tasks_fingerprint": task_fingerprint(tasks),
              "depths": args.depths, "k": args.k, "scores": scores, "covered": seen,
              "seconds": round(time.time() - t0), "settings": vars(args)}
    (out / "judge.json").write_text(json.dumps(result, indent=1, default=str))
    for n, r in scores.items():
        print(f"[judge] {n:8s} overall {r['overall']:.3f} reach {r['reach']} " +
              " ".join(f"d{d}:{v:.2f}" for d, v in r["by_depth"].items()), flush=True)


if __name__ == "__main__":
    main()
