"""Capability gate: is the base model strong enough for CAC at all? Run this BEFORE the experiment.

Self-improvement loops only work above a capability threshold (the 0.6B pilot solved 0/48). The gate samples
k solutions for each of N sealed tasks per depth and reports pass@k (unbiased estimator, Chen et al. 2021).
Pre-registered rule (docs/experiments/CAC_STAGE1.md): proceed only if pass@64 >= 0.20 on the sealed depths;
if pass@64 < 0.10 even for a 4B-class model, recalibrate the task suite, not the loop.

    python scripts/cac_gate.py --preset mac --k 64 --tasks 20
    python scripts/cac_gate.py --preset colab --k 64 --tasks 50
"""

import argparse
import dataclasses
from collections import Counter
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding import PRESETS  # noqa: E402
from medha.compounding.backends import make_backend  # noqa: E402
from medha.compounding.dsl import TaskGenerator  # noqa: E402
from medha.compounding.library import Library, parse_functions  # noqa: E402
from medha.compounding.presets import with_thinking  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.solver import Solver, rejection_reason  # noqa: E402

PROCEED, RECALIBRATE = 0.20, 0.10


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--tasks", type=int, default=20, help="sealed tasks per depth")
    ap.add_argument("--depths", nargs="*", type=int, default=None, help="default: the preset's sealed depths")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thinking", action="store_true",
                    help="Qwen3 thinking mode: reason before answering (4,096-token answers, temperature 0.6)")
    ap.add_argument("--grammar", default="iid", choices=["iid", "latent", "growing"],
                    help="the sealed stream's grammar (default iid, as pre-registered); an open-ended run's gate "
                         "should measure the stream that run faces (growing)")
    ap.add_argument("--irreducible", action="store_true",
                    help="only tasks no shorter program solves (honest depth, as in open-ended runs)")
    ap.add_argument("--depth-cap", type=int, default=5, help="with --irreducible: steps checked exactly")
    ap.add_argument("--primitives", action="store_true",
                    help="the DSL's primitives are helpers the model may call (as in open-ended runs)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    if args.model:
        cfg = dataclasses.replace(cfg, model=args.model)
    if args.thinking:
        cfg = with_thinking(cfg)
    backend = make_backend(cfg.backend, cfg.model, **cfg.backend_kwargs)
    solver = Solver(backend, Executor(), args.k, cfg.max_tokens, cfg.temperature,
                    reveal_reference=cfg.backend == "scripted", primitives=args.primitives)
    gen = TaskGenerator(1000 * args.seed + 3, grammar=args.grammar, grammar_seed=args.seed,  # seed's sealed stream
                        irreducible=args.irreducible, depth_cap=args.depth_cap)
    empty = Library()
    by_depth, counts, rejections = {}, {}, {}
    depths = args.depths or list(cfg.sealed_depths)
    out = Path(args.out or f"results/cac/gate_{args.preset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    def write(final: bool) -> tuple[float, str]:
        """The result so far, replaced atomically after every depth: on 9 Dec a thinking-mode gate was killed at
        the session limit before its only write, and three of its depths were lost with the fourth. A partial
        result's verdict is PARTIAL, which never lets an open-ended run proceed (run_cac --require-gate)."""
        overall = sum(by_depth.values()) / len(by_depth) if by_depth else 0.0
        if not final:
            verdict = f"PARTIAL: {len(by_depth)} of {len(depths)} depths done"
        else:
            verdict = ("PROCEED" if overall >= PROCEED else
                       "RECALIBRATE the task suite" if overall < RECALIBRATE else "BORDERLINE: use a larger base model")
        result = {"preset": args.preset, "model": cfg.model, "k": args.k, "tasks_per_depth": args.tasks,
                  "thinking": args.thinking, "max_tokens": cfg.max_tokens, "temperature": cfg.temperature,
                  "grammar": args.grammar, "irreducible": args.irreducible, "primitives": args.primitives,
                  "pass_at_k": by_depth, "overall": overall, "verdict": verdict, "per_task": counts,
                  # why the failing completions failed, per depth (no solve(), wrong output, a forbidden construct...)
                  "rejections": {d: dict(c.most_common()) for d, c in rejections.items()},
                  "partial": not final, "depths_done": list(by_depth), "depths": depths,
                  "rule": f"proceed if pass@k >= {PROCEED}; recalibrate if < {RECALIBRATE}"}
        part = out.with_name(out.name + ".part")
        part.write_text(json.dumps(result, indent=1))
        part.replace(out)
        return overall, verdict

    for d in depths:
        scores, counts[d] = [], []
        tasks = gen.batch([d] * args.tasks)
        batches = backend.generate_batch([solver.prompt(t, empty) for t in tasks], args.k, cfg.max_tokens, cfg.temperature)
        why = rejections[d] = Counter()
        for task, comps in zip(tasks, batches):
            correct = 0
            for comp in comps:
                fns = [src for name, src in parse_functions(comp.text) if name == "solve"]
                src, names = solver.library_source(empty)
                verdict = solver.executor.verify(fns[0], task.examples + task.tests, src, names) if fns else None
                if verdict is not None and verdict.ok:
                    correct += 1
                else:
                    why[rejection_reason(bool(fns), verdict.reason if verdict else "")] += 1
            scores.append(pass_at_k(len(comps), correct, min(args.k, len(comps))))
            counts[d].append([len(comps), int(correct)])   # [samples, correct] per task: any pass@j, j <= k
        by_depth[d] = sum(scores) / len(scores)
        print(f"depth {d}: pass@{args.k} = {by_depth[d]:.3f}  ({args.tasks} tasks)  failures: "
              f"{dict(why.most_common(5))}", flush=True)
        write(final=False)
    overall, verdict = write(final=True)
    print(f"overall pass@{args.k} = {overall:.3f} -> {verdict}")

if __name__ == "__main__":
    main()
