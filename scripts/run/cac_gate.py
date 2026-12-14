"""Capability gate: is the base model strong enough for CAC at all? Run this BEFORE the experiment.

Self-improvement loops only work above a capability threshold (the 0.6B pilot solved 0/48). The gate samples
k solutions for each of N sealed tasks per depth and reports pass@k (unbiased estimator, Chen et al. 2021).
Pre-registered rule (docs/experiments/CAC_STAGE1.md): proceed only if pass@64 >= 0.20 on the sealed depths;
if pass@64 < 0.10 even for a 4B-class model, recalibrate the task suite, not the loop.

    python scripts/run/cac_gate.py --preset mac --k 64 --tasks 20
    python scripts/run/cac_gate.py --preset colab --k 64 --tasks 50
"""

import argparse
import dataclasses
from collections import Counter
import json
import random
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding import PRESETS  # noqa: E402
from medha.compounding.backends import make_backend  # noqa: E402
from medha.compounding.dsl import TaskGenerator  # noqa: E402
from medha.compounding.library import Library, reasoning_state, solution_source  # noqa: E402
from medha.compounding.presets import with_thinking  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.solver import Solver, rejection_reason  # noqa: E402

PROCEED, RECALIBRATE = 0.20, 0.10


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def paired(base: dict, think_tasks: dict, think_solved: dict, n_boot: int = 4000) -> dict:
    """Thinking against the baseline gate on the SAME tasks (same seed, stream and sizes; checked by the tasks'
    hidden programs): per task, solved by either, both, or neither. The exact two-sided sign test counts only the
    tasks one arm solved and the other did not; the bootstrap CI is over tasks."""
    if base.get("task_ids") is None:
        raise SystemExit("the baseline gate result has no task_ids (made before 10 Dec): rerun it")
    diffs, only_think, only_base, both, neither = [], 0, 0, 0, 0
    for d, ids in think_tasks.items():
        b_ids, b_counts = base["task_ids"].get(str(d)), base["per_task"].get(str(d))
        if b_ids != ids:
            raise SystemExit(f"depth {d}: the baseline gate saw other tasks; it must use the same seed and stream")
        for (n, c), t in zip(b_counts, think_solved[d]):
            b = c > 0
            both, neither = both + (b and t), neither + (not b and not t)
            only_think, only_base = only_think + (t and not b), only_base + (b and not t)
            diffs.append(int(t) - int(b))
    m = only_think + only_base
    tail = sum(comb(m, i) for i in range(min(only_think, only_base) + 1)) / 2 ** m if m else 1.0
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"baseline": base.get("model"), "baseline_thinking": base.get("thinking"), "tasks": len(diffs),
            "solved_by_thinking_only": only_think, "solved_by_baseline_only": only_base,
            "solved_by_both": both, "solved_by_neither": neither,
            "solve_rate_difference": sum(diffs) / len(diffs),
            "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
            "sign_test_p": min(1.0, 2 * tail),
            "significant": min(1.0, 2 * tail) < 0.05 and only_think > only_base}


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
    ap.add_argument("--examples", type=int, default=4, help="examples shown per task (open-ended runs show 8)")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="override the answer budget (a non-thinking baseline should rarely be cut off)")
    ap.add_argument("--baseline", default=None, metavar="GATE_JSON",
                    help="a gate result on the same tasks (e.g. the same model without thinking): adds a paired "
                         "comparison with an exact sign test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    if args.model:
        cfg = dataclasses.replace(cfg, model=args.model)
    if args.thinking:
        cfg = with_thinking(cfg)
    if args.max_tokens:
        cfg = dataclasses.replace(cfg, max_tokens=args.max_tokens)
    base = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    backend = make_backend(cfg.backend, cfg.model, **cfg.backend_kwargs)
    solver = Solver(backend, Executor(), args.k, cfg.max_tokens, cfg.temperature,
                    reveal_reference=cfg.backend == "scripted", primitives=args.primitives)
    gen = TaskGenerator(1000 * args.seed + 3, grammar=args.grammar, grammar_seed=args.seed,  # seed's sealed stream
                        irreducible=args.irreducible, depth_cap=args.depth_cap, n_examples=args.examples)
    empty = Library()
    by_depth, counts, rejections, task_ids, solved, diag = {}, {}, {}, {}, {}, {}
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
                  "examples": args.examples, "seed": args.seed,
                  "pass_at_k": by_depth, "overall": overall, "verdict": verdict, "per_task": counts,
                  # why the failing completions failed, per depth (no solve(), wrong output, a forbidden construct...)
                  "rejections": {d: dict(c.most_common()) for d, c in rejections.items()},
                  # did reasoning close, get cut off (and forced to answer), or carry no tags; how long were answers
                  "diagnostics": diag, "task_ids": task_ids,
                  "partial": not final, "depths_done": list(by_depth), "depths": depths,
                  "rule": f"proceed if pass@k >= {PROCEED}; recalibrate if < {RECALIBRATE}"}
        if base is not None and by_depth:
            result["paired"] = paired(base, {d: task_ids[d] for d in by_depth}, solved)
        part = out.with_name(out.name + ".part")
        part.write_text(json.dumps(result, indent=1))
        part.replace(out)
        return overall, verdict

    for d in depths:
        scores, counts[d], solved[d] = [], [], []
        tasks = gen.batch([d] * args.tasks)
        task_ids[d] = [" | ".join(str(s) for s in t.steps) for t in tasks]
        batches = backend.generate_batch([solver.prompt(t, empty) for t in tasks], args.k, cfg.max_tokens, cfg.temperature)
        why = rejections[d] = Counter()
        states, lengths, forced = Counter(), [], 0
        for task, comps in zip(tasks, batches):
            correct = 0
            for comp in comps:
                states[reasoning_state(comp.text)] += 1
                lengths.append(comp.output_tokens)
                forced += bool(getattr(comp, "forced", False))
                program = solution_source(comp.text)
                src, names = solver.library_source(empty)
                verdict = solver.executor.verify(program, task.examples + task.tests, src, names) if program else None
                if verdict is not None and verdict.ok:
                    correct += 1
                else:
                    why[rejection_reason(program is not None, verdict.reason if verdict else "",
                                         reasoning_state(comp.text) == "cut_off")] += 1
            scores.append(pass_at_k(len(comps), correct, min(args.k, len(comps))))
            counts[d].append([len(comps), int(correct)])   # [samples, correct] per task: any pass@j, j <= k
            solved[d].append(correct > 0)
        lengths.sort()
        diag[d] = {"reasoning": dict(states), "forced_to_answer": forced,
                   "output_tokens": {"mean": round(sum(lengths) / max(1, len(lengths))),
                                     "p50": lengths[len(lengths) // 2] if lengths else 0,
                                     "p90": lengths[int(0.9 * len(lengths))] if lengths else 0,
                                     "share_at_cap": sum(x >= cfg.max_tokens for x in lengths) / max(1, len(lengths))}}
        by_depth[d] = sum(scores) / len(scores)
        print(f"depth {d}: pass@{args.k} = {by_depth[d]:.3f}  ({args.tasks} tasks)  failures: "
              f"{dict(why.most_common(5))}  reasoning: {dict(states)} forced {forced}", flush=True)
        write(final=False)
    overall, verdict = write(final=True)
    print(f"overall pass@{args.k} = {overall:.3f} -> {verdict}")
    if base is not None:
        pr = json.loads(out.read_text())["paired"]
        print(f"against {pr['baseline']} (thinking={pr['baseline_thinking']}) on the same {pr['tasks']} tasks: "
              f"{pr['solve_rate_difference']:+.3f} solved share [{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}], "
              f"{pr['solved_by_thinking_only']} solved only with thinking, {pr['solved_by_baseline_only']} only "
              f"without, sign test p = {pr['sign_test_p']:.3g}")

if __name__ == "__main__":
    main()
