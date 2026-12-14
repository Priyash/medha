"""Expert iteration over generations: does the model keep improving on its own verified experience?

    python scripts/run/run_selfteach.py --model Qwen/Qwen3-4B --seed 0 --generations 3 --first-cycles 20 --cycles 10 \\
        --depths 1 2 3 4 5 6 7 8 9 10 --out results/selfteach/qwen3-4b

Generation 1: a CPU replay of the open-ended loop with no LLM (the search and library alone) is the corpus; a LoRA
student is distilled from it (the 12 Dec compile-pilot). Generation g > 1: a CAC run with the latest student in the
loop, on the world continued from where the previous run ended (--world-offset), then a student distilled from the
base on every generation's solves so far. The frozen control gathers the same generations of experience with the
search alone, in the same worlds and cycles, and is distilled the same way. At the end one judge scores the base,
every student and the frozen control on the same fresh tasks of the final world (no library, no search, hidden
tests), so the generations are compared on one ruler.

Pre-registered (expert.selfteach_verdict): growth = the last generation beats the first by >= 0.05 overall;
compounding = the last generation beats the frozen control by >= 0.05. PASS needs both. A student that was
not promoted is still handed on (standard expert iteration); the judge shows every generation.

The generalisation study (14 Dec; `--uncovered 10 --dreams`, rungs selfteach5-s0/1/2): the 12 Dec run passed
overall, but its students solved 1-2 of the 30 judge tasks no corpus program computes, so the gain was recall of
what the search had found. Here the judge picks, per depth, 10 tasks no program of ANY corpus computes (the
students' and the frozen control's) and 4 that one does; a random-program student (`dreams`: as many programs
of the same lengths from the DSL's prior as the last generation's corpus holds) is judged with the rest; and
each generation's in-loop contribution (verified solves the student wrote, not the search) is recorded. The
decision is pooled over the three seeds by scripts/eval/selfteach_report.py.

MEDHA_DEADLINE (set by the GPU job) is respected: a generation starts only if it and the closing judge still fit.
Writes <out>/summary.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.compounding.expert import contribution, replay_record, selfteach_verdict


def shell(argv: list[str]) -> int:
    print("[selfteach] $ python " + " ".join(argv), flush=True)
    return subprocess.run([sys.executable, *argv], cwd=ROOT).returncode


def selfteach(a, run=shell, replay=replay_record, clock=time.time, deadline: float = float("inf")) -> dict:
    out, seed = Path(a.out), a.seed
    out.mkdir(parents=True, exist_ok=True)
    rec = lambda d: d / f"cac__s{seed}.json"
    summary = {"settings": {k: v for k, v in vars(a).items()}, "generations": [], "stopped": None}
    compile_args = ["--model", a.model, "--corpus", "experience", "--steps", str(a.steps), "--no-eval"]

    replay(out / "g1-replay", cycles=a.first_cycles, seed=seed)
    # only completed generations' records: the iterative arm's runs and the frozen control's (the search alone,
    # same worlds and cycles); generation 1 shares the no-LLM replay
    iterative, frozen = [rec(out / "g1-replay")], [rec(out / "g1-replay")]
    offset, adapter, students = a.first_cycles - 1, "", []
    for g in range(1, a.generations + 1):
        t, in_loop = clock(), None
        runs, controls, nxt_offset = iterative, frozen, offset
        if g > 1:
            left = deadline - t
            if left < (a.generation_min + a.reserve_min) * 60:
                summary["stopped"] = f"generation {g} skipped: {left / 60:.0f} min left before the deadline"
                break
            cac = out / f"g{g}-cac"
            rc = run(["scripts/run/run_cac.py", "--preset", a.preset, "--model", a.model, "--grammar", "growing",
                      "--seeds", str(seed), "--all-leads", "--open", "--arms", "cac", "--cycles", str(a.cycles),
                      "--world-offset", str(offset), *(["--adapter", adapter] if adapter else []), "--out", str(cac)])
            if rc != 0 or not rec(cac).exists():
                summary["stopped"] = f"generation {g}: the CAC run failed (exit {rc})"
                break
            replay(out / f"g{g}-frozen", cycles=a.cycles, seed=seed, world_offset=offset)
            runs, controls = iterative + [rec(cac)], frozen + [rec(out / f"g{g}-frozen")]
            nxt_offset = offset + a.cycles - 1
            try:      # what the student in the loop found itself, against the search alone on the same world
                in_loop = {"student_run": contribution(json.loads(rec(cac).read_text())),
                           "frozen_run": contribution(json.loads(rec(out / f"g{g}-frozen").read_text()))}
            except (OSError, ValueError, KeyError):
                in_loop = None
        comp = out / f"g{g}"
        rc = run(["scripts/run/run_compile.py", "--run", *map(str, runs), *compile_args, "--out", str(comp)])
        nxt = comp / "next_adapter.txt"
        if rc != 0 or not nxt.exists():
            summary["stopped"] = f"generation {g}: distillation failed (exit {rc})"
            break
        iterative, frozen, offset, adapter = runs, controls, nxt_offset, nxt.read_text().strip()
        students.append((f"g{g}", adapter))
        summary["generations"].append({"generation": g, "corpus_runs": len(runs), "world_reached": offset,
                                       "adapter": adapter, "minutes": round((clock() - t) / 60, 1),
                                       **({"in_loop": in_loop} if in_loop else {})})
    if len(frozen) > 1:
        comp = out / "frozen"
        rc = run(["scripts/run/run_compile.py", "--run", *map(str, frozen), *compile_args, "--out", str(comp)])
        if rc == 0 and (comp / "next_adapter.txt").exists():
            students.append(("frozen", (comp / "next_adapter.txt").read_text().strip()))
    if getattr(a, "dreams", False) and students:   # the random-program control, as large as the last corpus
        comp = out / "dreams"
        dreams_args = [x if x != "experience" else "dreams" for x in compile_args]
        rc = run(["scripts/run/run_compile.py", "--run", *map(str, iterative), *dreams_args, "--out", str(comp)])
        if rc == 0 and (comp / "next_adapter.txt").exists():
            students.append(("dreams", (comp / "next_adapter.txt").read_text().strip()))
    if students:   # judged where the last completed generation's world ended
        uncovered = getattr(a, "uncovered", 0)
        corpora = iterative + [r for r in frozen if r not in iterative] if uncovered else iterative
        select = (["--uncovered", str(uncovered), "--covered", str(a.judge_covered), "--pool", str(a.pool)]
                  if uncovered else ["--tasks", str(a.tasks)])
        rc = run(["scripts/eval/judge_students.py", "--world", str(iterative[-1]), "--model", a.model,
                  "--adapters", *[f"{n}={p}" for n, p in students], "--corpus", *map(str, corpora),
                  *select, "--k", str(a.k), "--depths", *map(str, a.depths),
                  *(["--engine", a.judge_engine] if getattr(a, "judge_engine", "hf") != "hf" else []),
                  "--out", str(out / "judge")])
        j = out / "judge" / "judge.json"
        if rc == 0 and j.exists():
            jd = json.loads(j.read_text())
            scores = jd["scores"]
            gens = [n for n, _ in students if n not in ("frozen", "dreams")]
            summary["scores"] = {n: {"overall": s["overall"], "reach": s["reach"], "by_depth": s["by_depth"]}
                                 for n, s in scores.items()}
            summary["verdict"] = selfteach_verdict(scores, gens, covered_flags=jd.get("covered") if uncovered else None)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--preset", default="kaggle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--first-cycles", type=int, default=20, help="cycles of generation 1's no-LLM replay")
    ap.add_argument("--cycles", type=int, default=10, help="cycles of each later generation's CAC run")
    ap.add_argument("--steps", type=int, default=200, help="distillation steps per student")
    ap.add_argument("--tasks", type=int, default=12, help="judge tasks per depth")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--depths", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--uncovered", type=int, default=0,
                    help="judge per depth this many tasks no corpus program computes (0: --tasks in order, 12 Dec)")
    ap.add_argument("--judge-covered", type=int, default=4, help="with --uncovered: covered tasks per depth")
    ap.add_argument("--pool", type=int, default=120, help="with --uncovered: fresh tasks drawn per depth")
    ap.add_argument("--dreams", action="store_true", help="also distil and judge the random-program control")
    ap.add_argument("--judge-engine", default="hf", choices=["hf", "vllm"],
                    help="the judge's engine (scripts/eval/judge_students.py --engine); vllm for 14B models")
    ap.add_argument("--generation-min", type=float, default=80, help="minutes a later generation needs")
    ap.add_argument("--reserve-min", type=float, default=150, help="minutes kept for the control and the judge")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = selfteach(a, deadline=float(os.environ.get("MEDHA_DEADLINE", "inf")))
    print("[selfteach] " + json.dumps({"stopped": s["stopped"], "verdict": s.get("verdict")}, default=str))


if __name__ == "__main__":
    main()
