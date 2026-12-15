"""Signal census: how much learning signal does a base model give the self-play loop? (15 Dec 2026; registered in UNBOUNDED 21e)

    python scripts/eval/census.py --model Qwen/Qwen3-4B --seed 1 --external data/list_functions --out results/census/qwen3-4b
    python scripts/eval/census.py compare results/census/*/census.json

The registered 8.5-hour arms learn only from groups of answers whose rewards differ (a group of 8 answers with equal rewards has zero
gradient). The 14 Dec canary saw 3-4 of 5 groups flat, from 15 groups. This measures it properly before any arm is launched, without
training: the base samples k = 16 answers a task at the training temperature, every answer is scored with the study's own graded
reward in the study's sandbox, and each task's 16 answers are split into two groups of 8 (the study's group size).

  world        32 tasks at each depth 1-10 of the study's own world (seed's grammar, round 0)
  list_functions   the 250 BIG-bench functions: per-function pass rate, parse rate, and the learnable share on DEV (odd ids) and TEST (even)

Statistics (registered before any data):
  I_d      share of groups at depth d that are not flat (all 8 graded rewards equal)
  I_loop   mean I_d over the depths the loop would choose (the SelfPlay._depths rule applied to the census pass rates, band 0.1-0.5)
  verdict  STARVED if I_loop < 0.30 (a flat share >= 0.70: the study's own "starved" line), MARGINAL below 0.50, else OK
  headroom list_functions DEV learnable share (pass rate in 0.1-0.5) below 0.10 means the yardstick has little room for this base
Writes <out>/census.json (every per-task reward list, so later runs can reuse it as the base measurement) and <out>/census.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

G = 8                  # the study's group size
LO, HI = 0.1, 0.5      # the study's learnability band (arms grpo-world-v2 and grpo-anchored)
STARVED, MARGINAL = 0.30, 0.50
DEPTHS = tuple(range(1, 11))


def flat(group: list[float]) -> bool:
    return max(group) - min(group) < 1e-9


def groups_of(rewards: list[float], g: int = G) -> list[list[float]]:
    return [rewards[i:i + g] for i in range(0, len(rewards) - g + 1, g)]


def informative_share(per_task: list[list[float]], g: int = G) -> float:
    groups = [x for r in per_task for x in groups_of(r, g)]
    return sum(not flat(x) for x in groups) / len(groups) if groups else 0.0


def pass_rate(rewards: list[float]) -> float:
    return sum(x >= 1.0 for x in rewards) / max(1, len(rewards))


def loop_depths(p_by_depth: dict[int, float], lo: float = LO, hi: float = HI) -> list[int]:
    """The depths SelfPlay._depths would train on, given each depth's pass rate (tested equal to it)."""
    band = [d for d, p in p_by_depth.items() if lo <= p <= hi]
    top = max((d for d, p in p_by_depth.items() if p > hi), default=0)
    return sorted(set(band + [top + 1, max(1, top)])) or [1, 2]


def verdict(i_loop: float) -> str:
    return "STARVED" if i_loop < STARVED else "MARGINAL" if i_loop < MARGINAL else "OK"


def split_of(uid: str) -> str:
    digits = re.sub(r"\D", "", uid)
    return "dev" if digits and int(digits) % 2 == 1 else "test"


def world_table(rewards: dict[int, list[list[float]]]) -> dict:
    return {d: {"tasks": len(rs), "p": sum(pass_rate(r) for r in rs) / max(1, len(rs)), "informative": informative_share(rs)}
            for d, rs in sorted(rewards.items())}


def world_verdict(table: dict) -> dict:
    p = {d: row["p"] for d, row in table.items()}
    chosen = [d for d in loop_depths(p) if d in table] or [d for d in (1, 2) if d in table]
    i_loop = sum(table[d]["informative"] for d in chosen) / max(1, len(chosen))
    early = [table[d]["informative"] for d in (1, 2) if d in table]
    return {"loop_depths": chosen, "i_loop": i_loop, "i_early": sum(early) / max(1, len(early)),
            "i_best": max((row["informative"] for row in table.values()), default=0.0), "verdict": verdict(i_loop)}


def listfn_summary(rewards: dict[str, list[float]], parsed: dict[str, float], split: str = "all") -> dict:
    uids = [u for u in sorted(rewards) if split == "all" or split_of(u) == split]
    p = [pass_rate(rewards[u]) for u in uids]
    n = max(1, len(uids))
    return {"functions": len(uids), "mean_pass": sum(p) / n, "learnable": sum(LO <= x <= HI for x in p) / n,
            "hopeless": sum(x == 0 for x in p) / n, "saturated": sum(x > 0.9 for x in p) / n,
            "informative": informative_share([rewards[u] for u in uids]),
            "parse_rate": sum(parsed.get(u, 0.0) for u in uids) / n}


def sample_rewards(solver, tasks, k: int, workers: int = 4) -> tuple[list[list[float]], list[float]]:
    """Per task: k graded rewards (the study's reward: 1.0 for a full pass, else the share of hidden tests passed) and the share of
    the k answers with an extractable solve(). Every answer is scored: the solver's own attempt stops at the first pass."""
    from medha.compounding.library import Library, solution_source
    from medha.compounding.proposer import graded_reward

    empty = Library()
    src, names = solver.library_source(empty)
    prompts = [solver.prompt(t, empty) for t in tasks]
    batches = solver.backend.generate_batch(prompts, k, solver.max_tokens, solver.temperature)
    jobs = [(i, c.text) for i, comps in enumerate(batches) for c in comps]

    def score(job):
        i, text = job
        return graded_reward(solver.executor, tasks[i], text, src, names), int(solution_source(text) is not None)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        scored = list(ex.map(score, jobs))
    rewards, parsed = [[] for _ in tasks], [0] * len(tasks)
    for (i, _), (r, ok) in zip(jobs, scored):
        rewards[i].append(r)
        parsed[i] += ok
    return rewards, [p / max(1, k) for p in parsed]


def report_lines(c: dict) -> list[str]:
    w, lf = c["world_verdict"], c.get("listfn", {})
    lines = [f"# Signal census: {c['model']} (seed {c['seed']}, k = {c['k']}, T = {c['temperature']}, groups of {G})", "",
             "| depth | tasks | pass rate | informative groups |", "| --- | --- | --- | --- |"]
    lines += [f"| {d} | {r['tasks']} | {r['p']:.3f} | {r['informative']:.3f} |" for d, r in c["world"].items()]
    lines += ["", (f"The loop would train on depths {w['loop_depths']}: I_loop = **{w['i_loop']:.3f}** (flat share {1 - w['i_loop']:.3f}); "
                   f"first-round depths 1-2: {w['i_early']:.3f}; best depth {w['i_best']:.3f}."), "",
              f"**Verdict: {w['verdict']}** (STARVED below {STARVED}, MARGINAL below {MARGINAL})", ""]
    if lf:
        lines += ["| list_functions | functions | mean pass | learnable (0.1-0.5) | hopeless (0) | saturated (>0.9) | informative groups | parse rate |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name in ("dev", "test", "all"):
            r = lf[name]
            lines.append(f"| {name} | {r['functions']} | {r['mean_pass']:.3f} | {r['learnable']:.3f} | {r['hopeless']:.3f} | "
                         f"{r['saturated']:.3f} | {r['informative']:.3f} | {r['parse_rate']:.3f} |")
        low = lf["dev"]["learnable"] < 0.10
        lines += ["", "**Headroom: " + ("LOW** (under 10% of DEV functions are learnable for this base)" if low else "ok** (DEV learnable share at least 10%)")]
    return lines


def run(a) -> dict:
    from medha.compounding.benchmarks import list_function_tasks, load_list_functions
    from medha.compounding.dsl import TaskGenerator
    from medha.compounding.sandbox import Executor
    from medha.compounding.solver import Solver

    t0 = time.time()
    if a.engine == "vllm":
        from medha.compounding.backends import VLLMBackend
        backend = VLLMBackend(a.model, max_model_len=4096)
    else:
        from medha.compounding.backends import HFBackend
        backend = HFBackend(a.model)
        backend.prompts_per_call = 2
    solver = Solver(backend, Executor(), a.k, a.max_tokens, a.temperature)
    gen = TaskGenerator(1000 * a.seed + 3, grammar="growing", grammar_seed=a.seed)
    tasks = [(d, gen.task(d)) for d in DEPTHS for _ in range(a.world_per_depth)]
    rewards, _ = sample_rewards(solver, [t for _, t in tasks], a.k, a.workers)
    by_depth: dict[int, list[list[float]]] = {}
    for (d, _), r in zip(tasks, rewards):
        by_depth.setdefault(d, []).append(r)
    table = world_table(by_depth)
    out = {"model": a.model, "seed": a.seed, "k": a.k, "temperature": a.temperature, "group": G,
           "placement": dataclasses.asdict(backend.placement) if getattr(backend, "placement", None) else None,
           "world": table, "world_verdict": world_verdict(table), "per_task": {"world": {str(d): rs for d, rs in by_depth.items()}}}
    if a.external:
        fns = list_function_tasks(load_list_functions(a.external))
        fr, fp = sample_rewards(solver, fns, a.k, a.workers)
        r_by, p_by = {t.uid: r for t, r in zip(fns, fr)}, {t.uid: p for t, p in zip(fns, fp)}
        out["listfn"] = {s: listfn_summary(r_by, p_by, s) for s in ("dev", "test", "all")}
        out["per_task"]["listfn"] = {u: {"rewards": r, "parse": p_by[u]} for u, r in r_by.items()}
    out["seconds"] = round(time.time() - t0)
    return out


def compare(paths: list[str]) -> list[str]:
    lines = ["| model | verdict | I_loop | I_early | I_best | DEV mean pass | DEV learnable | DEV parse |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in paths:
        c = json.loads(Path(p).read_text())
        w, d = c["world_verdict"], c.get("listfn", {}).get("dev", {})
        lines.append(f"| {c['model']} | {w['verdict']} | {w['i_loop']:.3f} | {w['i_early']:.3f} | {w['i_best']:.3f} | "
                     f"{d.get('mean_pass', float('nan')):.3f} | {d.get('learnable', float('nan')):.3f} | {d.get('parse_rate', float('nan')):.3f} |")
    return lines


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        print("\n".join(compare(sys.argv[2:])))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--k", type=int, default=16, help="answers a task (two groups of 8)")
    ap.add_argument("--world-per-depth", type=int, default=32)
    ap.add_argument("--external", default=None, help="a list_functions folder")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--temperature", type=float, default=1.0, help="the study's training temperature")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.k < G:
        sys.exit(f"k must be at least the group size {G}")
    c = run(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "census.json").write_text(json.dumps(c, indent=1))
    text = "\n".join(report_lines(c)) + "\n"
    (out / "census.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
