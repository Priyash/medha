"""Pre-registered test of Lead 1 (orphan-driven parent abduction) in a growing hierarchical world.

World: 8 base list primitives. Each generation adds new concepts, each a composition of two existing
concepts (biased to recent ones, so chains get deep). Tasks use 1-2 concepts, biased to the newest.
Search depth is fixed (the deployed budget), so a concept is usable only if it is in the library.
The ORACLE searches with every true concept; the learner's SHARE = its solve rate / the oracle's.

Arms (same search depth, same sealed tasks):
  mine        admit frequent 2-chunks from SOLVED programs (reuse >= 2, held out)
  mine-wide   the same with 3x the candidates per generation (more absorption capacity)
  amp1, amp2  compute controls: wake search 1 or 2 levels deeper than deployed (amplification margin),
              so more tasks are solved and mined; sealed tasks still at the deployed depth
  abduct      mine + abduce parents from UNSOLVED tasks (held-out orphan unlock >= 2), 400 candidates
  abduct-lite the same with 40 candidates (about amp2's compute: the matched comparison)
Compute (symbol applications) is reported per arm so gains can be read against cost.

Prediction (research_notes/Literature sweep 2k/leads.md): abduct keeps share >= 0.5 for >= 3 more
generations than mine-wide. Falsified if the absorption horizon gain over mine-wide is < 1 generation.

    python research/absorption_experiment.py --generations 10 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medha.compounding.abduction import BoundedSearch, ParentAbductor, Symbol, compose  # noqa: E402

BASE = [
    Symbol("inc", ("inc",), lambda xs: [x + 1 for x in xs]),
    Symbol("dbl", ("dbl",), lambda xs: [2 * x for x in xs]),
    Symbol("rev", ("rev",), lambda xs: xs[::-1]),
    Symbol("srt", ("srt",), lambda xs: sorted(xs)),
    Symbol("odd", ("odd",), lambda xs: [x for x in xs if x % 2]),
    Symbol("tl", ("tl",), lambda xs: xs[1:]),
    Symbol("cum", ("cum",), lambda xs: [sum(xs[: i + 1]) for i in range(len(xs))]),
    Symbol("neg", ("neg",), lambda xs: [-x for x in xs]),
]


class World:
    def __init__(self, seed: int, per_generation: int = 2):
        self.rng, self.per = random.Random(seed), per_generation
        self.concepts: list[Symbol] = []
        self.born: dict[str, int] = {}

    def grow(self, g: int) -> None:
        pool = BASE + self.concepts
        for i in range(self.per):
            recent = self.concepts[-4:] or BASE
            a = self.rng.choice(recent) if self.rng.random() < 0.7 else self.rng.choice(pool)
            b = self.rng.choice(pool)
            c = compose(f"c{g}_{i}", (a, b))
            if any(c.body == x.body for x in self.concepts) or len(c.body) > 8:
                continue
            self.concepts.append(c)
            self.born[c.name] = g

    def task(self):
        newest = self.concepts[-6:] or BASE
        k = self.rng.choice([1, 2])
        parts = [self.rng.choice(newest) if self.rng.random() < 0.7 else self.rng.choice(self.concepts or BASE)
                 for _ in range(k)]
        prog = compose("t", tuple(parts))
        ex = []
        for _ in range(4):
            xs = [self.rng.randint(-5, 9) for _ in range(self.rng.randint(3, 7))]
            ex.append((xs, prog.fn(list(xs))))
        return ex


def mine(solved_programs, symbols, k: int, prefix: str):
    """Frequent adjacent pairs in solved programs, certified on held-out solved programs (reuse >= 2)."""
    progs = list(solved_programs)
    half = len(progs) // 2
    train, held = progs[:half], progs[half:]
    counts = Counter((p[i], p[i + 1]) for p in train for i in range(len(p) - 1))
    by_name = {s.name: s for s in symbols}
    out, bodies = [], {s.body for s in symbols}
    for j, ((a, b), n) in enumerate(counts.most_common(k)):
        reuse = sum(any(p[i:i + 2] == (a, b) for i in range(len(p) - 1)) for p in held)
        cand = compose(f"{prefix}{j}", (by_name[a], by_name[b]))
        if n >= 2 and reuse >= 1 and cand.body not in bodies:
            out.append(cand)
            bodies.add(cand.body)
    return out


def run(arm: str, seed: int, generations: int, tasks: int, depth: int) -> list[dict]:
    world = World(seed)
    lib: list[Symbol] = []
    wake_depth = depth + {"amp1": 1, "amp2": 2}.get(arm, 0)
    search, rows = BoundedSearch(wake_depth), []
    rng = random.Random(1000 + seed)
    abductor = ParentAbductor(depth=depth, seed=seed, max_candidates=40 if arm.endswith("lite") else 400)
    for g in range(generations):
        world.grow(g)
        train = [world.task() for _ in range(tasks)]
        symbols = BASE + lib
        solved, orphans = [], []
        for ex in train:
            p = search.solve(ex, symbols)
            (solved if p is not None else orphans).append(p if p is not None else ex)
        k = {"mine-wide": 6}.get(arm, 2)
        lib += mine(solved, symbols, k, prefix=f"m{g}_")
        if arm.startswith("abduct"):
            lib += [a.symbol for a in abductor.propose(orphans, BASE + lib, top=2, prefix=f"a{g}_")]
        sealed = [world.task() for _ in range(tasks)]
        oracle = BoundedSearch(depth)
        o = sum(oracle.solve(ex, BASE + world.concepts) is not None for ex in sealed)
        s = sum(BoundedSearch(depth).solve(ex, BASE + lib) is not None for ex in sealed)
        rows.append({"g": g, "share": s / max(1, o), "solve": s / tasks, "oracle": o / tasks, "library": len(lib),
                     "concepts": len(world.concepts), "evals": search.evals + abductor.evals})
        rng.random()
    return rows


def horizon(rows, floor: float = 0.5) -> int:
    for r in rows:
        if r["g"] >= 1 and r["share"] < floor:
            return r["g"]
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/absorption")
    ap.add_argument("--arms", nargs="+", default=["mine", "mine-wide", "amp1", "amp2", "abduct", "abduct-lite"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    ap_arms = args.arms
    for arm in ap_arms:
        runs = [run(arm, s, args.generations, args.tasks, args.depth) for s in args.seeds]
        (out / f"{arm}.json").write_text(json.dumps(runs))
        shares = [[r["share"] for r in rs] for rs in runs]
        table[arm] = {"share_by_g": [round(statistics.mean(c), 3) for c in zip(*shares)],
                      "horizon": statistics.mean(horizon(rs) for rs in runs),
                      "evals": statistics.mean(rs[-1]["evals"] for rs in runs)}
        print(arm, table[arm], flush=True)
    (out / "summary.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
