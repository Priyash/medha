"""How well does a miner recover the world's own routines from programs? (the discovery half of the oracle study)

    python scripts/analysis/minebench.py SEED_FIRST SEED_LAST_EXCL AGE N_PROGRAMS [ROUNDS]

Programs are the true step sequences of N tasks of the world at AGE cycles (depths 2..16, shallower ones likelier: the
tasks a system solves). Each round a miner proposes up to K chunks from them; the bench scores proposals against the
generator's routines: exact matches, the share of routine-draw mass they cover (a routine's mass is its weight / the sum),
how many of the newest 6 routines are found, the share of proposals that are exact routines, and what matters in the end: the
share of held-out tasks writable in <= 4 symbols with the primitives and the proposals as the library (the diagnosis's
`cover`; for the prefix-closed search the last symbol may be the first steps of a chunk). Known macros are peeled off
the front by the anchored miner, so later rounds can find routines that follow earlier ones; ROUNDS > 1 admits every
proposal each round (the upper bound of what a perfect admission could use). No search, no loop: seconds per seed.
"""
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from medha.compounding.symbolic import mine_anchored, mine_chunks  # noqa: E402
from searchbench import PRIMS, decompose, decompose_prefix, grown, tasks_of  # noqa: E402

K = 8


def programs_of(gen, n, rng_depths):
    out = []
    while len(out) < n:
        d = rng_depths[len(out) % len(rng_depths)]
        try:
            out.append(tuple(str(s) for s in gen.task(d).steps))
        except RuntimeError:
            continue
    return out


def score(found, routines, weights):
    truth = {tuple(r): w for r, w in zip(routines, weights)}
    tot = sum(truth.values())
    exact = {c for c in found if c in truth}
    mass = sum(truth[c] for c in exact) / tot
    newest = {tuple(r) for r in routines[-6:]}
    return {"exact": len(exact), "mass": mass, "new6": len(exact & newest), "found": len(set(found))}


def cover(found, tasks, prefix):
    """Share of held-out tasks writable in <= 4 symbols with the primitives and these chunks as the library (prefix: the last
    symbol may be the first steps of a chunk, as in the prefix-closed search)."""
    bodies = {p: (p,) for p in PRIMS}
    bodies.update({f"m{i}": c for i, c in enumerate(dict.fromkeys(found))})
    fn = decompose_prefix if prefix else decompose
    return sum(len(fn(tuple(str(x) for x in t.steps), bodies)) <= 4 for t in tasks) / max(1, len(tasks))


def run(miners, seeds, age, n, rounds):
    depths = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16]
    res = {m: [] for m in miners}
    for seed in seeds:
        gen = grown(seed, 1000 * seed + 8, age)
        routines = [tuple(str(s) for s in r) for r in gen.routines]
        progs = programs_of(gen, n, depths)
        tests = tasks_of(grown(seed, 1000 * seed + 6, age), 6)
        for name, fn in miners.items():
            known, found = [], []
            for _ in range(rounds):
                new = fn(progs, known)
                found += new
                known = list(dict.fromkeys(known + new))
            sc = score(found, routines, gen.weights)
            sc["precision"] = sc["exact"] / max(1, sc["found"])
            sc["cover"], sc["cover_prefix"] = cover(found, tests, False), cover(found, tests, True)
            res[name].append(sc)
    return res


MINERS = {
    "flat (mine_chunks, the loop's)": lambda progs, known: mine_chunks(progs, k=K, max_len=12, known=known),
    "flat, no length cap": lambda progs, known: mine_chunks(progs, k=K, max_len=32, known=known),
    "anchored (boundaries)": lambda progs, known: mine_anchored(progs, k=K, known=known),
}

if __name__ == "__main__":
    s0, s1, age, n = (int(x) for x in sys.argv[1:5])
    rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    res = run(MINERS, range(s0, s1), age, n, rounds)
    print(f"age {age}, {n} programs, {rounds} round(s) of up to {K} proposals, seeds {s0}-{s1 - 1}")
    for name, rows in res.items():
        m = lambda k: st.mean(r[k] for r in rows)   # noqa: E731
        print(f"  {name:32s} exact {m('exact'):4.1f} (newest-6 {m('new6'):3.1f}, mass {m('mass'):.3f})   precision "
              f"{m('precision'):.2f}   proposals {m('found'):4.1f}   held-out tasks writable in <= 4 symbols: "
              f"{m('cover'):.3f}, with prefix-closed search {m('cover_prefix'):.3f}")
