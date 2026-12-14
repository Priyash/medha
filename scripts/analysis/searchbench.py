"""A fast offline bench for the SEARCH alone: a perfect library, a policy trained on teacher programs, held-out tasks.

    python scripts/analysis/searchbench.py SEED_FIRST SEED_LAST_EXCL AGE [N_TRAIN [BUDGETS]]      (BUDGETS: e.g. 600,2400)

About 4 s per seed and variant. It exists because a 40-cycle loop run takes minutes (a study, an hour): this answers
"what could the search do with the right library?" in seconds, so search ideas can be tried before the loop is.

For each seed the world is grown to `AGE` cycles. The library is every primitive plus every true routine of the world
(the oracle library). N_TRAIN tasks of the world are decomposed optimally into library symbols (the teacher), recorded
as certified programs, and the channel's policies are refit on them exactly as the loop refits them. Then the
diagnosis's own kind of held-out tasks (depths 2, 4, ..., 20) are searched at several budgets.
"""
import sys
import time
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from medha.compounding.dsl import TaskGenerator, PRIMITIVES, Step
from medha.compounding.leads import lead_config
from medha.compounding.search_channel import SearchChannel
from medha.compounding.symbolic import macro_name
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))
from diagnose_leads import DEPTHS, TEST_TRIES

cfg = lead_config("reference", 40)
import os
TEACHER = os.environ.get("TEACHER", "optimal")
PRIMS = [str(Step(op, a)) for op in sorted(PRIMITIVES) for a in PRIMITIVES[op][0]]


def grown(seed, task_seed, age):
    gen = TaskGenerator(task_seed, grammar="growing", grammar_seed=seed, irreducible=cfg.irreducible,
                        depth_cap=cfg.depth_cap)
    gen.MAX_TRIES = TEST_TRIES
    for _ in range(cfg.world_offset + age - 1):
        gen.grow(cfg.world_grow)
    return gen


def tasks_of(gen, per_depth):
    out = []
    for d in DEPTHS:
        for _ in range(per_depth):
            try:
                out.append(gen.task(d))
            except RuntimeError:
                break
    return out


def decompose(steps, bodies):
    """The fewest library symbols that write `steps` (ties: longer bodies first). bodies: name -> tuple of step names."""
    n = len(steps)
    best = [0] + [10 ** 9] * n
    via = [None] * (n + 1)
    items = sorted(bodies.items(), key=lambda kv: -len(kv[1]))
    for i in range(n):
        if best[i] >= 10 ** 9:
            continue
        for name, b in items:
            j = i + len(b)
            if j <= n and steps[i:j] == b and best[i] + 1 < best[j]:
                best[j], via[j] = best[i] + 1, (i, name)
    prog, j = [], n
    while j > 0:
        i, name = via[j]
        prog.append(name)
        j = i
    return tuple(reversed(prog))


def decompose_prefix(steps, bodies):
    """Like decompose, but the last symbol may be a PREFIX of a macro (tasks are cut at a depth): it is named by the macro."""
    n = len(steps)
    best = [0] + [10 ** 9] * n
    via = [None] * (n + 1)
    items = sorted(bodies.items(), key=lambda kv: -len(kv[1]))
    for i in range(n):
        if best[i] >= 10 ** 9:
            continue
        for name, b in items:
            j = i + len(b)
            if j <= n and steps[i:j] == b and best[i] + 1 < best[j]:
                best[j], via[j] = best[i] + 1, (i, name)
    cands = [(best[n], None)]
    for i in range(n):
        if best[i] >= 10 ** 9:
            continue
        for name, b in items:
            if len(b) > n - i and b[:n - i] == steps[i:]:
                cands.append((best[i] + 1, (i, name)))
    fin = min(cands, key=lambda t: t[0])
    prog, j = [], n
    if fin[1] is not None:
        j, name = fin[1]
        prog.append(name)
    while j > 0:
        i, name = via[j]
        prog.append(name)
        j = i
    return tuple(reversed(prog))


def build(seed, age, n_train, kind):
    gen_test = grown(seed, 1000 * seed + 6, age)
    gen_train = grown(seed, 1000 * seed + 7, age)
    routines = [tuple(str(s) for s in r) for r in gen_test.routines]
    ch = SearchChannel(cfg.search_depth, cfg.search_budget, cfg.search_window, conditioned=kind["cond"], seed=seed,
                       topk=kind["topk"], topk_fee=cfg.search_topk_fee, prefix=kind.get("prefix", False))
    for r in set(routines):
        ch.add_macro(macro_name(r), r)
    bodies = {s: (s,) for s in PRIMS}
    bodies.update({n: m.body for n, m in ch.macros.items()})
    return gen_test, gen_train, ch, bodies


def run(seed, age, n_train, per_depth, budgets, kinds):
    t0 = time.time()
    rows = {}
    for label, kind in kinds.items():
        gen_test, gen_train, ch, bodies = build(seed, age, n_train, kind)
        train = tasks_of(gen_train, max(1, n_train // len(DEPTHS)))
        prim_bodies = {s: (s,) for s in PRIMS}
        for i, t in enumerate(train):
            dec = decompose_prefix if kind.get("prefix") else decompose
            # TEACHER: "optimal" (default) writes each training program in the library's macros; "primitives" writes the
            # same programs in primitives only (what the loop's policy sees of every program found before a macro
            # existed); "mixed" does the first for every second task
            use = prim_bodies if (TEACHER == "primitives" or (TEACHER == "mixed" and i % 2)) else bodies
            ch.record(dec(tuple(str(s) for s in t.steps), use), t)
        ch.refit()
        test = tasks_of(gen_test, per_depth)
        for b in budgets:
            ok = []
            for t in test:
                ch.evals = 0
                p = ch.solve(t, budget=b)
                ok.append((t.depth, p is not None and ch.verifies(p, t), ch.evals))
            rows[(label, b)] = ok
    return rows, time.time() - t0, len(ch.symbols())


if __name__ == "__main__":
    s0, s1, age = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    n_train = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    import os
    allk = {"bigram (reference search)": {"cond": False, "topk": 0},
            "conditioned, all symbols": {"cond": True, "topk": 0},
            "conditioned top-12 (cond-topk)": {"cond": True, "topk": 12},
            "cond-topk + prefix-closed": {"cond": True, "topk": 12, "prefix": True}}
    want = os.environ.get("KINDS", "conditioned top-12 (cond-topk)|cond-topk + prefix-closed|bigram (reference search)").split("|")
    kinds = {k: v for k, v in allk.items() if k in want}
    budgets = (600, 2400) if len(sys.argv) < 6 else tuple(int(b) for b in sys.argv[5].split(","))
    acc = {}
    for seed in range(s0, s1):
        rows, secs, nsym = run(seed, age, n_train, 8, budgets, kinds)
        print(f"seed {seed}: {secs:.0f}s, {nsym} symbols", flush=True)
        for k, v in rows.items():
            acc.setdefault(k, []).extend(v)
    print(f"\nperfect library, age {age}, policy fit on {n_train} teacher-solved tasks; held-out tasks at depths 2..20")
    for (label, b), v in acc.items():
        deep = [ok for d, ok, _ in v if d >= 10]
        shallow = [ok for d, ok, _ in v if d < 10]
        bydepth = " ".join(f"{st.mean(ok for d2, ok, _ in v if d2 == d):.2f}" for d in DEPTHS)
        print(f"  {label:34s} budget {b:5d}: pass {st.mean(ok for _, ok, _ in v):.3f}   d<10 {st.mean(shallow):.3f}   d>=10 {st.mean(deep):.3f}   n={len(v)}   by depth {bydepth}")
