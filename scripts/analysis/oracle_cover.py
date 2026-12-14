"""How much of the held-out tasks could a PERFECT library write in at most 4 symbols? (LEADS.md, 13 Dec)

    python scripts/analysis/oracle_cover.py FIRST_SEED LAST_SEED      (the last is exclusive)

The test tasks are exactly those of scripts/run/diagnose_leads.py (the same generator, seed, ages 20 and 40, 5 tasks at each
of depths 2, 4, ..., 20). The library is the world's own routines, which the generator knows: all of them, with every
prefix of them, or with every piece of them. `min_symbols` is the diagnosis's own cover measure.
"""
import sys
import time
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from medha.compounding.dsl import TaskGenerator, PRIMITIVES, Step
from medha.compounding.leads import lead_config
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))
from diagnose_leads import min_symbols, DEPTHS, PER, TEST_TRIES

cfg = lead_config("reference", 40)
prims = [(str(Step(op, a)),) for op in sorted(PRIMITIVES) for a in PRIMITIVES[op][0]]

def world_tasks(seed, ages):
    gen = TaskGenerator(1000 * seed + 6, grammar="growing", grammar_seed=seed, irreducible=cfg.irreducible, depth_cap=cfg.depth_cap)
    gen.MAX_TRIES = TEST_TRIES
    grown, out = 0, {}
    for age in ages:
        while grown < cfg.world_offset + age - 1:
            gen.grow(cfg.world_grow); grown += 1
        tasks = []
        for d in DEPTHS:
            for k in range(PER):
                try: tasks.append((d, gen.task(d)))
                except RuntimeError: break
        routines = [tuple(str(s) for s in r) for r in gen.routines]
        out[age] = (tasks, routines)
    return out

def libs(routines):
    pre = {r[:j] for r in routines for j in range(2, len(r))}
    sub = {r[i:j] for r in routines for i in range(len(r)) for j in range(i + 2, len(r) + 1)}
    recent = routines[-12:]                       # the routines born in the last 6 cycles of growth
    return {"primitives only": prims, "newest 12 routines": prims + list(set(recent)),
            "true routines": prims + list(set(routines)),
            "routines + prefixes": prims + list(set(routines) | pre),
            "routines + all substrings": prims + list(set(routines) | sub)}

seeds = range(int(sys.argv[1]), int(sys.argv[2])); ages = (20, 40)
res = {a: {} for a in ages}; nrout = {a: [] for a in ages}; skipped = 0
t0 = time.time()
for s in seeds:
    w = world_tasks(s, ages)
    for age in ages:
        tasks, routines = w[age]
        nrout[age].append(len(routines))
        for name, bodies in libs(routines).items():
            for d, t in tasks:
                m = min_symbols(tuple(str(x) for x in t.steps), bodies)
                res[age].setdefault(name, []).append((d, m))
print(f"{len(seeds)} seeds in {time.time()-t0:.0f}s")
for age in ages:
    print(f"world of cycle {age}: mean routines {st.mean(nrout[age]):.0f}, tasks {len(res[age]['true routines'])}")
    for name, v in res[age].items():
        c = [m <= 4 for _, m in v]; deep = [m <= 4 for d, m in v if d >= 10]
        print(f"   {name:26s} cover(<=4 symbols) {st.mean(c):.3f}  deep(d>=10) {st.mean(deep):.3f}  mean symbols {st.mean(m for _, m in v):.1f}")
