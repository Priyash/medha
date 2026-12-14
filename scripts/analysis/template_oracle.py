"""Oracle: how much of one lineage/routine is shared with OTHER ones exactly, up to constants (a template with
constant holes), or up to one whole step (a one-step hole)? The ceiling on what flat vs parametric abstraction
could transfer between different programs of a world."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from medha.compounding.dsl import TaskGenerator

def skel(c): return tuple(s.op for s in c)

def share(progs, L):
    """For each program, the share of its length-L windows that occur in another program: exactly, up to constants,
    up to one step."""
    exact = param = hole = total = 0
    for i, p in enumerate(progs):
        others = [q for j, q in enumerate(progs) if j != i]
        ow = [tuple(q[a:a + L]) for q in others for a in range(len(q) - L + 1)]
        ex, sk = set(ow), {skel(w) for w in ow}
        holes = set()
        for w in ow:
            for h in range(L):
                holes.add(w[:h] + (None,) + w[h + 1:])
        for a in range(len(p) - L + 1):
            w = tuple(p[a:a + L]); total += 1
            if w in ex: exact += 1
            elif skel(w) in sk: param += 1
            elif any(w[:h] + (None,) + w[h + 1:] in holes for h in range(L)): hole += 1
    return exact / total, param / total, hole / total

for L in (4, 6, 8):
    print(f"--- window length {L}: share shared with another program (exact / constants only / one-step hole)")
    for w in (2, 4, 8):
        rs = [share(TaskGenerator(0, grammar="ladder", grammar_seed=s, ladder_width=w).lineages, L) for s in range(100, 105)]
        print(f"ladder w{w}:", tuple(round(sum(r[i] for r in rs) / len(rs), 3) for i in range(3)))
    rs = []
    for s in range(5):
        g = TaskGenerator(0, grammar="growing", grammar_seed=s)
        for _ in range(40): g.grow()
        rs.append(share([r for r in g.routines if len(r) >= L], L))
    print("growing (40 grows):", tuple(round(sum(r[i] for r in rs) / len(rs), 3) for i in range(3)))
