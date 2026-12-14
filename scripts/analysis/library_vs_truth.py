"""What the system's final library holds, measured against the world's true routines (LEADS.md, 13 Dec).

    python scripts/analysis/library_vs_truth.py RESULTS_DIR ARM [ARM ...]       (RESULTS_DIR = the study=diagnose folder)

A macro's name is its first ops, its length and a checksum of its steps, so the generator's routines (and every piece of
them) can be named the same way and looked up: is a library macro a whole routine, a prefix, a suffix, an interior piece,
or a chunk that is not part of any single routine (it spans two)? And how many of the routines born in the last ten
cycles does the library hold whole? Seeds 0-39, 40 cycles.
"""
import json
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from medha.compounding.dsl import TaskGenerator
from medha.compounding.leads import lead_config
from medha.compounding.symbolic import macro_name

cfg = lead_config("reference", 40)
NORMAL = None
if os.environ.get("NORMALIZE"):      # NORMALIZE=1: also recognise pieces of routines by their canonical form
    from medha.compounding.depth import table
    from medha.compounding.symbolic import normalize_program
    NORMAL = table(cfg.depth_cap)
def routines_at(seed, cycles=40):
    gen = TaskGenerator(1000 * seed + 6, grammar="growing", grammar_seed=seed, irreducible=cfg.irreducible, depth_cap=cfg.depth_cap)
    born = [(0, r) for r in gen.routines]
    for c in range(2, cycles + 1):                       # cycle c's world has been grown c-1 times
        for r in gen.grow(cfg.world_grow):
            born.append((c, r))
    return born

def classify(seed, arm, root):
    m = json.load(open(f"{root}/{arm}/s{seed}.json"))
    lib = m["diag"]["macros"]
    born = routines_at(seed)
    index = {}
    for k, (c, r) in enumerate(born):
        L = len(r)
        for i in range(L):
            for j in range(i + 1, L + 1):
                index.setdefault(macro_name(r[i:j]), []).append((k, i, j, L))
                if NORMAL:      # a macro mined from canonical-form programs is the canonical form of the piece it matches
                    index.setdefault(macro_name(normalize_program(tuple(str(x) for x in r[i:j]), NORMAL)), []).append((k, i, j, L))
    kinds = {"exact": 0, "prefix": 0, "suffix": 0, "interior": 0, "unmatched": 0}
    exact_ids = set()
    for name in lib:
        hits = index.get(name)
        if not hits:
            kinds["unmatched"] += 1; continue
        k, i, j, L = sorted(hits, key=lambda h: (h[2] - h[1] != h[3], h[1]))[0]
        if i == 0 and j == L: kinds["exact"] += 1; exact_ids.add(k)
        elif i == 0: kinds["prefix"] += 1
        elif j == L: kinds["suffix"] += 1
        else: kinds["interior"] += 1
    # the newest routines (born in cycles 31-40): how many are present as exact macros?
    newest = [k for k, (c, r) in enumerate(born) if c >= 31]
    have = sum(k in exact_ids for k in newest)
    return kinds, len(lib), len(born), have, len(newest), sum(1 for k in exact_ids if born[k][0] >= 21)

for arm in sys.argv[2:]:
    seeds = sorted(int(f.stem[1:]) for f in Path(sys.argv[1], arm).glob("s*.json"))      # whichever seeds are there
    rows = [classify(s, arm, sys.argv[1]) for s in seeds]
    tot = lambda f: st.mean(f(r) for r in rows)
    print(f"{arm:14s} ({len(rows)} seeds) library {tot(lambda r: r[1]):5.1f}  of which exact routines {tot(lambda r: r[0]['exact']):4.1f}, prefixes {tot(lambda r: r[0]['prefix']):4.1f}, "
          f"suffixes {tot(lambda r: r[0]['suffix']):4.1f}, interior {tot(lambda r: r[0]['interior']):4.1f}, other chunks {tot(lambda r: r[0]['unmatched']):4.1f}; "
          f"routines in the world {tot(lambda r: r[2]):4.0f}; newest (cycles 31-40) known as exact macros {tot(lambda r: r[3]):.1f} of {tot(lambda r: r[4]):.1f}")
