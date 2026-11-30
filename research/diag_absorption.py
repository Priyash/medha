"""Where does absorption of new world concepts fail? Funnel analysis of a traced run.

    python3 -I research/diag_absorption.py results/cac_scale_sim_trace [arm]

For every (cycle, concept) pair, considering the 5 newest concepts available in that cycle, the funnel stage is:
    in_wake      a behaviourally equivalent 2-4 step chunk occurs in some wake solution of the last 4 cycles
    candidate    a behaviourally equivalent chunk was among the mined candidates this cycle
    rejected     ... and the admission gate rejected it (reason recorded)
    in_library   a behaviourally equivalent entry is in the library after this cycle
Behavioural equivalence = identical outputs on 64 reachable probe states.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv, _argv = sys.argv[:1], sys.argv
import cac_scale_sim as m  # noqa: E402

sys.argv = _argv
NAME2I = {n: i for i, n in enumerate(m.STEP_NAMES)}
PROBES = m.reachable_probes(random.Random(4242), 64)


def fp(t):
    return m.run_many(tuple(t), PROBES)


def main(d: str, arm: str = "*") -> None:
    totals = Counter()
    reasons = Counter()
    for f in sorted(Path(d).glob(f"grammar__{arm}__*.json")):
        r = json.loads(f.read_text())
        w = m.GrammarWorld(r["seed"])
        library: list[tuple] = []
        window: list[list[list[int]]] = []
        for c in r["cycles"]:
            cyc = c["cycle"]
            window = (window + [c["wake_solutions"] or []])[-4:]
            chunks = set()
            for sols in window:
                for s in sols:
                    for L in (2, 3, 4):
                        for i in range(len(s) - L + 1):
                            chunks.add(fp(s[i:i + L]))
            for a in c["admitted"]:
                library.append(tuple(NAME2I[n] for n in a))
            for pr in c["pruned"]:
                t = tuple(NAME2I[n] for n in pr)
                if t in library:
                    library.remove(t)
            lib_fp = {fp(t) for t in library}
            cand_fp = {fp(t) for t in c["candidates"]}
            rej = {fp(x["chunk"]): x for x in c["rejected"]}
            for concept in w.available(cyc)[-5:]:
                k = fp(concept)
                totals["pairs"] += 1
                if k in lib_fp:
                    totals["in_library"] += 1
                    continue
                if k not in chunks:
                    totals["not_in_wake"] += 1
                    continue
                if k not in cand_fp:
                    totals["in_wake_not_candidate"] += 1
                    continue
                if k in rej:
                    x = rej[k]
                    totals["candidate_rejected"] += 1
                    if x["used"] == 0:
                        reasons["unused on val"] += 1
                    elif x["solved"][1] < x["solved"][0]:
                        reasons["fewer val solves"] += 1
                    else:
                        reasons["val cost not lower"] += 1
                else:
                    totals["candidate_not_tested"] += 1  # library full or admitted then pruned
    n = totals["pairs"]
    print(f"(cycle, newest-5 concept) pairs: {n}")
    for k in ("in_library", "not_in_wake", "in_wake_not_candidate", "candidate_rejected", "candidate_not_tested"):
        print(f"  {k:24s} {totals[k]:5d}  {totals[k] / n:6.1%}")
    print("  rejection reasons:", dict(reasons))


if __name__ == "__main__":
    main(*sys.argv[1:3])
