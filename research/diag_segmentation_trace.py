"""Why do long concepts never become candidates? (needs a traced run: arm trace-*)

For each concept that arrives in generations [lo, hi) and is never among the mined candidates within `horizon`
cycles, over the wake tasks of those cycles:
    tasks      wake tasks whose hidden program contains the concept contiguously
    solved     of those, solved
    span       of the solved, solutions with a contiguous span behaviourally equal to the concept (fingerprint)
    span_tok   that span's length in library tokens at the time (hierarchical mining proposes 2-4 tokens)
Also the concept's token length tau at arrival under the learner's library.

    python3 -I research/diag_segmentation_trace.py results/cac_scale_sim_v29_trace deep trace-mdls 10 20
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cac_scale_sim as m  # noqa: E402
from diag_absorption_funnel import world_for  # noqa: E402

IDX = {n: i for i, n in enumerate(m.STEP_NAMES)}


def contains(seq, sub):
    n = len(sub)
    return any(tuple(seq[i:i + n]) == sub for i in range(len(seq) - n + 1))


def min_tokens(x, lib_fps, probes):
    n = len(x)
    dp = [0] + [10 ** 9] * n
    for i in range(1, n + 1):
        dp[i] = dp[i - 1] + 1
        for j in range(0, i - 1):
            if dp[j] + 1 < dp[i] and m.run_many(tuple(x[j:i]), probes) in lib_fps:
                dp[i] = dp[j] + 1
    return dp[n]


def analyse(run, world_name, lo, hi, horizon=4):
    seed = run["seed"]
    world = world_for(world_name, seed, run["cfg"].get("n_concepts", 64))
    probes = m.reachable_probes(random.Random(99_000 + seed), 16)
    cyc = run["cycles"]
    lib, lib_by = set(), []
    for c in cyc:
        lib_by.append(set(lib))
        for a in c["admitted"]:
            lib.add(m.run_many(tuple(IDX[x] for x in a), probes))
        for p in c["pruned"]:
            lib.discard(m.run_many(tuple(IDX[x] for x in p), probes))
    rows = []
    for t in range(1, len(cyc) - horizon):
        if not (lo <= cyc[t]["generation"] < hi):
            continue
        x = world.concepts[world.n0 + t - 1]
        k = m.run_many(x, probes)
        if k in lib_by[t]:
            continue
        cand = any(m.run_many(tuple(ch), probes) == k for u in range(t, t + horizon) for ch in cyc[u]["candidates"])
        r = Counter(cand=int(cand), len=len(x), tau=min_tokens(x, lib_by[t], probes))
        span_toks = []
        for u in range(t, t + horizon):
            for w in cyc[u]["wake_trace"]:
                if not contains(w["steps"], x):
                    continue
                r["tasks"] += 1
                if not w["solved"]:
                    continue
                r["solved"] += 1
                s = tuple(w["seq"])
                best = None
                for i in range(len(s)):
                    for j in range(i + 2, len(s) + 1):
                        if m.run_many(s[i:j], probes) == k:
                            tk = min_tokens(s[i:j], lib_by[u], probes)
                            best = tk if best is None else min(best, tk)
                if best is not None:
                    r["span"] += 1
                    span_toks.append(best)
        r["span_tok_le4"] = sum(1 for v in span_toks if v <= 4)
        rows.append(r)
    return rows


def main() -> None:
    d, world_name, arm, lo, hi = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    rows = []
    for f in sorted(d.glob(f"{world_name}__{arm}__s*.json")):
        rows += analyse(json.loads(f.read_text()), world_name, lo, hi)
    for label, sel in (("became a candidate", [r for r in rows if r["cand"]]),
                       ("never a candidate", [r for r in rows if not r["cand"]])):
        if not sel:
            continue
        n = len(sel)
        agg = Counter()
        for r in sel:
            agg.update(r)
        print(f"{label}: {n} concepts (arrivals g{lo}-{hi - 1}); mean length {agg['len'] / n:.1f}, tau at arrival "
              f"{agg['tau'] / n:.1f}")
        print(f"   per concept over {4} cycles: wake tasks containing it {agg['tasks'] / n:.1f}, solved "
              f"{agg['solved'] / n:.1f} ({agg['solved'] / max(1, agg['tasks']):.0%}), solutions with an equivalent "
              f"span {agg['span'] / n:.1f} ({agg['span'] / max(1, agg['solved']):.0%} of solved), of which <=4 tokens "
              f"{agg['span_tok_le4'] / n:.1f}")
        nz = Counter("0 tasks" if r["tasks"] == 0 else "0 solved" if r["solved"] == 0 else
                     "0 spans" if r["span"] == 0 else "1 span" if r["span"] == 1 else ">=2 spans" for r in sel)
        print("   breakdown:", dict(nz))


if __name__ == "__main__":
    main()
