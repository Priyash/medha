"""Equal-n controls for the 6.3 basin hunt: the record basin (data/constructions/6.3_medha_lbfgs_n126980_int.json) at n.

    python scripts/eval/control_6_3.py direct 2400 4800 9600        # resample the record to n, polish from beta 30
    python scripts/eval/control_6_3.py chain 600 4800                # resample to 600, then double + polish up to 4800
    python scripts/eval/control_6_3.py chainfile results/hunt63/runs/X.json 4800 19200   # the same ladder from a file

Every level is saved to results/hunt63/control/<mode>_n<n>.json (heights, float Q).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from basin_hunt_6_3 import RECORD, heights_of  # noqa: E402
from hunt63_engine import Engine63, cell_resample  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "hunt63" / "control"


def save(name, a, q):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"problem": "6.3", "heights": [float(t) for t in a], "score_float": q}))


def main():
    mode = sys.argv[1]
    ns = [int(t) for t in sys.argv[2:]] if mode != "chainfile" else []
    tag = "chain"
    if mode == "chainfile":
        A = heights_of(sys.argv[2])
        tag = "chain_" + Path(sys.argv[2]).stem
        ns = [int(t) for t in sys.argv[3:]]
    else:
        A = heights_of(RECORD)
    if mode == "direct":
        for n in ns:
            t = time.time()
            a = cell_resample(A, n)
            eng = Engine63(a)
            b, q = eng.polish(a, 30.0, 1e9, 14, 600)
            b, q = eng.polish(b, 3e3, 1e9, 10, 800)
            b, q = eng.best()
            save(f"direct_n{n}", b, q)
            print(f"direct n={n} Q={q:.10f} {time.time() - t:.0f}s", flush=True)
    else:
        lo, hi = ns
        n = lo
        a = cell_resample(A, n)
        while True:
            t = time.time()
            eng = Engine63(a)
            b, q = eng.polish(a, 30.0, 1e9, 14, 600)
            b, q = eng.polish(b, 3e3, 1e9, 10, 800)
            b, q = eng.best()
            save(f"{tag}_n{n}", b, q)
            print(f"{tag} n={n} Q={q:.10f} {time.time() - t:.0f}s", flush=True)
            if n * 2 > hi:
                break
            a, n = np.repeat(b, 2), n * 2


if __name__ == "__main__":
    main()
