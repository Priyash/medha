"""Calibrate problem 6.4bp (problems/signed_search.py): run a strategy block on the cases, over several seed bases, and
report the per-case gains, the grade, its spread (the noise floor) and the wall-clock cost per unit.

    python scripts/eval/calibrate_64bp.py                          # the seed strategy, CASE_UNITS, 3 seed bases
    python scripts/eval/calibrate_64bp.py --units 6000 --bases 6400 7400 8400 9400
    python scripts/eval/calibrate_64bp.py --block my_strategy.py --held-out    # a strategy block from a file (data:
                                                                               # composed into the frame, then run)

The block runs in this process (problems.signed_search.run_inline); --held-out also runs the two held-out cases.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problems.signed_search import CASE_UNITS, SEED_VARIANTS, SignedSearch64b, run_inline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", default="", help="a file holding a strategy block (default: the seed strategy)")
    ap.add_argument("--variant", default="kick")
    ap.add_argument("--units", type=int, default=CASE_UNITS)
    ap.add_argument("--bases", type=int, nargs="+", default=[6400, 7400, 8400])
    ap.add_argument("--held-out", action="store_true")
    a = ap.parse_args()
    prob = SignedSearch64b(units=a.units)
    block = Path(a.block).read_text() if a.block else SEED_VARIANTS[a.variant]
    why = prob.check_program(prob.compose(block))
    if why:
        sys.exit(f"the block is refused: {why}")
    cases = [c for c in prob.cases() if a.held_out or c["role"] == "graded"]
    grades, units_s = [], []
    for base in a.bases:
        finals = []
        for k, c in enumerate(cases):
            t0 = time.time()
            res = run_inline(prob, block, {"heights": c["heights"], "units": a.units}, seed=base + k, budget_s=3600)
            st = res["stats"]
            dt = time.time() - t0
            units_s.append(dt / max(st["units"], 1e-9))
            v = prob.base.evaluate(res["construction"]).value
            finals.append((c, v))
            print(f"base {base} {c['name']:11} ({c['role']}): {c['value']:.7f} -> {v:.7f} (gain {c['value'] - v:.2e}); "
                  f"{st['units']:.0f} units, {st['polishes']} polishes, {dt:.1f} s"
                  + (f", ERROR {st['error']}" if st.get("error") else ""))
        g = -statistics.fmean(v for c, v in finals if c["role"] == "graded")
        grades.append(g)
        print(f"base {base}: grade {g:.7f}")
    sd = statistics.stdev(grades) if len(grades) > 1 else float("nan")
    print(f"grade mean {statistics.fmean(grades):.7f}, sd over {len(grades)} bases {sd:.2e}; "
          f"{1000 * statistics.fmean(units_s):.2f} ms per unit on this machine")


if __name__ == "__main__":
    main()
