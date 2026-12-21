"""The record push of problem 6.4bp: run an arm's best search strategy from our certified record base, with a fixed units
budget, and certify the result exactly. The same protocol for every arm (LLM, seed, mutation, random strategies), so the
values are comparable (research/PREREG_64bp.md).

    python scripts/eval/push_strategy_64bp.py --run results/search64bp/L-s21 --units 6000000 --out results/search64bp/push/L-s21.json
    python scripts/eval/push_strategy_64bp.py --seed-strategy --units 6000000 --out results/search64bp/push/seed.json

--run picks the program with the best grade in the run's state.json (ties: the earliest); --program ID picks one. The
strategy block is composed into the fixed frame (check_program must pass) and its search() runs in this process from
--start (default: problems/signed_search.RECORD_BASE, n = 2400). The result's heights are certified with
signed_autocorrelation.certify (variant b, exact rationals) and written with the strategy's text; data/constructions is
written only for a certified value below best_known (1.44881, the live Einstein Arena leaderboard of 21 Dec 2026;
variant (a)'s 1.451299567 and the Arena paper's 1.4523 are reported alongside).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problems.signed_autocorrelation import decimal_up  # noqa: E402
from medha.discovery.problems.signed_search import RECORD_BASE, SEED_VARIANTS, SignedSearch64b, run_inline  # noqa: E402


def best_program(run_dir: Path, program: int | None):
    st = json.loads((run_dir / "state.json").read_text())
    progs = st["programs"] if isinstance(st, dict) and "programs" in st else st
    if isinstance(progs, dict):
        progs = list(progs.values())
    if program is not None:
        return next(p for p in progs if p["id"] == program)
    ok = [p for p in progs if isinstance(p.get("fitness"), (int, float)) and math.isfinite(p["fitness"])]
    return max(ok, key=lambda p: (p["fitness"], -p["id"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="")
    ap.add_argument("--program", type=int, default=None)
    ap.add_argument("--seed-strategy", action="store_true", help="push the seed strategy itself (the baseline)")
    ap.add_argument("--start", default=str(RECORD_BASE))
    ap.add_argument("--units", type=float, default=6e6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = SignedSearch64b()
    if a.seed_strategy:
        block, meta = SEED_VARIANTS["kick"], {"strategy": "seed (kick)"}
    else:
        p = best_program(Path(a.run), a.program)
        block = prob.program_view(p["code"])
        meta = {"run": a.run, "program": p["id"], "grade": -p["fitness"], "model": p.get("model"),
                "generation": p.get("generation")}
    why = prob.check_program(prob.compose(block))
    if why:
        sys.exit(f"the strategy is refused: {why}")
    d = json.loads(Path(a.start).read_text())
    start = d["heights"] if isinstance(d, dict) else d
    t0 = time.time()
    res = run_inline(prob, block, {"heights": start, "units": a.units}, seed=a.seed, budget_s=10 * 24 * 3600)
    st = res["stats"]
    exact = prob.certify(res["construction"])
    up = decimal_up(exact, 10)
    print(f"start {st['start_value']:.10f} -> {float(exact):.10f} (certified <= {up}); {st['units']:.0f} units, "
          f"{st['polishes']} polishes, n = {st['n_out']}, {time.time() - t0:.0f} s"
          + (f"; strategy error {st['error']}" if st.get("error") else ""))
    out = {"problem": "6.4b", "certified_upper_bound_b": up, "certified_exact": f"{exact.numerator}/{exact.denominator}",
           "value": float(exact), "start": a.start, "units": a.units, "seed": a.seed, "stats": st, **meta,
           "strategy": block, "heights": res["construction"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    rec = prob.save_if_record(res["construction"], {k: v for k, v in meta.items()})
    print(f"wrote {a.out}" + (f"; RECORD written to {rec}" if rec else ""))


if __name__ == "__main__":
    main()
