"""Make the graded cases of problem 6.4bp (problems/signed_search.py): converged local optima of R_b at n = 600 with
different shapes, from our own 6.4(b) constructions.

    python scripts/eval/make_cases_64bp.py            # writes data/benchmarks/6.4bp_cases.json

Each source construction is resampled to N = 600 steps (cell averages of its step function) and polished by the fixed
engine (full continuation) until a further polish gains less than TOL: so polishing alone cannot improve a case, and a
strategy's gain on it is an escape to a better basin. Three are graded (SignedSearch64b.CASES = 3), all GOOD optima
(1.4552-1.4581), as in the record regime; two are held out (a transfer check for evolved strategies, never shown to a
run). scratch800 (1.4630) is held out on purpose: calibration (21 Dec) showed random restarts gain up to 2e-3 there and
nothing on the good optima, so as a graded case it would reward restarts, a skill the record does not need. The 48-block profile correlation
between the cases is printed: they should be different shapes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problems.signed_search import ENGINE_PATH  # noqa: E402

N = 600
TOL = 1e-9
SOURCES = (   # (name, file, role)
    ("hyb14b_s1", "data/constructions/6.4b_medha_llm_hybrid_n1200.json", "graded"),
    ("scratch800", "data/constructions/6.4b_medha_lbfgs_n800_int.json", "held-out"),
    ("llm32b_s12", "data/constructions/6.4b_medha_llm32b_s12_n2400.json", "graded"),
    ("ctrl_s11", "results/push64b-32b/control/s11/best.json", "graded"),
    ("llm32b_s11", "data/constructions/6.4b_medha_llm32b_s11_n2400.json", "held-out"),
)


def load(path):
    d = json.loads((ROOT / path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("construction"))
    return np.asarray(d, dtype=np.float64)


def profile(a, blocks=48):
    a = a / a.mean()
    idx = (np.arange(a.size) * blocks) // a.size
    return np.array([a[idx == b].mean() for b in range(blocks)])


def main():
    ns = {"__name__": "engine"}
    exec(compile(ENGINE_PATH.read_text(), str(ENGINE_PATH), "exec"), ns)
    Engine = ns["Engine"]
    cases = []
    for name, path, role in SOURCES:
        eng = Engine(load(path), 1e12, float("inf"))
        x = eng.resample(eng.start, N)
        v0 = eng.score(x)
        x, v = eng.polish(x)
        rounds = 1
        while True:
            y, w = eng.polish(x)
            rounds += 1
            if v - w < TOL:
                break
            x, v = y, w
        x = x / np.abs(x).max()
        print(f"{name:11} ({role}): resampled {v0:.7f} -> converged {v:.9f} after {rounds} polishes")
        cases.append({"name": name, "role": role, "source": path, "value": float(v), "heights": [float(t) for t in x]})
    names = [c["name"] for c in cases]
    prs = [profile(np.asarray(c["heights"])) for c in cases]
    print("48-block profile correlation:\n" + " " * 12 + "".join(f"{k:>12}" for k in names))
    for k, p in zip(names, prs):
        print(f"{k:12}" + "".join(f"{np.corrcoef(p, q)[0, 1]:12.3f}" for q in prs))
    graded = [c for c in cases if c["role"] == "graded"] + [c for c in cases if c["role"] != "graded"]
    out = ROOT / "data" / "benchmarks" / "6.4bp_cases.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": N, "tol": TOL, "about": __doc__.split("\n\n")[1].replace("\n", " "),
                               "cases": graded}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
