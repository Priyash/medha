"""scripts/diagnose_oracle.py: the oracle study's pre-registered readings (Q1-Q6), judged on a seed window by code."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import diagnose_oracle as do  # noqa: E402
import diagnose_report as dr  # noqa: E402


def _rate(p, n=10):
    return [1] * round(n * p) + [0] * (n - round(n * p))


def _run(arm, seed, p20, p40, cover, evals=1000):
    """A fake 40-cycle instrumented run: deployed pass p20 at cycle 20 and p40 at 40; `cover` of the tasks writable in <= 4."""
    def row(t, p):
        k = round(10 * cover)
        return {"t": t, "age": t, "depth": [2, 12] * 5, "pass": _rate(p), "cover": [1] * k + [9] * (10 - k)}
    series = [{"c": c, "train_solved": 5, "admitted": 0, "library": 5, "sealed": 0.5} for c in range(1, 41)]
    return {"arm": arm, "seed": seed, "late_reach": 5.0, "late_sealed": 0.5, "reach": [4] * 40,
            "diag": {"snaps": [20, 40], "depths": [2], "per": 1, "capability": [row(20, p20), row(40, p40)],
                     "series": series, "phase_evals": {"wake": evals // 2, "eval": evals // 2}, "total_evals": evals,
                     "macros": {}, "policy": {}}}


def _arms(runs):
    out = {}
    for m in runs:
        out.setdefault(m["arm"], {})[m["seed"]] = m
    return out


def test_a_perfect_library_that_lifts_a_lot_passes_q1_to_q6():
    runs = []
    for s in range(8):
        runs += [_run("cond-topk", s, 0.4, 0.4, 0.4), _run("cond-topk-oracle6", s, 0.5, 0.5, 0.6),
                 _run("cond-topk-oracle-all", s, 0.7, 0.7, 1.0), _run("cond-topk-oracle-all-free", s, 0.8, 0.8, 1.0)]
    res = do.judge(_arms(runs))
    v = res["verdicts"]
    assert len(v) == 6 and all(v.values()), v
    assert round(res["pairs"]["all - cond-topk"]["cap"]["mean"], 3) == 0.3 and round(res["pairs"]["free - all"]["cap"]["mean"], 3) == 0.1
    assert "| cond-topk-oracle-all | 0.700 | 1.000 |" in "\n".join(do.report(res, 0, 39))


def test_a_perfect_library_that_does_not_lift_and_a_rising_arm_fail_what_they_should():
    runs = []
    for s in range(8):
        runs += [_run("cond-topk", s, 0.4, 0.4, 0.4), _run("cond-topk-oracle6", s, 0.3, 0.4, 0.45),
                 _run("cond-topk-oracle-all", s, 0.4, 0.42, 0.95), _run("cond-topk-oracle-all-free", s, 0.4, 0.42, 0.95)]
    v = {k[:2]: ok for k, ok in do.judge(_arms(runs))["verdicts"].items()}
    # the all-routines library does write 95% of the tasks (Q1 holds) but lifts deployed pass only +0.02 (Q2-Q5 fail);
    # oracle6's own change is +0.1 (0.3 -> 0.4): Q6 fails
    assert v == {"Q1": True, "Q2": False, "Q3": False, "Q4": False, "Q5": False, "Q6": False}


def test_only_the_seeds_of_the_window_count_and_the_files(tmp_path):
    good = [_run("cond-topk", s, 0.4, 0.4, 0.4) for s in range(4)] + [_run("cond-topk-oracle-all", s, 0.7, 0.7, 1.0) for s in range(4)]
    bad = [_run("cond-topk", s, 0.9, 0.9, 0.4) for s in range(60, 64)] + [_run("cond-topk-oracle-all", s, 0.1, 0.1, 1.0) for s in range(60, 64)]
    folder = tmp_path / "diagnose"
    for m in good + bad:
        (folder / m["arm"]).mkdir(parents=True, exist_ok=True)
        (folder / m["arm"] / f"s{m['seed']}.json").write_text(json.dumps(m))
    do.main([str(folder), "--seeds", "0", "39", "--out", str(tmp_path / "out")])
    res = json.loads((tmp_path / "out" / "oracle.json").read_text())
    assert round(res["pairs"]["all - cond-topk"]["cap"]["mean"], 3) == 0.3 and res["pairs"]["all - cond-topk"]["cap"]["n"] == 4
    assert "oracle study" in (tmp_path / "out" / "oracle.md").read_text()
    assert dr.load(folder)["cond-topk"][60]["arm"] == "cond-topk"


def test_the_prefix_readings_p1_to_p4():
    runs = []
    for s in range(8):
        runs += [_run("cond-topk", s, 0.4, 0.4, 0.4), _run("cond-topk-oracle-all", s, 0.6, 0.6, 1.0),
                 _run("cond-topk-prefix", s, 0.5, 0.5, 0.4),
                 _run("cond-topk-prefix-oracle-all", s, 0.9, 0.9, 1.0)]
    res = do.judge(_arms(runs))
    v = {k[:2]: ok for k, ok in res["verdicts"].items() if k[0] == "P"}
    # +0.1 on the own library (P1), +0.3 on the whole hierarchy (P2), +0.5 over cond-topk (P3), and the gain is larger
    # where the library is aligned: 0.3 - 0.1 = +0.2 (P4)
    assert v == {"P1": True, "P2": True, "P3": True, "P4": True}
    assert round(res["aligned_extra"]["mean"], 3) == 0.2
    # and when prefix closure adds nothing anywhere none of them hold
    runs = []
    for s in range(8):
        runs += [_run("cond-topk", s, 0.4, 0.4, 0.4), _run("cond-topk-oracle-all", s, 0.55, 0.55, 1.0),
                 _run("cond-topk-prefix", s, 0.4, 0.4, 0.4), _run("cond-topk-prefix-oracle-all", s, 0.55, 0.55, 1.0)]
    v = {k[:2]: ok for k, ok in do.judge(_arms(runs))["verdicts"].items() if k[0] == "P"}
    assert v == {"P1": False, "P2": False, "P3": False, "P4": False}
    text = "\n".join(do.report(do.judge(_arms(runs)), 0, 39))
    assert "| cond-topk-prefix-oracle-all |" in text and "prefix - cond-topk" in text
