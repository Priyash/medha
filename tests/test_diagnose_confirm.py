"""scripts/analysis/diagnose_confirm.py: the pre-registered confirmation (C1-C4) is judged by code, on the seed window only."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import diagnose_confirm as dc  # noqa: E402
import diagnose_report as dr  # noqa: E402


def _rate(p, n=10):
    return [1] * round(n * p) + [0] * (n - round(n * p))


def _run(arm, seed, p20, p40, big, evals):
    """A fake instrumented 40-cycle run: deployed pass p20 at cycle 20, p40 at cycle 40, big at 4x budget."""
    def row(t, p, big=None):
        r = {"t": t, "age": t, "depth": [2, 12] * 5, "pass": _rate(p), "cover": [1] * 10}
        if big is not None:
            r["pass_big"] = _rate(big)
        return r
    series = [{"c": c, "train_solved": 5, "admitted": 0, "library": 5, "sealed": 0.5} for c in range(1, 41)]
    return {"arm": arm, "seed": seed, "late_reach": 5.0, "late_sealed": 0.5, "reach": [4] * 40,
            "diag": {"snaps": [20, 40], "depths": [2], "per": 1, "capability": [row(20, p20), row(40, p40, big)],
                     "series": series, "phase_evals": {"wake": evals // 2, "eval": evals // 2}, "total_evals": evals,
                     "macros": {}, "policy": {}}}


def _arms(runs):
    arms = {}
    for m in runs:
        arms.setdefault(m["arm"], {})[m["seed"]] = m
    return arms


def test_a_confirmed_lift_passes_all_four():
    runs = []
    for s in range(60, 66):
        runs += [_run("reference", s, 0.5, 0.5, 0.8, 1000), _run("cond-topk", s, 0.8, 0.8, 0.9, 800)]
    res = dc.confirm(_arms(runs))
    assert res["verdicts"] and all(res["verdicts"].values())
    assert round(res["diff"]["cap"]["mean"], 3) == 0.3 and round(res["diff"]["cap_big"]["mean"], 3) == 0.1
    assert round(res["evals"]["ratio"], 2) == 0.8 and res["own_gain"]["mean"] == 0 and res["seeds"] == list(range(60, 66))


def test_no_lift_with_a_small_saving_and_still_growing_fails_all_four():
    runs = []
    for s in range(60, 66):
        runs += [_run("reference", s, 0.5, 0.5, 0.6, 1000), _run("cond-topk", s, 0.3, 0.5, 0.7, 950)]
    v = dc.confirm(_arms(runs))["verdicts"]
    by = {k[:2]: ok for k, ok in v.items()}
    assert by == {"C1": False, "C2": False, "C3": False, "C4": False}       # no lift at the fixed budget; 5% saving; +0.2 own gain; a lift only at 4x


def test_the_ci_must_exclude_zero_and_the_window_decides_which_seeds_count():
    good = [_run("reference", s, 0.5, 0.5, 0.5, 1000) for s in range(60, 64)] + \
           [_run("cond-topk", s, 0.5, 0.6 if s % 2 else 0.7, 0.5, 800) for s in range(60, 64)]
    bad = [_run("reference", s, 0.5, 0.9, 0.5, 1000) for s in range(0, 4)] + \
          [_run("cond-topk", s, 0.5, 0.1, 0.5, 800) for s in range(0, 4)]     # the exploratory seeds point the other way
    arms = _arms(good + bad)
    inside = dc.confirm(dc.window(arms, 60, 99))
    pooled = dc.confirm(arms)
    c1 = next(k for k in inside["verdicts"] if k.startswith("C1"))
    assert inside["verdicts"][c1] and not pooled["verdicts"][c1]
    assert inside["seeds"] == [60, 61, 62, 63] and len(pooled["seeds"]) == 8


def test_the_report_and_the_files(tmp_path):
    folder = tmp_path / "diagnose"
    for m in [_run("reference", s, 0.5, 0.5, 0.8, 1000) for s in range(60, 63)] + \
             [_run("cond-topk", s, 0.8, 0.8, 0.9, 800) for s in range(60, 63)]:
        (folder / m["arm"]).mkdir(parents=True, exist_ok=True)
        (folder / m["arm"] / f"s{m['seed']}.json").write_text(json.dumps(m))
    dc.main([str(folder), "--seeds", "60", "99", "--out", str(tmp_path / "out")])
    text = (tmp_path / "out" / "confirm.md").read_text()
    assert "HOLDS  C1" in text and "WARNING: 3 paired seeds, 40 were pre-registered" in text
    assert json.loads((tmp_path / "out" / "confirm.json").read_text())["evals"]["reference"] == 1000
    assert dr.load(folder)["cond-topk"][60]["arm"] == "cond-topk"
