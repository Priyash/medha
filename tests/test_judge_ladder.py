"""scripts/eval/judge_ladder.py: the conditions of research/UNBOUNDED.md section 16 (and 14), as code, judged on made-up reports."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, next((ROOT / "scripts").glob(f"*/{name}.py")))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


jl = load("judge_ladder")


def rows(n_levels=90, base=10000.0, top_factor=2.0):
    """Windows of 5 levels each; the price a level starts at `base` and rises to top_factor times that at the end."""
    out = []
    for i in range(1, n_levels // 5 + 1):
        out.append({"cycles": [5 * i - 1, 5 * i + 4], "level": 5.0 * i, "gain": 5.0,
                    "spend": 5.0 * base * (1 + (top_factor - 1) * i / (n_levels // 5))})
    return out


def arm(name, final, cls="FLAT", retention=1.0, fit="UNDECIDED", top_factor=2.0):
    ret = None if retention is None else {"n": 20, "all": retention, "shallow_half": retention, "deep_half": retention}
    return {"arm": name, "n": 20, "final_level": final, "slope": 0.016, "slope_lo": 0.012, "slope_hi": 0.02, "class": cls,
            "rows": rows(top_factor=top_factor), "wiser": {"verdict": fit}, "retention": ret}


def con(a, b, d, lo, hi, rd=None, rlo=None, rhi=None):
    return {"a": a, "b": b, "n": 20, "level_diff": d, "level_lo": lo, "level_hi": hi, "retention_diff": rd, "retention_lo": rlo,
            "retention_hi": rhi}


def write_confirm4(folder, **over):
    F, C, F256, RT, A = ("ladder-w1-hier-finish-new", "ladder-w1-hier-audit256", "ladder-w1-hier-finish256", "ladder-w1-hier-retire",
                         "ladder-w1-hier-audit")
    arms = [arm(F, 82.0, retention=over.get("ret", 1.0), top_factor=4.0), arm(C, 30.0, "INCONCLUSIVE", 0.6), arm(F256, 70.0), arm(A, 30.0, "INCONCLUSIVE", 0.6),
            arm(RT, 96.0, "CAPPED", 0.12), arm("ladder-w4-hier-finish-new", 20.0), arm("ladder-w4-hier-audit256", 12.0),
            arm("iid-hier-finish-new", over.get("iid", 4.0), "INCONCLUSIVE")]
    cons = [con(F, C, 52.0, 48.0, 56.0), con(F, RT, -14.0, -20.0, -8.0, 0.88, 0.85, 0.9), con(F, F256, 12.0, 8.0, 16.0),
            con("ladder-w4-hier-finish-new", "ladder-w4-hier-audit256", 8.0, 5.0, 11.0), con(C, A, 0.0, -1.0, 1.0), con(RT, A, 66.0, 60.0, 70.0)]
    r = Path(folder) / "report"
    r.mkdir(parents=True)
    (r / "cost_per_level.json").write_text(json.dumps({"arms": arms, "contrasts": cons}))
    tot = [dict(a, **{"class": "FLAT"}) for a in arms]
    (r / "cost_per_level_total.json").write_text(json.dumps({"arms": tot, "contrasts": []}))
    for name, macros in ((A, 40), (C, 60)):
        d = Path(folder) / name
        d.mkdir()
        for s in range(3):
            (d / f"s{s}.json").write_text(json.dumps({"arm": name, "seed": s, "diag": {"series": [{"macros": macros}] * 10}}))


def test_all_five_conditions_true_makes_the_headline_and_every_prediction_is_judged(tmp_path, capsys):
    write_confirm4(tmp_path / "c4")
    V, verdict = jl.main([str(tmp_path / "c4"), "--study", "confirm4", "--seeds", "0", "2"])
    out = capsys.readouterr().out
    assert verdict is True and "HEADLINE conditions" in out and ": MADE" in out
    for k in ("F1", "F2a", "F2b", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12", "F13"):
        assert V.get(k) is True, (k, out)
    assert "Numbers for the registered sentence" in out and "top third" in out


def test_one_failed_condition_blocks_the_headline_and_is_named(tmp_path, capsys):
    write_confirm4(tmp_path / "c4", ret=0.85)                      # the last audit solves 0.85, under the 0.9 the registration asked for
    V, verdict = jl.main([str(tmp_path / "c4"), "--study", "confirm4", "--seeds", "0", "2"])
    out = capsys.readouterr().out
    assert verdict is False and V.get("F4") is False and "NOT MADE; failed: (d'')" in out
    write_confirm4(tmp_path / "c4b", iid=9.0)                      # the negative control climbs
    V, verdict = jl.main([str(tmp_path / "c4b"), "--study", "confirm4", "--seeds", "0", "2"])
    assert verdict is False and V.get("F9") is False and "(e'')" in capsys.readouterr().out


def test_a_missing_arm_is_missing_not_true(tmp_path, capsys):
    write_confirm4(tmp_path / "c4")
    p = tmp_path / "c4" / "report" / "cost_per_level.json"
    d = json.loads(p.read_text())
    d["arms"] = [a for a in d["arms"] if a["arm"] != "iid-hier-finish-new"]
    p.write_text(json.dumps(d))
    V, verdict = jl.main([str(tmp_path / "c4"), "--study", "confirm4", "--seeds", "0", "2"])
    out = capsys.readouterr().out
    assert V.get("F9") is None and verdict is not True and "missing: (e'')" in out


def test_the_ratio_of_the_top_to_the_middle_prices_is_what_the_registration_says():
    a = arm("x", 90.0, top_factor=2.0)
    r = jl.ratio(a)
    assert 1.3 < r < 1.45                                          # a price that doubles over the climb: the median of the top windows over that of the middle ones
    flat = arm("y", 90.0, top_factor=1.0)
    assert abs(jl.ratio(flat) - 1.0) < 1e-9
    assert jl.thirds(flat) == 1.0 or abs(jl.thirds(flat) - 1.0) < 1e-9


def test_the_confirm3_statements_are_judged_too(tmp_path, capsys):
    R, A = "ladder-w1-hier-retire", "ladder-w1-hier-audit"
    arms = [arm(R, 96.0, retention=0.12), arm(A, 30.0, "INCONCLUSIVE", 0.6), arm("iid-hier-retire", 4.0, "INCONCLUSIVE"),
            arm("ladder-w1-nk-audit", 4.0, "INCONCLUSIVE"), arm("ladder-w1-retire", 20.0, "INCONCLUSIVE"),
            arm("ladder-w1-hier-retire4", 94.0), arm("ladder-w1-hier-retire16", 95.0), arm("ladder-w4-hier-retire", 30.0),
            arm("ladder-w4-hier-audit", 15.0, "INCONCLUSIVE")]
    cons = [con(R, A, 66.0, 60.0, 70.0), con(R, "ladder-w1-retire", 76.0, 70.0, 80.0), con("ladder-w1-hier-retire4", R, -2.0, -4.0, 0.0),
            con("ladder-w1-hier-retire16", R, -1.0, -2.0, 0.0), con("ladder-w4-hier-retire", "ladder-w4-hier-audit", 15.0, 10.0, 20.0)]
    rep = tmp_path / "c3" / "report"
    rep.mkdir(parents=True)
    (rep / "cost_per_level.json").write_text(json.dumps({"arms": arms, "contrasts": cons}))
    (rep / "cost_per_level_total.json").write_text(json.dumps({"arms": [dict(a, **{"class": "FLAT"}) for a in arms], "contrasts": []}))
    (rep / "cost_per_level_steps.json").write_text(json.dumps({"arms": [dict(a, **{"class": "RISING"}) for a in arms], "contrasts": []}))
    for name, macros_c100 in ((A, 30), (R, 3)):
        d = tmp_path / "c3" / name
        d.mkdir()
        for s in range(3):
            (d / f"s{s}.json").write_text(json.dumps({"arm": name, "seed": s, "diag": {"series": [{"macros": macros_c100}] * 100}}))
    V, verdict = jl.main([str(tmp_path / "c3"), "--study", "confirm3", "--seeds", "0", "2"])
    out = capsys.readouterr().out
    assert verdict is True
    for k in ("R1", "R2a", "R2b", "R3", "R4", "R5a", "R5b", "R6a", "R6b", "R7", "R8", "R9", "R10a"):
        assert V.get(k) is True, (k, out)                           # R5b: the made-up control's retention is 0.6 in both halves, and 0.6 - 0.12 >= 0.2
    assert V.get("R10b") is False                                   # the made-up report calls the steps unit RISING
