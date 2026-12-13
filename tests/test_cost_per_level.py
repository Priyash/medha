"""scripts/cost_per_level.py: the price of a level must be flat when the compute per level is flat, and its slope must be
what the construction says when the price doubles at each window (13 Dec; research/UNBOUNDED.md)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cpl = load("cost_per_level")


def run(seed, per_window, cycles=40, width=5, gain=1, arm="x"):
    """A synthetic run: it gains `gain` levels a cycle and spends per_window(k) evaluations in window k (k = 0, 1, ...;
    window k covers cycles 5k + 1 .. 5k + 5), spread evenly over the window's cycles."""
    reach, evals, total = [], [], 0.0
    for c in range(cycles):
        reach.append(gain * (c + 1))
        total += per_window(c // width) / width
        evals.append(total)
    return {"arm": arm, "seed": seed, "reach": reach, "diag": {"series": [{"evals": e} for e in evals]}}


def test_a_constant_price_has_slope_zero_and_never_hits_a_wall():
    runs = [run(s, lambda k: 500.0) for s in range(6)]
    rows = cpl.window_stats(runs, 5)
    assert len(rows) == 8 and [round(r["level"]) for r in rows] == [5, 10, 15, 20, 25, 30, 35, 40]
    assert all(abs(cpl.price(r) - 100.0) < 1e-6 for r in rows)
    assert abs(cpl.slope(rows)) < 1e-9 and cpl.horizon(rows) is None


def test_a_price_that_doubles_each_window_has_the_slope_the_construction_gives():
    runs = [run(s, lambda k: 500.0 * 2 ** k) for s in range(6)]
    rows = cpl.window_stats(runs, 5)
    assert abs(cpl.slope(rows) - math.log(2) / 5) < 1e-9          # 5 levels a window, price x2 a window
    # window 1 costs 200 a level; the first window above 3 x 200 = 600 is window 3 (800), so the horizon is window 2's level
    assert cpl.horizon(rows) == 15.0
    lo, hi = cpl.boot_slope(runs, 5)
    assert abs(lo - hi) < 1e-9 and abs(lo - math.log(2) / 5) < 1e-9     # identical runs: the interval collapses on the slope


def test_a_window_that_gains_nothing_is_charged_the_floor_not_dropped():
    flat = {"arm": "x", "seed": 0, "reach": [3] * 20, "diag": {"series": [{"evals": 10.0 * (c + 1)} for c in range(20)]}}
    rows = cpl.window_stats([flat], 5)
    assert all(r["gain"] <= 3 for r in rows) and cpl.price(rows[-1]) == rows[-1]["spend"] / cpl.FLOOR
    assert cpl.slope(rows) is None           # every window ends at the same level: there is no slope to fit
    assert cpl.curves(flat)[0][-1] == 3.0


def test_the_command_reads_a_results_folder_and_reports_the_numbers(tmp_path, capsys):
    for s in range(3):
        d = tmp_path / "arm-a"
        d.mkdir(exist_ok=True)
        (d / f"s{s}.json").write_text(json.dumps(run(s, lambda k: 400.0 * 1.5 ** k, arm="arm-a")))
    res = cpl.main([str(tmp_path), "--arms", "arm-a", "arm-missing", "--seeds", "0", "2", "--max-depth", "40",
                    "--json", str(tmp_path / "out.json")])
    assert len(res) == 1 and res[0]["arm"] == "arm-a" and res[0]["n"] == 3
    assert abs(res[0]["slope"] - math.log(1.5) / 5) < 1e-9
    out = capsys.readouterr().out
    assert "price doubles every" in out and "depth cap (40)" in out        # all three runs end at the cap, and say so
    assert json.loads((tmp_path / "out.json").read_text())["arms"][0]["horizon3"] == res[0]["horizon3"]


def test_the_registered_classification_is_applied_as_written():
    flat = [run(s, lambda k: 500.0) for s in range(6)]
    rising = [run(s, lambda k: 500.0 * 2 ** k) for s in range(6)]
    stalled = [{"arm": "x", "seed": s, "reach": [3] * 40, "diag": {"series": [{"evals": 10.0 * (c + 1)} for c in range(40)]}}
               for s in range(6)]

    def cls(runs, max_depth=None):
        lo, hi = cpl.boot_slope(runs, 5)
        return cpl.classify(lo, hi, [cpl.curves(m)[0][-1] for m in runs], max_depth)

    assert cls(flat, 96) == "FLAT" and cls(rising, 96) == "RISING"
    assert cls(flat, 40) == "CAPPED"                      # every run ends at the depth cap: the world stopped them
    assert cls(stalled, 96) == "INCONCLUSIVE"            # no slope to fit
    # a flat price that stops below level 12 is not called FLAT
    short = [run(s, lambda k: 500.0, cycles=40, gain=0.2) for s in range(6)]
    assert cls(short, 96) == "INCONCLUSIVE"
    out = cpl.report("x", stalled, 5, 96)
    assert out["class"] == "INCONCLUSIVE" and out["stalled_windows"] == 7


def test_a_contrast_is_paired_by_seed_and_collapses_on_identical_runs():
    better = [run(s, lambda k: 500.0, gain=1.0) for s in range(6)]
    worse = [run(s, lambda k: 500.0, gain=0.5) for s in range(6)]
    c = cpl.contrast(better, worse, 5)
    assert c["n"] == 6 and c["level_diff"] == 20.0 and c["level_lo"] == c["level_hi"] == 20.0
    same = cpl.contrast(better, better, 5)
    assert same["level_diff"] == 0.0 and same["level_lo"] == same["level_hi"] == 0.0 and same["slope_diff"] == 0.0
    # a seed only one arm has is not paired; fewer than three common seeds give no contrast
    assert cpl.contrast(better[:2], worse, 5) is None
    shifted = [run(s + 100, lambda k: 500.0) for s in range(6)]
    assert cpl.contrast(better, shifted, 5) is None


def test_the_command_prints_the_contrasts_it_is_asked_for(tmp_path, capsys):
    for arm, gain in (("big", 1.0), ("small", 0.5)):
        d = tmp_path / arm
        d.mkdir()
        for s in range(4):
            (d / f"s{s}.json").write_text(json.dumps(run(s, lambda k: 500.0 * 1.2 ** k, gain=gain, arm=arm)))
    res = cpl.main([str(tmp_path), "--arms", "big", "small", "--seeds", "0", "3", "--contrast", "big:small", "big:absent",
                    "--json", str(tmp_path / "o.json")])
    out = capsys.readouterr().out
    assert "big minus small (4 seeds, paired): final level +20.00" in out and "absent" not in out
    saved = json.loads((tmp_path / "o.json").read_text())
    assert [a["arm"] for a in saved["arms"]] == ["big", "small"] and saved["contrasts"][0]["a"] == "big"
    assert len(res) == 2
