"""scripts/eval/cost_per_level.py: the price of a level must be flat when the compute per level is flat, and its slope must be
what the construction says when the price doubles at each window (13 Dec; research/UNBOUNDED.md)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, next((ROOT / "scripts").glob(f"*/{name}.py")))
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


def world(seed, f, per=5000.0, cycles=40, noise=0.0):
    """A synthetic run whose level is f(cumulative evaluations) (plus noise), spending `per` evaluations a cycle."""
    import random
    rng = random.Random(seed)
    reach, evals, total = [], [], 0.0
    for _ in range(cycles):
        total += per
        evals.append(total)
        reach.append(max(0.0, f(total) + noise * rng.gauss(0, 1)))
    return {"arm": "x", "seed": seed, "reach": reach, "diag": {"series": [{"evals": e} for e in evals]}}


def test_a_world_with_a_ceiling_is_called_bounded_when_the_early_data_already_bend():
    # level = 14 E / (E + 30000): the E. coli "hyperbolic" form. The first half of the run sees most of the bend.
    runs = [world(s, lambda e: 14 * e / (e + 30000.0), noise=0.15) for s in range(8)]
    w = cpl.wiser_test(runs)
    assert w["verdict"] == "BOUNDED" and w["rmse"]["hyperbola"] < 0.5 * min(w["rmse"]["power"], w["rmse"]["log"], w["rmse"]["line"])
    assert 13.0 < w["at_10x"]["hyperbola"] < 15.0       # the fitted law has an asymptote (14, up to the noise) and keeps it
    assert w["at_10x"]["hyperbola"] < w["at_10x"]["line"]


def test_a_world_that_keeps_climbing_is_never_called_bounded():
    # a straight line can always be mimicked by a very distant asymptote, so the honest verdict is "undecided", never "bounded"
    for f in (lambda e: e / 8000.0, lambda e: 2.0 * math.log1p(e / 5000.0), lambda e: (1e-4 * e + 1) ** 0.55 - 1):
        runs = [world(s, f, noise=0.15) for s in range(8)]
        w = cpl.wiser_test(runs)
        assert w["verdict"] != "BOUNDED"
        assert w["rmse"][w["best_unbounded"]] <= w["rmse"]["hyperbola"] * 1.15


def test_the_fit_needs_enough_seeds_and_cycles_and_the_command_prints_it(tmp_path, capsys):
    assert cpl.wiser_test([world(s, lambda e: e / 8000.0) for s in range(2)]) is None
    assert cpl.wiser_test([world(s, lambda e: e / 8000.0, cycles=10) for s in range(6)]) is None
    d = tmp_path / "w"
    d.mkdir()
    for s in range(6):
        (d / f"s{s}.json").write_text(json.dumps({**world(s, lambda e: 14 * e / (e + 30000.0), noise=0.1), "arm": "w"}))
    res = cpl.main([str(tmp_path), "--arms", "w", "--fit", "--json", str(tmp_path / "o.json")])
    out = capsys.readouterr().out
    assert "held-out RMSE" in out and "BOUNDED" in out and "levels at 2x / 10x" in out
    assert res[0]["wiser"]["verdict"] == "BOUNDED" and json.loads((tmp_path / "o.json").read_text())["arms"][0]["wiser"]


def test_a_world_whose_price_falls_as_it_climbs_is_called_unbounded_and_not_bounded():
    # level = (c E + 1)^p - 1 with p > 1: a library that makes each level cheaper than the last (the first hierarchy pilot's
    # shape). No ceiling can fit it better than an accelerating law, and the verdict says so.
    for p, c in ((1.5, 2e-5), (1.8, 1e-5)):
        runs = [world(s, lambda e: (c * e + 1) ** p - 1, noise=0.15) for s in range(8)]
        w = cpl.wiser_test(runs)
        assert w["verdict"] == "UNBOUNDED" and w["best_unbounded"] == "power"
        assert w["rmse"]["power"] < 0.5 * w["rmse"]["hyperbola"] and w["diff_lo"] > 0


def test_the_compute_unit_can_include_the_admission_tests_or_count_primitive_steps():
    r = run(0, lambda k: 500.0)
    for s in r["diag"]["series"]:
        s["admission_evals"], s["steps"] = 10.0, 3.0 * s["evals"]
    last = r["diag"]["series"][-1]["evals"]
    try:
        cpl.COMPUTE = "total"            # the admission tests are compute too: 10 a cycle, 40 cycles
        assert abs(cpl.curves(r)[1][-1] - (last + 400.0)) < 1e-9
        cpl.COMPUTE = "steps"
        assert abs(cpl.curves(r)[1][-1] - 3.0 * last) < 1e-9
        cpl.COMPUTE = "search"           # the registered measure, and the default
        assert abs(cpl.curves(r)[1][-1] - last) < 1e-9
        old = run(1, lambda k: 500.0)    # a run made before 13 Dec has neither field: it must not fail
        cpl.COMPUTE = "total"
        assert abs(cpl.curves(old)[1][-1] - old["diag"]["series"][-1]["evals"]) < 1e-9
    finally:
        cpl.COMPUTE = "search"


def test_retention_is_the_share_of_audited_tasks_the_last_audit_solved():
    r = run(0, lambda k: 500.0)
    r["diag"]["series"][9]["audit"] = {"1": [2, 2], "5": [2, 2], "9": [2, 2], "10": [2, 2]}
    r["diag"]["series"][19]["audit"] = {"1": [2, 2], "5": [0, 2], "9": [2, 2], "10": [2, 2]}     # the last one counts
    ret = cpl.retention([r])
    assert ret["n"] == 1 and abs(ret["all"] - 0.75) < 1e-9
    assert abs(ret["shallow_half"] - 0.5) < 1e-9 and abs(ret["deep_half"] - 1.0) < 1e-9
    assert cpl.retention([run(1, lambda k: 500.0)]) is None          # no audit, nothing to report


def test_a_contrast_also_reports_the_paired_difference_in_what_the_last_audit_solves(tmp_path, capsys):
    def audited(seed, solved, arm="x"):
        r = run(seed, lambda k: 500.0, arm=arm)
        r["diag"]["series"][9]["audit"] = {"1": [10, 10], "9": [10, 10]}                       # an earlier audit does not count
        r["diag"]["series"][19]["audit"] = {"1": [solved, 10], "9": [solved, 10]}
        return r
    keep = [audited(s, 10) for s in range(6)]
    lose = [audited(s, 2) for s in range(6)]
    c = cpl.contrast(keep, lose, 5)
    assert abs(c["retention_diff"] - 0.8) < 1e-9 and abs(c["retention_lo"] - 0.8) < 1e-9 and abs(c["retention_hi"] - 0.8) < 1e-9
    # one arm never audited, or fewer than three seeds audited in both: no retention difference, and nothing else moves
    plain = [run(s, lambda k: 500.0) for s in range(6)]
    c2 = cpl.contrast(keep, plain, 5)
    assert c2["retention_diff"] is None and c2["retention_lo"] is None and c2["level_diff"] == 0.0
    assert cpl.contrast(keep[:3] + plain[3:], keep, 5)["retention_diff"] is not None      # 3 audited seeds in both are enough
    assert cpl.contrast(keep[:2] + plain[2:], keep, 5)["retention_diff"] is None
    # the level and slope intervals are the same with and without the audits (the retention has its own random stream)
    c3 = cpl.contrast([dict(r, diag={"series": [{"evals": x["evals"]} for x in r["diag"]["series"]]}) for r in keep], plain, 5)
    assert (c3["level_lo"], c3["level_hi"], c3["slope_lo"], c3["slope_hi"]) == (c2["level_lo"], c2["level_hi"], c2["slope_lo"], c2["slope_hi"])
    # the command prints it
    for arm, solved in (("keep", 10), ("lose", 2)):
        d = tmp_path / arm
        d.mkdir()
        for s in range(4):
            (d / f"s{s}.json").write_text(json.dumps(audited(s, solved, arm)))
    cpl.main([str(tmp_path), "--arms", "keep", "lose", "--seeds", "0", "3", "--contrast", "keep:lose"])
    assert "last audit +0.80 [+0.80, +0.80]" in capsys.readouterr().out
