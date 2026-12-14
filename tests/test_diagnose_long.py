"""scripts/eval/diagnose_long.py: growth of a fixed world across the later cycles of a long run."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import diagnose_long as dlong  # noqa: E402


def _run(arm, seed, curve, snaps=(20, 40, 60, 80)):
    """A fake instrumented run. curve(t, age) is the pass rate of the system of cycle t on the world of cycle age."""
    rows = []
    for t in snaps:
        for age in snaps:
            p = curve(t, age)
            rows.append({"t": t, "age": age, "depth": [2, 4], "pass": [1] * round(10 * p) + [0] * (10 - round(10 * p)),
                         "cover": [1, 1]})
    return {"arm": arm, "seed": seed, "library": 20, "search_evals": 1000, "diag": {"snaps": list(snaps), "capability": rows}}


def _write(folder, runs):
    for m in runs:
        d = folder / m["arm"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"s{m['seed']}.json").write_text(json.dumps(m))


def test_growth_blocks_acceleration_and_the_readings(tmp_path):
    flat = lambda t, age: 0.5                                                  # noqa: E731
    creep = lambda t, age: 0.4 + 0.1 * (t - 20) / 20 if t >= age else 0.3     # noqa: E731  +0.1 per block, every block
    slowing = lambda t, age: {20: 0.4, 40: 0.5, 60: 0.6, 80: 0.6}[t]           # noqa: E731
    runs = []
    for s in range(6):
        runs += [_run("reference", s, slowing), _run("cond-topk", s, flat), _run("cond-topk-mdl", s, creep)]
    _write(tmp_path, runs)
    out = dlong.analyse(dlong.load(tmp_path))
    ref, mdl = out["arms"]["reference"], out["arms"]["cond-topk-mdl"]
    assert round(ref["g1"]["mean"], 3) == 0.1 and round(ref["g2"]["mean"], 3) == 0.0        # 40 -> 60 and 60 -> 80
    assert round(ref["A"]["mean"], 3) == -0.1 and round(ref["L"]["mean"], 3) == 0.1
    assert round(mdl["g1"]["mean"], 3) == 0.1 and round(mdl["g2"]["mean"], 3) == 0.1 and abs(mdl["A"]["mean"]) < 1e-9
    assert out["arms"]["cond-topk"]["L"]["mean"] == 0
    v = out["verdicts"]
    assert v["cond-topk-mdl: g2 > 0"] and not v["reference: g2 > 0"] and not v["cond-topk-mdl: speeding up (A > 0)"]
    assert v["H3: cond-topk-mdl's L exceeds the reference's by >= 0.03"]                       # 0.2 against 0.1
    assert not v["H4: cond-topk's lift on the moving world persists (>= 0.05)"]               # 0.5 against the reference's 0.6
    assert "# Growth on a fixed world" in "\n".join(dlong.report(out))


def test_the_seed_window_and_runs_without_four_snapshots(tmp_path):
    runs = [_run("reference", s, lambda t, a: 0.5) for s in range(4)] + [_run("reference", 9, lambda t, a: 0.5, snaps=(10, 20, 30))]
    _write(tmp_path, runs)
    assert len(dlong.load(tmp_path)["reference"]) == 5
    assert set(dlong.load(tmp_path, (0, 2))["reference"]) == {0, 1, 2}
    out = dlong.analyse(dlong.load(tmp_path))
    assert out["arms"]["reference"]["n"] == 4                    # the run with three snapshots is left out


def test_the_library_cap_control_is_read_against_the_capped_arm_by_seed(tmp_path):
    def with_lib(m, library, evals):
        m["diag"]["series"] = [{"c": c, "library": library} for c in range(1, 81)]
        m["diag"]["total_evals"] = evals
        return m

    slow = lambda t, age: {20: 0.4, 40: 0.5, 60: 0.6, 80: 0.6}[t]              # noqa: E731
    creep = lambda t, age: {20: 0.4, 40: 0.5, 60: 0.6, 80: 0.7}[t]             # noqa: E731
    runs = []
    for s in range(6):
        runs += [with_lib(_run("reference", s, slow), 20, 700), with_lib(_run("cond-topk-mdl", s, slow), 64, 800),
                 with_lib(_run("cond-topk-mdl-cap256", s, creep), 150, 1000)]
    _write(tmp_path, runs)
    arms = dlong.load(tmp_path)
    cc = dlong.analyse(arms)["cap_control"]
    assert cc["n"] == 6 and cc["library"] == 150 and cc["library_capped"] == 64 and cc["share_over_64"] == 1.0
    assert round(cc["diff"]["L"]["mean"], 3) == 0.1 and round(cc["diff"]["cap"]["mean"], 3) == 0.1
    assert cc["diff"]["evals"]["mean"] == 200
    v = cc["verdicts"]
    assert v["K1: the cap is lifted (library > 64 in >= 90% of seeds, >= 100 on average)"]
    assert not v["K2: the level on the moving world is within +-0.05 of the capped arm's"]        # +0.1
    assert not v["K3: L does not exceed the capped arm's by >= 0.03"]                            # +0.1
    assert v["K4: more evaluations than the capped arm"]
    assert "The library cap" in "\n".join(dlong.report(dlong.analyse(arms)))
    # a control whose library never passed 64, with the same level and growth, fails K1 only
    runs = [with_lib(_run("cond-topk-mdl", s, slow), 64, 800) for s in range(6)] + \
           [with_lib(_run("cond-topk-mdl-cap256", s, slow), 64, 800) for s in range(6)]
    folder = tmp_path / "second"
    _write(folder, runs)
    v = dlong.analyse(dlong.load(folder))["cap_control"]["verdicts"]
    assert not v["K1: the cap is lifted (library > 64 in >= 90% of seeds, >= 100 on average)"]
    assert v["K2: the level on the moving world is within +-0.05 of the capped arm's"] and \
        v["K3: L does not exceed the capped arm's by >= 0.03"] and not v["K4: more evaluations than the capped arm"]
    without = {k: x for k, x in arms.items() if k != "cond-topk-mdl"}                           # no control without both arms
    assert dlong.analyse(without)["cap_control"] is None
