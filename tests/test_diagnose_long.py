"""scripts/diagnose_long.py: growth of a fixed world across the later cycles of a long run."""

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
