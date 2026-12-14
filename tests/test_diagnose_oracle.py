"""scripts/analysis/diagnose_oracle.py: the oracle study's pre-registered readings (Q1-Q6), judged on a seed window by code."""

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


def test_the_anchored_miner_readings_d1_to_d6():
    runs = []
    for s in range(8):
        runs += [_run("cond-topk", s, 0.4, 0.5, 0.4), _run("cond-topk-prefix-oracle-all", s, 0.8, 0.8, 1.0),
                 _run("cond-topk-prefix", s, 0.5, 0.5, 0.4), _run("cond-topk-anchored", s, 0.5, 0.5, 0.4),
                 _run("cond-topk-prefix-anchored", s, 0.5, 0.7, 0.8)]
    res = do.judge(_arms(runs))
    v = {k[:2]: ok for k, ok in res["verdicts"].items() if k[0] == "D"}
    # anchored alone +0.0 (D1 fails), prefix-anchored +0.2 over cond-topk (D2) and +0.2 over prefix (D3), synergy:
    # (0.7 - 0.5) - (0.5 - 0.5) = +0.2 (D4), own change +0.2 (D5), half of the ceiling (0.2 >= 0.5 * 0.3 = 0.15) (D6)
    assert v == {"D1": False, "D2": True, "D3": True, "D4": True, "D5": True, "D6": True}
    assert round(res["synergy"]["mean"], 3) == 0.2
    text = "\n".join(do.report(res, 0, 39))
    assert "| cond-topk-prefix-anchored |" in text and "- prefix-anchored - cond-topk: deployed pass" in text
    assert "(prefix-anchored - anchored) - (prefix - cond-topk), deployed pass: +0.200" in text


def test_the_composition_mining_readings_e1_to_e5():
    def runs_of(compose20, compose40, prefix_compose40):
        out = []
        for s in range(8):
            out += [_run("cond-topk", s, 0.4, 0.5, 0.4), _run("cond-topk-prefix", s, 0.5, 0.5, 0.4),
                    _run("cond-topk-prefix-anchored", s, 0.5, 0.6, 0.5), _run("cond-topk-compose", s, compose20, compose40, 0.5),
                    _run("cond-topk-prefix-compose", s, 0.5, prefix_compose40, 0.9)]
        return out
    # compose alone +0.1 over cond-topk (E1), prefix-compose +0.4 over it (E2), +0.3 over prefix-anchored (E3), +0.4 over
    # prefix (E4), and its own cycle-20 -> 40 change is +0.4 (E5)
    res = do.judge(_arms(runs_of(0.5, 0.6, 0.9)))
    v = {k[:2]: ok for k, ok in res["verdicts"].items() if k[0] == "E"}
    assert v == {"E1": True, "E2": True, "E3": True, "E4": True, "E5": True}
    # composition that changes nothing fails every reading
    res = do.judge(_arms(runs_of(0.5, 0.5, 0.5)))
    v = {k[:2]: ok for k, ok in res["verdicts"].items() if k[0] == "E"}
    assert v == {"E1": False, "E2": False, "E3": False, "E4": False, "E5": False}
    text = "\n".join(do.report(res, 0, 39))
    assert "| cond-topk-prefix-compose |" in text and "- prefix-compose - cond-topk: deployed pass" in text


def _n_runs(norm_hier40):
    runs = []
    for s in range(8):
        runs += [_run("cond-topk", s, 0.4, 0.5, 0.4), _run("cond-topk-prefix", s, 0.5, 0.5, 0.4),
                 _run("cond-topk-prefix-norm", s, 0.5, 0.6, 0.5), _run("cond-topk-prefix-anchored-norm", s, 0.5, 0.7, 0.6),
                 _run("cond-topk-prefix-hier", s, 0.5, 0.5, 0.4), _run("cond-topk-prefix-norm-hier", s, 0.5, norm_hier40, 0.5),
                 _run("cond-topk-prefix-oracle-propose", s, 0.8, 0.9, 1.0)]
    return runs


def test_the_ceiling_of_any_miner_and_the_realistic_ones_n1_to_n8():
    res = do.judge(_arms(_n_runs(0.6)))
    v = {k[:2]: ok for k, ok in res["verdicts"].items() if k[0] == "N"}
    # perfect proposals +0.4 over cond-topk (N1); prefix +0.0 (N2 fails); norm +0.1 over prefix (N3); anchored-norm +0.1 over
    # norm (N4); the best realistic arm is +0.2 over cond-topk of a 0.4 gap = 0.5 (N5); hier +0.0 over prefix (N6 fails);
    # norm-hier +0.1 over hier (N8); the anchored-norm arm's own change is +0.2 (N7)
    assert v == {"N1": True, "N2": False, "N3": True, "N4": True, "N5": True, "N6": False, "N7": True, "N8": True}
    # canonical form that adds nothing to the token-space miner fails N8 alone
    v0 = {k[:2]: ok for k, ok in do.judge(_arms(_n_runs(0.5)))["verdicts"].items() if k[0] == "N"}
    assert v0["N8"] is False and v0["N1"] is True
    assert round(res["gap_closed"]["cond-topk-prefix-anchored-norm"], 2) == 0.5
    text = "\n".join(do.report(res, 0, 39))
    assert "share of the gap to perfect proposals closed" in text and "| cond-topk-prefix-oracle-propose |" in text


def test_the_confirmation_readings_of_the_token_space_miner_h1_to_h3():
    def runs_of(hier40, hier_evals):
        out = []
        for s in range(8):
            out += [_run("cond-topk", s, 0.4, 0.5, 0.4, evals=1000), _run("cond-topk-prefix", s, 0.5, 0.52, 0.4, evals=1000),
                    _run("cond-topk-prefix-hier", s, 0.5, hier40, 0.5, evals=hier_evals)]
        return out
    # +0.1 over cond-topk (H1), +0.08 over the prefix arm (H2), 5% more evaluations (H3)
    v = {k[:2]: ok for k, ok in do.judge(_arms(runs_of(0.6, 1050)))["verdicts"].items() if k[0] == "H"}
    assert v == {"H1": True, "H2": True, "H3": True}
    # 30% more evaluations fails H3 alone; a lift of +0.02 fails H1 and H2
    v = {k[:2]: ok for k, ok in do.judge(_arms(runs_of(0.6, 1300)))["verdicts"].items() if k[0] == "H"}
    assert v == {"H1": True, "H2": True, "H3": False}
    v = {k[:2]: ok for k, ok in do.judge(_arms(runs_of(0.52, 1000)))["verdicts"].items() if k[0] == "H"}
    assert v == {"H1": False, "H2": False, "H3": True}
