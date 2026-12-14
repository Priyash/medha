"""scripts/run/diagnose_leads.py and diagnose_report.py: instrumenting a run must not change it, and the measures must
mean what they say."""

import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, next((ROOT / "scripts").glob(f"*/{name}.py")))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dl, dr = load("diagnose_leads"), load("diagnose_report")


def test_min_symbols_counts_the_fewest_symbols_that_write_the_steps_exactly():
    steps = ("a", "b", "c", "d", "e")
    prim = [("a",), ("b",), ("c",), ("d",), ("e",), ("z",)]
    assert dl.min_symbols(steps, prim) == 5                                   # primitives only
    assert dl.min_symbols(steps, prim + [("a", "b", "c")]) == 3
    assert dl.min_symbols(steps, prim + [("a", "b", "c"), ("d", "e")]) == 2
    assert dl.min_symbols(steps, prim + [("b", "c", "d")]) == 3               # a macro mid-way still counts
    assert dl.min_symbols(steps, prim + [("a", "c")]) == 5                    # a near miss does not
    assert dl.min_symbols((), prim) == 0


def test_instrumenting_a_run_changes_nothing_and_measures_what_it_says(tmp_path):
    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun

    for arm in ("reference", "no-policy"):
        cfg = lead_config(arm, 4)
        random.seed(3)
        plain = CACRun(cfg, "cac", 3, tmp_path / "p", backend=NullBackend()).run(log=lambda *_: None)
        random.seed(3)
        run = dl.DiagRun(cfg, "cac", 3, tmp_path / "d", backend=NullBackend(), snaps=(2, 4), dsnaps=(3, 9),
                         depths=(2, 4), per=2)
        diag = run.run(log=lambda *_: None)
        assert [c["reach"] for c in diag["cycles"]] == [c["reach"] for c in plain["cycles"]], arm
        assert [c["search_evals"] for c in diag["cycles"]] == [c["search_evals"] for c in plain["cycles"]], arm
        d = run.diagnostics()
        assert d["total_evals"] == run.channel.evals == diag["cycles"][-1]["search_evals"]
        assert sum(d["phase_evals"].values()) == d["total_evals"]             # every evaluation is in one phase
        assert d["dsnaps"] == [3]                                              # a snapshot beyond the run is dropped
        assert len(d["series"]) == 4 and {(r["t"], r["age"]) for r in d["capability"]} == {
            (2, 2), (2, 4), (3, 3), (4, 2), (4, 4)}                            # the diagonal only at the extra snapshot
        for r in d["capability"]:
            assert len(r["pass"]) == len(r["depth"]) == len(r["cover"]) == 4
            assert all(c >= 1 for c in r["cover"]) and set(r["pass"]) <= {0, 1}
            # a task the search solved is written by some symbols; the library can only have more to offer
        last = [r for r in d["capability"] if r["t"] == r["age"] == 4][0]
        assert "pass_big" in last and all(b >= p for p, b in zip(last["pass"], last["pass_big"]))   # more budget never loses
        assert json.dumps(d)                                                   # it is all plain data


def test_instrumenting_a_search_that_reads_the_task_changes_nothing(tmp_path):
    """The conditioned policy refits stochastically, and the capability measurement refits the channel on its own to
    mimic deployment. The measurement must leave the policy, the conditioned model and the random stream as it found
    them, or measuring would change the run it is measuring."""
    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun

    for arm in ("cond-topk",):
        cfg = lead_config(arm, 4)
        random.seed(5)
        plain = CACRun(cfg, "cac", 5, tmp_path / "p", backend=NullBackend()).run(log=lambda *_: None)
        random.seed(5)
        run = dl.DiagRun(cfg, "cac", 5, tmp_path / "d", backend=NullBackend(), snaps=(2, 4), dsnaps=(3,),
                         depths=(2, 4), per=2)
        diag = run.run(log=lambda *_: None)
        assert [c["reach"] for c in diag["cycles"]] == [c["reach"] for c in plain["cycles"]], arm
        assert [c["search_evals"] for c in diag["cycles"]] == [c["search_evals"] for c in plain["cycles"]], arm
        assert run.diagnostics()["capability"]                                 # and it did measure something


def _fake(arm, seed, cap, cover=0.5, pass_big=None, reach=None):
    row = lambda t, a, p: {"t": t, "age": a, "depth": [2, 12], "pass": p, "cover": [1, 6 if cover < 1 else 2]}  # noqa: E731
    rows = [row(10, 10, [1, 0]), row(20, 20, [1, 0]), row(20, 10, [1, 0]), row(10, 20, [0, 0])]
    last = row(20, 20, [1, 1] if cap else [1, 0])
    if pass_big:
        last["pass_big"] = pass_big
    rows[1] = last
    rows[2] = row(20, 10, [1, 1] if cap else [0, 0])
    reach = reach or [min(c, 6) for c in range(1, 21)]
    series = [{"c": c, "train_solved": 5 if c < 15 else 0, "admitted": 1 if c < 10 else 0, "library": min(c, 9),
               "sealed": 0.5}
              for c in range(1, 21)]
    return {"arm": arm, "seed": seed, "late_reach": 5.0 + cap, "late_sealed": 0.5, "reach": reach,
            "diag": {"snaps": [10, 20], "depths": [2, 12], "per": 1, "capability": rows, "series": series,
                     "phase_evals": {"wake": 100, "eval": 50}, "total_evals": 150,
                     "macros": {"m1": {"len": 6, "uses": 2}, "m2": {"len": 2, "uses": 0}},
                     "policy": {"macro_mass_at_start": 0.4, "macro_token_share_fit": 0.3}}}


def test_the_derived_measures():
    d = dr.derived(_fake("reference", 0, cap=1, pass_big=[1, 1]))
    assert d["cap"] == 1.0 and d["cap_shallow"] == 1.0 and d["cap_deep"] == 1.0
    assert d["cover"] == 0.5 and d["efficiency"] == 1.0 and d["cap_big"] == 1.0
    assert d["retention_10"] == 1.0 - 0.5                                    # the cycle-20 system (1,1) vs the cycle-10 one (1,0)
    assert d["macros"] == 2 and d["macro_len"] == 4 and d["evals_wake"] == 100 and d["macro_mass_at_start"] == 0.4
    assert d["cap_t10"] == 0.5 and d["cap_t20"] == 1.0
    assert d["deployed_reach"] == 12 and d["train_reach"] == 6 and d["reach_gap"] == -6
    assert d["peak"] == 6 and d["peak_cycle"] == 6 and d["broke"] == 0 and d["break_cycle"] is None
    assert d["zero_cycles"] == 6 and d["terminal"] == 1 and d["solved_late"] == 2.0   # cycles 15-20 solved nothing; 11-14 solved 5
    assert d["admitted"] == 9 and d["admitted_late"] == 0 and d["library_final"] == 9
    assert d["sealed_t10"] == 0.5 and d["solved_t10"] == 5 and d["solved_t20"] == 0 and d["library_t20"] == 9
    assert d["solved_t15"] == 4.0


def test_a_break_is_a_fall_of_two_below_the_running_maximum():
    assert dr.first_break([1, 2, 3, 4, 5, 4, 5, 6]) is None                 # one level back is not a break
    assert dr.first_break([1, 2, 3, 4, 5, 3, 2]) == 6
    assert dr.first_break([5, 3]) == 2
    assert dr.first_break([]) is None


def test_deployed_reach_stops_at_the_first_depth_below_the_bar():
    row = {"depth": [2, 2, 4, 4, 6, 6], "pass": [1, 1, 1, 0, 1, 1], "cover": [1] * 6}
    assert dr.deployed_reach(row) == 2                                        # depth 4 is at 0.5 < 0.6: the chain stops after depth 2
    row = {"depth": [2, 2, 4, 4, 6, 6, 8, 8], "pass": [1, 1, 1, 1, 0, 0, 1, 1], "cover": [1] * 8}
    assert dr.deployed_reach(row) == 4                                        # depth 8 is passed but depth 6 broke the chain
    assert dr.deployed_reach({"depth": [2, 2], "pass": [0, 0], "cover": [1, 1]}) == 0


def test_the_report_pairs_arms_by_seed_checks_reproduction_and_writes_files(tmp_path):
    stored = tmp_path / "stored"
    for arm, cap in (("reference", 1), ("no-policy", 0), ("recency", 0)):
        (tmp_path / arm).mkdir()
        for s in range(6):
            m = _fake(arm, s, cap)
            (tmp_path / arm / f"s{s}.json").write_text(json.dumps(m))
            if arm == "reference":                                            # the earlier study has all but one the same
                (stored / arm).mkdir(parents=True, exist_ok=True)
                old = dict(m, reach=m["reach"][:-1] + [m["reach"][-1] + (1 if s == 0 else 0)])
                (stored / arm / f"s{s}.json").write_text(json.dumps(old))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/diagnose_report.py"), str(tmp_path), "--out",
                        str(tmp_path / "report"), "--stored", str(stored)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads((tmp_path / "report" / "diagnosis.json").read_text())
    pol = data["pairs"]["policy|cap_deep"]
    assert pol["n"] == 6 and pol["mean"] == 1.0 and pol["wins"] == 6 and pol["losses"] == 0
    rec = data["pairs"]["recency (30) vs all history|cap"]
    assert rec["mean"] == -0.5                                               # recency (cap 0.5) minus reference (1.0)
    text = (tmp_path / "report" / "report.md").read_text()
    assert "| reference | 6 |" in text and "| t \\ a |" in text
    assert "reference 5/6" in text and "NOT IDENTICAL for reference" in text   # one of six differs: flagged


def test_a_slower_world_adds_fewer_routines_and_the_default_is_unchanged(tmp_path):
    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun

    assert lead_config("world-slow", 4).world_grow == 1 and lead_config("reference", 4).world_grow == 2
    routines = {}
    for arm in ("reference", "world-slow"):
        cfg = lead_config(arm, 4)
        import dataclasses
        run = CACRun(dataclasses.replace(cfg, world_offset=3), "cac", 5, tmp_path / arm, backend=NullBackend())
        routines[arm] = len(run.train.routines)
        assert len(run.train.routines) == len(run.valid.routines) == len(run.sealed.routines) == len(run.probe.routines)
    assert routines["reference"] - 8 == 2 * (routines["world-slow"] - 8)       # 6 grown vs 3 grown
    assert routines["world-slow"] == 11


def test_the_curriculum_refresh_is_off_by_default_and_retests_just_below_the_frontier(tmp_path):
    import dataclasses

    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun

    assert lead_config("reference", 4).refresh == 0 and lead_config("reference", 4).rate_window == 20
    fresh = lead_config("fresh", 4)
    assert fresh.refresh == 8 and fresh.rate_window == 8

    def depths(cfg):
        run = CACRun(cfg, "cac", 1, tmp_path / str(id(cfg)), backend=NullBackend())
        # depths 1-9 mastered, depth 10 in the band, 11 never tried
        run.rates = {d: [1] * 20 for d in range(1, 10)} | {10: [0, 1] * 10}
        return run.frontier_depths()

    base = depths(lead_config("reference", 4))
    assert len(base) == 24 and set(base) == {9, 10}                           # as before: the frontier and the depth under it
    assert base == [9, 10] * 12
    mine = depths(dataclasses.replace(lead_config("reference", 4), refresh=8))
    assert len(mine) == 24 and mine[:16] == [9, 10] * 8
    assert sorted(mine[16:]) == [5, 5, 6, 6, 7, 7, 8, 8]                      # 2 attempts at each of the 4 depths below nxt - 1 = 9
    young = depths(dataclasses.replace(lead_config("reference", 4), refresh=8))
    assert young == mine                                                      # a pure function of the rates

    # nothing below the frontier to re-test: all 24 stay at the frontier, as without the option
    run = CACRun(dataclasses.replace(lead_config("reference", 4), refresh=8), "cac", 1, tmp_path / "early",
                 backend=NullBackend())
    run.rates = {1: [1] * 20, 2: [0, 1] * 10}
    assert set(run.frontier_depths()) == {1, 2} and len(run.frontier_depths()) == 24

    # the rate window is the one place the fixed 20 was
    run.cfg = dataclasses.replace(run.cfg, rate_window=4)
    run.rates = {5: [0] * 16 + [1] * 4}
    assert run._rate() == {5: 1.0}


def test_a_decayed_policy_fades_old_programs_without_dropping_them(tmp_path):

    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun
    from medha.compounding.search_channel import SearchChannel

    ch = SearchChannel(window=0, decay=0.5)
    ch.certified = [("a",), ("b",), ("b",)]                                   # the oldest first
    ch.refit()
    c = ch.policy.counts["<s>"]
    assert c["b"] == 1.0 + 0.5 and c["a"] == 0.25                              # 0.5 ** age: still there, much lighter
    ch = SearchChannel(window=0)
    ch.certified = [("a",), ("b",), ("b",)]
    ch.refit()
    assert ch.policy.counts["<s>"]["a"] == 1.0                                 # off: every program counts the same
    for arm in ("decay-100", "decay-350"):
        cfg = lead_config(arm, 4)
        assert cfg.search_window == 0 and 0.99 < cfg.search_decay < 1
        run = CACRun(cfg, "cac", 1, tmp_path / arm, backend=NullBackend())
        assert run.channel.decay == cfg.search_decay and run.channel.window == 0
    assert lead_config("reference", 4).search_decay == 0.0
    # the half-lives the arms name
    import math
    assert abs(math.log(0.5) / math.log(lead_config("decay-100", 4).search_decay) - 100) < 1
    assert abs(math.log(0.5) / math.log(lead_config("decay-350", 4).search_decay) - 350) < 5


def test_a_depth_the_world_cannot_make_tasks_at_is_skipped_not_fatal(tmp_path, monkeypatch):
    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config

    real = dl.TaskGenerator.task

    def task(self, depth):
        if depth == 4:
            raise RuntimeError("no informative task of depth 4: the world is degenerate")
        return real(self, depth)

    monkeypatch.setattr(dl.TaskGenerator, "task", task)
    run = dl.DiagRun(lead_config("reference", 3), "cac", 3, tmp_path, backend=NullBackend(), snaps=(2,), dsnaps=(3,),
                     depths=(2, 4), per=2)
    ts = run._test_sets()
    assert [d for d, _ in ts[2]] == [2, 2] and [d for d, _ in ts[3]] == [2, 2]
    assert run.skipped == {2: 2, 3: 2} and run.diagnostics()["skipped"] == {2: 2, 3: 2}
    assert run.cfg.cycles == 3 and dl.TEST_TRIES < real.__globals__["TaskGenerator"].MAX_TRIES   # a bounded search for them


def test_a_failing_seed_does_not_lose_the_others(tmp_path, monkeypatch):
    import pytest

    real = dl.one

    def one(a, out, seed):
        if seed == 1:
            raise RuntimeError("boom")
        return real(a, out, seed)

    monkeypatch.setattr(dl, "one", one)
    monkeypatch.setattr(sys, "argv", ["diagnose_leads.py", "--arm", "no-knowledge", "--seeds", "1", "2", "--cycles", "2",
                                      "--snaps", "2", "--dsnaps", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as e:                                      # the job still fails, loudly, at the end
        dl.main()
    assert "[1]" in str(e.value)
    assert {f.name for f in (tmp_path / "no-knowledge").glob("s*.json")} == {"s2.json"}   # seed 2 was run and kept


def test_snapshot_cycles_scale_with_the_run_and_keep_the_forty_cycle_defaults():
    assert dl.snap_cycles(40) == ([10, 20, 30, 40], [5, 15, 25, 35])          # what every earlier study measured
    assert dl.snap_cycles(80) == ([20, 40, 60, 80], [10, 30, 50, 70])
    snaps, dsnaps = dl.snap_cycles(12)
    assert snaps[-1] == 12 and all(0 < d < 12 and d not in snaps for d in dsnaps)


def test_the_ladder_run_is_measured_on_the_same_world_it_trains_on(tmp_path):
    """13 Dec: the fixed test sets used to be built from a hard-coded growing world; for a ladder they must be prefixes of
    the run's own lineages (a different grammar seed would test a world the run never saw)."""
    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config

    cfg = lead_config("ladder-w2", 4)
    run = dl.DiagRun(cfg, "cac", 6, tmp_path, backend=NullBackend(), snaps=(2, 4), dsnaps=(3,), depths=(2, 9, 30), per=2)
    sets = run._test_sets()
    assert set(sets) == {2, 3, 4} and all(len(t) == 6 for t in sets.values())
    for tasks in sets.values():
        for d, t in tasks:
            assert t.depth == d and t.steps in [p[:d] for p in run.train.lineages]
