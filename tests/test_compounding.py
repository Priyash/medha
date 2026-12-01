"""CAC Stage 1 machinery: the sandbox must hold, the task streams must be reproducible, the endpoints right."""

import json

from medha.compounding import PRESETS, CACRun
from medha.compounding.dsl import TaskGenerator, run_steps
from medha.compounding.metrics import cost_slope
from medha.compounding.sandbox import Executor, static_check


def test_sandbox_rejects_escapes_and_survives_hostile_code():
    for bad in ["import os\ndef solve(xs):\n    return xs",
                "def solve(xs):\n    return open('/etc/passwd').read()",
                "def solve(xs):\n    return xs.__class__.__bases__",
                "def solve(xs):\n    return eval('1')",
                "def solve(xs):\n    return __builtins__",
                "def solve(xs):\n    return [c for c in ().__class__.__mro__]",
                "x = 1\n" * 30_000 + "def solve(xs):\n    return xs"]:
        assert static_check(bad), bad
    ex = Executor(timeout=3)
    assert ex.run("def solve(xs):\n    while True:\n        pass\n", [[1]]) is None  # killed, not hung
    assert ex.run("def solve(xs):\n    return [0] * 10**9\n", [[1]]) in (None, [{"error": "MemoryError"}])  # contained
    assert ex.run("def solve(xs):\n    return solve(xs)\n", [[1]]) == [{"error": "RecursionError"}]
    v = ex.verify("def solve(xs):\n    return sorted(xs)\n", [([3, 1, 2], [1, 2, 3])])
    assert v.ok


def test_task_streams_are_reproducible_and_ground_truth_holds():
    a, b = TaskGenerator(7).batch([3, 3]), TaskGenerator(7).batch([3, 3])
    assert [t.steps for t in a] == [t.steps for t in b]
    t = a[0]
    assert all(run_steps(t.steps, xs) == ys for xs, ys in t.examples + t.tests)
    assert Executor().verify(t.reference_code(), t.examples + t.tests).ok


def test_cost_slope_sign():
    falling = [1000 / (k + 1) ** 0.5 for k in range(60)]
    assert cost_slope(falling)["beta"] < -0.4 and cost_slope(falling)["ci"][1] < 0
    assert abs(cost_slope([500.0] * 60)["beta"]) < 1e-9


def test_smoke_run_writes_a_complete_record(tmp_path):
    cfg = PRESETS["smoke"]
    run = CACRun(type(cfg)(**{**cfg.__dict__, "cycles": 2}), "cac", 0, tmp_path)
    run.run(log=lambda *_: None)
    rec = json.loads((tmp_path / "cac__s0.json").read_text())
    assert len(rec["cycles"]) == 2 and len(rec["sealed_costs"]) == 2 * cfg.sealed_per_cycle
    assert "beta" in rec["slope"]


def test_matched_arm_needs_cac_and_records_audit_fields(tmp_path):
    import pytest

    cfg = PRESETS["smoke"]
    small = type(cfg)(**{**cfg.__dict__, "cycles": 2})
    with pytest.raises(ValueError):
        CACRun(small, "matched", 0, tmp_path)
    cac = CACRun(small, "cac", 0, tmp_path).run(log=lambda *_: None)
    rec = CACRun(small, "matched", 0, tmp_path, match_to=cac).run(log=lambda *_: None)
    assert rec["cycles"][0]["sealed_samples"] >= small.samples
    assert {"sealed_reuse", "admission_tokens", "sealed_tokens"} <= set(cac["cycles"][0])
    assert "total_tokens" in rec and "reuse" in rec


def test_cac_r_settings_run_end_to_end(tmp_path):
    """Amplification margin, absorption capacity, hard-won recency mining and the structure gate."""
    import dataclasses

    from medha.compounding import PRESETS, CACRun

    cfg = dataclasses.replace(PRESETS["smoke"], cycles=3, grammar="latent", amp_margin=2, mine_k=6,
                              mine_hard_won=True, structure_gate=True, alias_check=True)
    out = CACRun(cfg, "cac", 0, tmp_path).run(log=lambda *_: None)
    assert out["cycles"][0]["wake_samples"] == 2 * cfg.samples
    assert all("structure_gate" in c for c in out["cycles"])


def test_all_leads_search_channel_solves_without_tokens(tmp_path):
    import dataclasses

    from medha.compounding import PRESETS, CACRun

    cfg = dataclasses.replace(PRESETS["smoke"], cycles=2, grammar="latent", search_channel=True,
                              search_depth=3, search_budget=300)
    out = CACRun(cfg, "cac", 0, tmp_path).run(log=lambda *_: None)
    last = out["cycles"][-1]
    assert last["search_solved_total"] > 0 and last["search_evals"] > 0


def test_search_channel_code_is_verified_python():
    from medha.compounding.dsl import TaskGenerator
    from medha.compounding.sandbox import Executor
    from medha.compounding.search_channel import SearchChannel

    ch = SearchChannel(depth=2, budget=2000)
    task = TaskGenerator(3).task(2)
    prog = ch.solve(task)
    assert prog is not None
    assert Executor().verify(ch.code(prog), task.examples).ok
