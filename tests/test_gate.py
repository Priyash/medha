"""The capability gate saves its result after every depth, so a run cut off at a platform limit keeps what it
measured. On 9 Dec a thinking-mode gate was killed by Kaggle (exit 137) before its only write."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _gate_module():
    spec = importlib.util.spec_from_file_location("cac_gate_under_test", ROOT / "scripts" / "run" / "cac_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(monkeypatch, mod, out, crash_on=None, extra=()):
    from medha.compounding.backends import ScriptedBackend

    calls = []

    class Crashing(ScriptedBackend):
        def generate_batch(self, prompts, n, max_tokens, temperature):
            calls.append(1)
            if crash_on is not None and len(calls) == crash_on:
                raise RuntimeError("the session ended")
            return super().generate_batch(prompts, n, max_tokens, temperature)

    monkeypatch.setattr(mod, "make_backend", lambda *a, **k: Crashing())
    monkeypatch.setattr(sys, "argv", ["cac_gate.py", "--preset", "smoke", "--k", "2", "--tasks", "3",
                                      "--depths", "2", "3", *extra, "--out", str(out)])
    mod.main()


def test_a_gate_cut_off_after_one_depth_keeps_that_depth(tmp_path, monkeypatch):
    mod, out = _gate_module(), tmp_path / "gate.json"
    with pytest.raises(RuntimeError):
        _run(monkeypatch, mod, out, crash_on=2)
    r = json.loads(out.read_text())
    assert r["partial"] and r["depths_done"] == [2] and r["verdict"].startswith("PARTIAL")
    assert set(r["pass_at_k"]) == {"2"} and not (tmp_path / "gate.json.part").exists()
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from run_cac import gate_verdict
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    assert gate_verdict(out) != "PROCEED"               # a partial gate never lets an open-ended run start


def test_a_finished_gate_is_final(tmp_path, monkeypatch):
    mod, out = _gate_module(), tmp_path / "gate.json"
    _run(monkeypatch, mod, out)
    r = json.loads(out.read_text())
    assert r["partial"] is False and r["depths_done"] == [2, 3]
    assert r["verdict"].split()[0] in ("PROCEED", "RECALIBRATE", "BORDERLINE:")



def test_a_thinking_gate_is_compared_with_its_baseline_on_the_same_tasks(tmp_path, monkeypatch):
    """The paired design: the same tasks with and without thinking, an exact sign test on the tasks one solved and
    the other did not. (The scripted double ignores thinking, so the two arms agree task by task: p = 1.)"""
    mod = _gate_module()
    base, think = tmp_path / "base.json", tmp_path / "think.json"
    _run(monkeypatch, mod, base, extra=("--examples", "8", "--grammar", "growing", "--irreducible"))
    _run(monkeypatch, mod, think, extra=("--examples", "8", "--grammar", "growing", "--irreducible",
                                         "--baseline", str(base)))
    b, t = json.loads(base.read_text()), json.loads(think.read_text())
    assert b["examples"] == 8 and b["task_ids"] == t["task_ids"]
    pr = t["paired"]
    assert pr["tasks"] == 6 and pr["solved_by_thinking_only"] == pr["solved_by_baseline_only"] == 0
    assert pr["sign_test_p"] == 1.0 and not pr["significant"]
    d = t["diagnostics"]["2"]
    assert set(d) == {"reasoning", "forced_to_answer", "output_tokens"} and sum(d["reasoning"].values()) == 6
    other = tmp_path / "other.json"                                   # a baseline on other tasks is refused
    _run(monkeypatch, mod, other, extra=("--seed", "1", "--examples", "8"))
    with pytest.raises(SystemExit):
        _run(monkeypatch, mod, tmp_path / "bad.json", extra=("--examples", "8", "--baseline", str(other)))


def test_the_sign_test_is_exact():
    mod = _gate_module()
    base = {"model": "m", "thinking": False, "task_ids": {"2": ["a"] * 10}, "per_task": {"2": [[8, 0]] * 10}}
    pr = mod.paired(base, {2: ["a"] * 10}, {2: [True] * 9 + [False]})
    assert pr["solved_by_thinking_only"] == 9 and pr["solved_by_baseline_only"] == 0
    assert abs(pr["sign_test_p"] - 2 / 2 ** 9) < 1e-12 and pr["significant"]          # 9 of 9 discordant
    assert abs(pr["solve_rate_difference"] - 0.9) < 1e-12
