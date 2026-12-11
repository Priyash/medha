"""The capability gate saves its result after every depth, so a run cut off at a platform limit keeps what it
measured. On 9 Dec a thinking-mode gate was killed by Kaggle (exit 137) before its only write."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _gate_module():
    spec = importlib.util.spec_from_file_location("cac_gate_under_test", ROOT / "scripts" / "cac_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(monkeypatch, mod, out, crash_on=None):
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
                                      "--depths", "2", "3", "--out", str(out)])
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
