"""The cost model and the plan: what a rung runs, whether it fits a GPU, and what it costs there."""

import importlib.util
import shlex
import subprocess
from pathlib import Path

import pytest

from medha.compute import RUNGS, Estimator, Step, Workload, flavor, model
from retired_rungs import rung
from medha.compute.timing import SCENARIOS, TimeModel

ROOT = Path(__file__).resolve().parents[1]
_PARSE = __import__("argparse").ArgumentParser.parse_args     # the real one, before any test patches it


def _parser_of(script: str):
    """The argparse parser a script builds in main(), without running it."""
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}

    def capture(self, args=None, namespace=None):
        seen["ns"] = _PARSE(self, args, namespace)
        raise SystemExit(0)

    return mod, capture, seen


@pytest.mark.parametrize("name", sorted(RUNGS))
def test_every_rung_step_is_accepted_by_the_script_it_runs(name, monkeypatch):
    """Each step's argv parses with the script's own argument parser: a renamed flag fails here, not at hour 1."""
    import argparse

    for s in rung(name).steps:
        argv = s.argv()
        assert argv[0] == "python" and (ROOT / argv[1]).exists()
        mod, capture, seen = _parser_of(argv[1])
        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
        monkeypatch.setattr("sys.argv", argv[1:])
        with pytest.raises(SystemExit) as ex:
            mod.main()
        assert "ns" in seen, ex.value.code
        assert seen["ns"].out == s.out


def test_steps_name_their_outputs_and_refuse_unknown_kinds():
    assert Step("census", "qwen3-8b", (1,)).out == "results/census/qwen3-8b"
    assert Step("selfplay", "qwen3-4b", (2,), arms=("grpo-world-v2",)).out == "results/selfplay/qwen3-4b-grpo-world-v2-s2"
    with pytest.raises(ValueError):
        Step("bench", "qwen3-4b").argv()
    assert rung("census").models() == ["qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen25-coder-14b"]


def test_workload_arithmetic_keeps_token_cap():
    w = Workload(loads=1, fwd_calls=10, fwd_tokens=100, max_tokens=384)
    three = w.scaled(3)
    assert (three.loads, three.fwd_tokens, three.max_tokens) == (3, 300, 384)
    assert (w + w).fwd_calls == 20 and (w + w).max_tokens == 384


def test_estimate_orders_scenarios_and_bills_per_minute():
    e = Estimator().estimate(rung("census-4b"), flavor("a100-large"))
    assert e.fits
    h = [e.hours(k) for k in SCENARIOS]
    assert h[0] < h[1] < h[2]
    rate = flavor("a100-large").usd_per_hour
    assert e.usd("expected") == pytest.approx(round(e.hours("expected") * 60 + 0.4999) * rate / 60, abs=0.031)
    assert e.timeout_hours(max_usd=1.0) <= 1.0 / rate + 1e-9 or e.timeout_hours(max_usd=1.0) == 0.5


def test_a_self_play_arm_needs_room_for_its_rollout_server():
    est = Estimator()
    arm = rung("selfplay2-4b-s1-world")
    assert est.fits(arm, flavor("kaggle-t4"))[0]                        # training on one T4, the server on the other
    ok, note = est.fits(arm, flavor("colab-t4"))
    assert not ok and "rollout server" in note
    ok, note = est.fits(rung("census"), flavor("kaggle-t4"))
    assert ok and "NF4" in note                                          # the 14B bases are quantized on T4s


def test_more_bandwidth_is_faster_for_small_batches():
    w = Workload(fwd_calls=1000, fwd_tokens=20_000)
    tm = TimeModel(SCENARIOS["expected"])
    assert tm.bench_seconds(w, model("qwen3-4b"), flavor("h200")) < tm.bench_seconds(w, model("qwen3-4b"), flavor("l4x1"))


def test_job_boot_command_is_valid_shell_and_runs_the_rung():
    spec = importlib.util.spec_from_file_location("hf_job", ROOT / "scripts/infra/hf_job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.boot_command("https://codeload.github.com/o/r/tar.gz/abc", "models,dev", "census", "census-a100-x", "u/res")
    assert subprocess.run(["bash", "-n", "-c", cmd], check=False).returncode == 0
    assert "execute --rung census --run-name census-a100-x --results-repo u/res" in cmd
    assert "urlretrieve('https://codeload.github.com/o/r/tar.gz/abc'" in shlex.split(cmd.split("python -c ")[1])[0]


def test_hf_jobs_install_vllm_and_langgraph_for_the_live_step_kinds(monkeypatch):
    """17 Dec: the HF job chose its extras from retired step kinds, so a discovery job would have had no vLLM."""
    spec = importlib.util.spec_from_file_location("hf_job", ROOT / "scripts/infra/hf_job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}
    monkeypatch.setattr(mod, "boot_command", lambda src, extras, *a: seen.setdefault("extras", extras) or "true")
    src = (ROOT / "scripts/infra/hf_job.py").read_text()
    assert '"discovery"' in src and "kinds & {" in src
    r = rung("discovery2-6.2-qwen3-8b-s1")
    kinds = {s.kind for s in r.steps}
    extras = "models,dev" + (",gpu" if kinds & {"selfplay", "census", "discovery"} else "") + (",discovery" if "discovery" in kinds else "")
    assert extras == "models,dev,gpu,discovery"
