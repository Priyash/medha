"""The discovery loop end to end on a CPU with a scripted model, and the LangGraph / LangChain layers on top of it."""

import math

import pytest

from medha.discovery.loop import IDENTITY, Loop, LoopConfig
from medha.discovery.problems import get
from medha.discovery.propose import ScriptedProposer
from medha.discovery.state import RunState

P62 = get("6.2")

PERTURB = '''
import numpy as np, time

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    def r(x):
        return 2 * len(x) * np.convolve(x, x).max() / x.sum() ** 2
    cur, t0 = r(a), time.time()
    while time.time() - t0 < budget_s:
        b = np.clip(a + STEP * rng.standard_normal(len(a)), 0, None)
        if b.sum() > 0 and r(b) < cur:
            a, cur = b, r(b)
    return a.tolist()
'''
BROKEN = "def search(best, budget_s, seed):\n    return None\n"
NO_CODE = "I am not sure how to do this."


def _scripted():
    return ScriptedProposer([PERTURB.replace("STEP", s) for s in ("0.2", "0.05", "0.01")] + [BROKEN, NO_CODE.join("``")])


def _cfg(**kw):
    base = dict(islands=2, children_per_island=2, generations=3, budget_s=0.4, smoke_s=0.2, workers=4, seed=7,
                reflect_every=2, reset_every=3)
    base.update(kw)
    return LoopConfig(**base)


def _small_problem_loop(cfg, proposer=None):
    return Loop(P62, proposer or _scripted(), cfg)


def test_the_loop_improves_on_the_baseline_and_accounts_for_every_program(tmp_path):
    lp = _small_problem_loop(_cfg())
    st = lp.run(save_to=tmp_path / "run.json", log=lambda *_: None)
    assert st.generation == 3 and st.best_value < 2.0                         # the constant start scores 2
    assert P62.evaluate(st.best_construction).value == pytest.approx(st.best_value)   # the record is re-scorable
    seeds = [p for p in st.programs if p.patch == "seed"]
    assert len(seeds) == 2 and all(p.code == IDENTITY for p in seeds)
    kids = [p for p in st.programs if p.patch == "full"]
    assert len(kids) == 3 * 2 * 2 and st.ledger.llm_calls == 12
    assert any(not p.valid and "smoke" in p.stage or p.reason for p in kids)  # the broken answers are recorded, not lost
    assert st.ledger.failures and len(st.history) == 3 and st.scratchpad      # reflect ran at generation 2
    assert sum(h["valid_children"] for h in st.history) == sum(p.valid for p in kids)   # the canary's history said 0
    back = RunState.load(tmp_path / "run.json")
    assert back.best_value == st.best_value and len(back.programs) == len(st.programs)


def test_a_run_resumes_from_its_saved_state(tmp_path):
    lp = _small_problem_loop(_cfg(generations=2))
    st = lp.run(save_to=tmp_path / "r.json", log=lambda *_: None)
    lp2 = _small_problem_loop(_cfg(generations=3))
    st2 = lp2.run(RunState.load(tmp_path / "r.json"), log=lambda *_: None)
    assert st2.generation == 3 and len(st2.programs) > len(st.programs)
    assert not P62.better(st.best_value, st2.best_value)                      # never worse after resuming


def test_the_llm_call_cap_stops_the_run():
    st = _small_problem_loop(_cfg(generations=50, max_llm_calls=5)).run(log=lambda *_: None)
    assert st.ledger.llm_calls == 5 and st.generation < 50


def test_repeats_and_answers_without_a_program_are_refused_before_any_evaluation():
    lp = _small_problem_loop(_cfg(generations=1), ScriptedProposer([IDENTITY]))
    st = lp.run(log=lambda *_: None)
    kids = [p for p in st.programs if p.patch == "full"]
    assert kids and all(p.reason == "repeat of an earlier program" and p.eval_seconds == 0 for p in kids)
    assert not math.isfinite(kids[0].fitness)


# ---------------------------------------------------------------- LangGraph and LangChain (installed in CI and on GPUs)
def test_the_langgraph_driver_gives_the_same_run_as_the_plain_driver():
    pytest.importorskip("langgraph")
    from medha.discovery import graph

    a = _small_problem_loop(_cfg(budget_s=0.2, smoke_s=0.1)).run(log=lambda *_: None)
    b = graph.run(_small_problem_loop(_cfg(budget_s=0.2, smoke_s=0.1)), log=lambda *_: None)
    assert b.generation == a.generation and len(b.programs) == len(a.programs)
    assert [p.code for p in b.programs] == [p.code for p in a.programs]       # same selections, same prompts, same answers
    assert b.ledger.llm_calls == a.ledger.llm_calls and b.scratchpad and a.scratchpad


def test_a_langchain_chat_model_is_a_proposer_with_its_token_counts():
    fake = pytest.importorskip("langchain_core.language_models.fake_chat_models")
    from medha.discovery.llm import LangChainProposer

    model = fake.FakeListChatModel(responses=[f"```python\n{PERTURB.replace('STEP', '0.1')}\n```"])
    out = LangChainProposer(model, name="fake").propose(["p1", "p2"])
    assert len(out) == 2 and "def search(" in out[0].text and out[0].model == "fake"
    st = _small_problem_loop(_cfg(generations=1), LangChainProposer(model, name="fake")).run(log=lambda *_: None)
    assert st.ledger.llm_calls == 4 and any(p.valid for p in st.programs if p.patch == "full")


def test_the_discovery_script_runs_end_to_end_on_a_scripted_model_and_resumes(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts/run/run_discovery.py"), "--problem", "6.2", "--scripted", "--generations",
           "2", "--islands", "2", "--children", "2", "--budget-s", "0.3", "--smoke-s", "0.1", "--out", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["generations"] == 2 and rep["best_value"] < 2.0 and rep["proposer"] == "scripted"
    assert rep["certified"]["value"] == pytest.approx(rep["best_value"], rel=1e-9) and not rep["beats_record"]
    assert P62.evaluate(json.loads((tmp_path / "best.json").read_text())).value == pytest.approx(rep["best_value"])
    r2 = subprocess.run(cmd[:6] + ["3"] + cmd[7:], capture_output=True, text=True, timeout=300, check=False)
    assert r2.returncode == 0 and "resuming at generation 2" in r2.stdout
    assert json.loads((tmp_path / "report.json").read_text())["generations"] == 3
