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
    from medha.gateway.client import LangChainProposer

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


# ---------------------------------------------------------------- session 2: diff edits, the seed program, the control
def test_search_replace_edits_apply_exactly_or_fail_with_a_reason():
    from medha.discovery.prompt import apply_edits, extract

    parent = "def search(best, budget_s, seed):\n    step = 0.1\n    return best\n"
    good = "<<<<<<< SEARCH\n    step = 0.1\n=======\n    step = 0.05\n>>>>>>> REPLACE"
    code, patch, why = extract(good, parent)
    assert patch == "diff" and why == "" and "step = 0.05" in code and "step = 0.1" not in code
    code, patch, why = extract(good.replace("0.1\n=", "0.2\n="), parent)
    assert code is None and patch == "diff" and why == "diff did not apply"
    code, patch, why = extract("```python\ndef search(best, budget_s, seed):\n    return best\n```", parent)
    assert patch == "full" and why == "" and code.startswith("def search(")
    assert extract("no code here", parent) == (None, "full", "no program in the answer")
    assert apply_edits("abc", [("b", "x"), ("c", "y")]) == "axy" and apply_edits("abc", [("q", "x")]) is None


def test_the_loop_takes_diff_children_and_records_failed_diffs():
    from medha.discovery.propose import Proposal

    class Edits:
        def __init__(self):
            self.n = 0

        def propose(self, prompts):
            out = []
            for p in prompts:
                self.n += 1
                assert "<<<<<<< SEARCH" in p                         # diff_prob = 1: every prompt asks for edits
                ok = self.n % 2
                old = "    a = np.array(best, dtype=float)" if ok else "this text is not in the parent"
                new = f"    a = np.array(best, dtype=float)  # edit {self.n}"
                out.append(Proposal(f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE", "edits", 10, 0.0))
            return out

    cfg = _cfg(generations=1, diff_prob=1.0, seed_programs=(PERTURB.replace("STEP", "0.05"),))
    st = Loop(P62, Edits(), cfg).run(log=lambda *_: None)
    kids = [p for p in st.programs if p.patch == "diff"]
    assert len(kids) == 4 and sum(p.reason == "diff did not apply" for p in kids) == 2
    assert all(p.valid for p in kids if not p.reason) and st.ledger.failures.get("diff did not apply") == 2


def test_the_seed_program_runs_in_the_sandbox_and_the_control_reruns_it():
    from medha.core.runner import ProgramRunner
    from medha.discovery.propose import ControlProposer

    src = P62.seed_program()
    out = ProgramRunner().call(src, "search", [P62.baseline(), 2.0, 1], budget_s=2.0)
    assert out.ok and out.seconds < 7 and P62.evaluate(out.value).value < 1.53       # valid and useful within the smoke budget
    ctl = ControlProposer(src)
    a, b = ctl.propose(["p", "q"])
    assert a.text != b.text and "def search(" in a.text and a.model == "control" and a.tokens == 0
    st = Loop(P62, ctl, _cfg(generations=1, budget_s=2.0, smoke_s=1.0, seed_programs=(src,), selection="puct")).run(
        log=lambda *_: None)
    assert st.best_value < 1.53 and all(p.model in ("seed", "control") for p in st.programs)


def test_serving_only_placement_keeps_8b_in_16_bit_on_one_l4():
    from medha.compute import flavor
    from medha.compute.memory import plan, serve_plan
    from medha.compute.models import MODELS

    g = flavor("colab-l4")
    assert serve_plan(MODELS["qwen3-8b"], g.mem_gb, g.gpus, g.bf16).weights == "16bit"
    assert plan(MODELS["qwen3-8b"], g.mem_gb, g.gpus, g.bf16, g.host_ram_gb).weights == "nf4"   # training would not fit
    t = flavor("kaggle-t4")
    p = serve_plan(MODELS["qwen3-32b"], t.mem_gb, t.gpus, t.bf16)
    assert p.weights == "nf4" and p.vllm_tp == 2


def test_a_run_stops_early_once_its_best_has_plateaued():
    """--patience: the control stops when `patience` generations bring no relative gain beyond patience_tol."""
    st = _small_problem_loop(_cfg(generations=50, patience=2, patience_tol=1.0)).run(log=lambda *_: None)
    assert 3 <= st.generation < 50                      # tolerance 100%: any two generations count as flat
    st2 = _small_problem_loop(_cfg(generations=3, patience=0)).run(log=lambda *_: None)
    assert st2.generation == 3                          # off by default
