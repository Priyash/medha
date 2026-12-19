"""Problem 6.6 in the discovery loop: its seed program, warm starts, the promotion stage, the mutation control, lineage
in the report, and --server-url. CPU only, tiny budgets, scripted or control proposers."""

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from medha.core.runner import ProgramRunner
from medha.discovery import prompt as prompts
from medha.discovery.loop import Loop, LoopConfig, load_construction
from medha.discovery.problems import get
from medha.discovery.propose import ControlProposer, MutationProposer, ScriptedProposer, tunable_constants

ROOT = Path(__file__).resolve().parents[1]
P66, P62 = get("6.6"), get("6.2")
REC100 = ROOT / "data/constructions/6.6_medha_lbfgs_m100.json"     # 0.40833, 200 steps: small enough for fast tests
SEED66 = P66.seed_program()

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


def _record100() -> dict:
    d = json.loads(REC100.read_text())
    return {"steps_per_unit": d["steps_per_unit"], "heights": d["heights"]}


def _seed_ns(**overrides) -> dict:
    """The seed program executed in this process (its constants overridable), for the tests of its logic."""
    ns: dict = {}
    exec(compile(SEED66, "<seed66>", "exec"), ns)
    ns.update(overrides)
    return ns


def _cfg(**kw):
    base = dict(islands=2, children_per_island=1, generations=1, budget_s=0.6, smoke_s=0.3, workers=4, seed=3,
                reflect_every=0, reset_every=0)
    base.update(kw)
    return LoopConfig(**base)


# ---------------------------------------------------------------- 1. the seed program
def test_the_6_6_seed_runs_in_the_sandbox_and_improves_the_baseline_within_the_smoke_budget():
    assert "def search(" in SEED66 and P66.seed_program() == SEED66
    out = ProgramRunner().call(SEED66, "search", [P66.baseline(), 2.0, 1], budget_s=2.0)   # the sandbox's allow-list
    assert out.ok, out.reason
    assert out.seconds < 7
    s = P66.evaluate(out.value)
    assert s.valid and s.value > 0.39 and s.detail["steps_per_unit"] >= 50     # refined from m = 1 to m >= 50


def test_the_6_6_seed_never_returns_worse_and_returns_the_given_construction_when_it_has_no_time():
    ns = _seed_ns()
    rec = _record100()
    assert ns["search"](rec, 0.0, 0) == rec                                     # untouched, not even rescaled
    out = ns["search"](rec, 1.0, 0)
    assert P66.evaluate(out).value >= P66.evaluate(rec).value
    bad = ns["search"]({"nonsense": 1}, 0.5, 0)            # not a construction: still a valid answer
    assert P66.evaluate(bad).valid


def test_the_6_6_seed_continues_to_a_finer_m_once_a_resolution_stalls():
    ns = _seed_ns(STALL_TOL=1.0, GROW_LEFT=0.0)                                # every round counts as stalled
    rec = _record100()
    out = ns["search"](rec, 1.5, 0)
    assert out["steps_per_unit"] % 100 == 0 and out["steps_per_unit"] > 100   # integer multiples of m only
    assert len(out["heights"]) == 2 * out["steps_per_unit"]      # support kept (repeat leaves R unchanged)
    assert P66.evaluate(out).value > P66.evaluate(rec).value
    capped = _seed_ns(STALL_TOL=1.0, GROW_LEFT=0.0, MAX_STEPS_PER_UNIT=150)["search"](rec, 0.5, 0)
    assert capped == rec or capped["steps_per_unit"] == 100                    # never past the problem's limit


# ---------------------------------------------------------------- 2. warm start
def test_a_run_can_start_from_a_construction_file(tmp_path):
    rec = load_construction(P66, REC100)                                        # extra keys (score, certified) dropped
    assert set(rec) == {"steps_per_unit", "heights"}
    (tmp_path / "best.json").write_text(json.dumps(rec))
    assert load_construction(P66, tmp_path / "best.json") == rec
    (tmp_path / "wrapped.json").write_text(json.dumps({"construction": rec, "note": "x"}))
    assert load_construction(P66, tmp_path / "wrapped.json") == rec
    (tmp_path / "list.json").write_text(json.dumps({"heights": [1.0, 2.0, 1.0]}))
    assert load_construction(P62, tmp_path / "list.json") == [1.0, 2.0, 1.0]   # a list-format problem
    (tmp_path / "bad.json").write_text(json.dumps({"steps_per_unit": 0, "heights": [1.0]}))
    with pytest.raises(ValueError):
        load_construction(P66, tmp_path / "bad.json")

    st = Loop(P66, ControlProposer(SEED66), _cfg(start_from=str(REC100), seed_programs=(SEED66,))).init()
    start = P66.evaluate(rec).value
    assert st.start_value == pytest.approx(start) and st.best_value >= start   # the seed's own run may already gain
    cold = Loop(P66, ControlProposer(SEED66), _cfg()).init()
    assert cold.start_value == 0.25                                             # the baseline, as before


# ---------------------------------------------------------------- 3. promotion
def test_promotion_reruns_the_best_children_with_the_long_budget_and_records_them():
    from medha.discovery.graph import NODES

    assert NODES.index("archive") < NODES.index("promote") < NODES.index("reflect")
    prop = ScriptedProposer([PERTURB.replace("STEP", f"0.0{i}") for i in range(1, 9)])   # 8 distinct: no repeats
    lp = Loop(P62, prop, _cfg(islands=2, children_per_island=2, generations=2, budget_s=0.2, smoke_s=0.1, promote_k=1,
                              promote_s=0.6))
    st = lp.run(log=lambda *_: None)
    promoted = [p for p in st.programs if p.patch == "promoted"]
    assert len(promoted) == 2                                                   # one per generation
    for q in promoted:
        child = st.by_id(q.parent)
        assert child.patch == "full" and child.valid and q.code == child.code and q.model == child.model
        assert q.generation == child.generation and q.stage == "full" and q.eval_seconds > 0.4   # the long budget ran
        rivals = [p for p in st.programs if p.generation == child.generation and p.valid and p.patch == "full"]
        gain = lambda p: p.fitness - st.by_id(p.parent).fitness              # noqa: E731
        assert gain(child) == max(gain(p) for p in rivals)                      # the largest gain over its parent
        assert child.children == 0                                              # a re-run is not an offspring
    for h in st.history:
        assert len(h["promoted"]) == 1 and not P62.better(h["best_before_promote"], h["best"])
    off = Loop(P62, ScriptedProposer([PERTURB.replace("STEP", "0.1")]), _cfg(budget_s=0.2, smoke_s=0.1)).run(
        log=lambda *_: None)
    assert not any(p.patch == "promoted" for p in off.programs) and "promoted" not in off.history[0]   # off by default


# ---------------------------------------------------------------- 4. the mutation control
def test_the_mutation_control_perturbs_only_the_tunable_constants_of_the_seed():
    names = tunable_constants(SEED66)
    assert "BETA_LAST" in names and "LBFGS_ITERS" in names and not any(n.startswith("MAX_") for n in names)
    mp = MutationProposer(SEED66, seed=1)
    answers = mp.propose(["a", "b", "c"])
    assert len({a.text for a in answers}) == 3 and all(a.model == "mutate" and a.tokens == 0 for a in answers)
    for a in answers:
        code, patch, why = prompts.extract(a.text)
        assert not why and patch == "full" and "def search(" in code
        compile(code, "<mutant>", "exec")
        new = tunable_constants(code)
        assert new.keys() == names.keys() and new != names                     # at least one constant changed
        for k, v in new.items():
            if "." not in names[k] and "e" not in names[k].lower():
                assert v.isdigit() and int(v) >= 1                              # integers stay positive integers
        for line in SEED66.splitlines():
            if line.startswith("MAX_"):
                assert line in code                                             # limits untouched
    with pytest.raises(ValueError):
        MutationProposer("def search(best, budget_s, seed):\n    return best\n")


def test_the_mutation_control_runs_in_the_loop_on_6_6():
    st = Loop(P66, MutationProposer(SEED66, seed=2), _cfg(seed_programs=(SEED66,))).run(log=lambda *_: None)
    kids = [p for p in st.programs if p.patch == "full"]
    assert len(kids) == 2 and all(p.model == "mutate" for p in kids)
    assert any(p.valid for p in kids) and st.best_value > 0.39


# ---------------------------------------------------------------- 5. lineage
def test_the_report_traces_the_best_program_back_to_its_seed():
    rd = _run_discovery_module()
    prop = ScriptedProposer([PERTURB.replace("STEP", s) for s in ("0.2", "0.05", "0.01")])
    st = Loop(P62, prop, _cfg(islands=2, children_per_island=2, generations=3, budget_s=0.2, smoke_s=0.1)).run(
        log=lambda *_: None)
    assert st.best_program is not None
    chain = st.ancestry(st.best_program)
    assert chain[0]["id"] == st.best_program and chain[-1]["patch"] == "seed" and chain[-1]["gain"] is None
    for link, up in zip(chain, chain[1:]):
        assert link["parent"] == up["id"] and {"model", "patch", "gain", "fitness"} <= set(link)
        if link["gain"] is not None:
            assert link["gain"] == pytest.approx(link["fitness"] - up["fitness"])
    a = SimpleNamespace(model=["scripted"], hints=False, seed=3, selection="weighted")
    rep = rd.report(P62, st, a, {"proposer": "scripted"}, 1.0)
    assert rep["best_lineage"] == chain and rep["best_program"] == st.best_program
    assert rep["start_value"] == 2.0 and rep["beats_start"] and rep["promotions"]["runs"] == 0
    json.dumps(rep, allow_nan=True)


# ---------------------------------------------------------------- 6. --server-url, and the flags end to end
def _run_discovery_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_discovery", ROOT / "scripts/run/run_discovery.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    return rd


def test_seed_program_names_a_seed_variant_and_the_default_tabu_ruin_fires_within_the_graded_steps():
    """19 Dec 2026: the tabu seed's ruin (STUCK) must fire within the graded step budget; the earlier seed (STUCK = 800,
    dead code under 800-step cases) stays reachable, byte for byte, as --seed-program problem:tabu_stuck800."""
    from medha.discovery.grading import PolicyBenchmark660

    rd = _run_discovery_module()
    p = get("6.60p12")
    assert rd.seed_programs(p, "") == () and rd.seed_programs(p, "problem") == (p.seed_program(),)
    old = rd.seed_programs(p, "problem:tabu_stuck800")[0]
    stuck = {v: int(re.search(r"^STUCK = (\d+)", p.seed_policy(v), re.M)[1]) for v in ("tabu", "tabu_stuck800")}
    assert stuck == {"tabu": 120, "tabu_stuck800": 800} and stuck["tabu"] < PolicyBenchmark660.MAX_STEPS
    assert old.replace("STUCK = 800", "STUCK = 120") == p.seed_program()          # the only difference
    for bad in ("problem:nope", "seed"):
        with pytest.raises(SystemExit):
            rd.seed_programs(p, bad)


def test_server_urls_pair_with_the_models():
    rd = _run_discovery_module()
    models = rd.parse_models(["qwen3:8b", "mlx-community/Qwen3-14B-4bit"])
    assert rd.server_urls(["http://127.0.0.1:11434", "http://127.0.0.1:8080/v1/"], models) == [
        "http://127.0.0.1:11434/v1", "http://127.0.0.1:8080/v1"]
    with pytest.raises(SystemExit):
        rd.server_urls(["http://127.0.0.1:11434"], models)


class _FakeOpenAI(BaseHTTPRequestHandler):
    """An OpenAI-compatible chat server (as Ollama or mlx_lm.server would be) that always answers with one program."""
    calls = 0

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        type(self).calls += 1
        text = f"```python\n{PERTURB.replace('STEP', '0.05')}\n```"
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "fake"),
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                       "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_the_script_uses_an_already_running_server_through_the_gateway(tmp_path):
    srv = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        env = {"PATH": "/usr/bin:/bin", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
        cmd = [sys.executable, str(ROOT / "scripts/run/run_discovery.py"), "--problem", "6.2", "--model", "fake-model",
               "--server-url", f"http://127.0.0.1:{srv.server_port}", "--generations", "1", "--islands", "1",
               "--children", "2", "--budget-s", "0.2", "--smoke-s", "0.1", "--driver", "plain", "--out", str(tmp_path)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False, env=env)
    finally:
        srv.shutdown()
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["proposer"] == "gateway" and _FakeOpenAI.calls == 2 and rep["ledger"]["llm_calls"] == 2
    assert rep["valid_share"] > 0 and not list(tmp_path.glob("vllm-server*.log"))   # no vLLM was started


def test_the_script_runs_the_6_6_controls_from_a_record_with_promotion(tmp_path):
    base = [sys.executable, str(ROOT / "scripts/run/run_discovery.py"), "--problem", "6.6", "--seed-program", "problem",
            "--start-from", str(REC100), "--generations", "1", "--islands", "1", "--children", "2", "--budget-s", "0.6",
            "--smoke-s", "0.3", "--workers", "2", "--driver", "plain", "--promote-k", "1", "--promote-s", "1.0"]
    for flag, used in (("--mutation-control", "mutation-control"), ("--control", "control")):
        out = tmp_path / used
        r = subprocess.run(base + [flag, "--out", str(out)], capture_output=True, text=True, timeout=300, check=False)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        rep = json.loads((out / "report.json").read_text())
        start = P66.evaluate(_record100()).value
        assert rep["proposer"] == used and rep["start_value"] == pytest.approx(start)
        assert rep["best_value"] >= start and rep["promotions"]["runs"] == 1
        assert rep["certified"]["value"] == pytest.approx(rep["best_value"], rel=1e-12)   # exact rational for 6.6
        assert rep["programs"] == 2 and "promoted" in rep["history"][0]
        if rep["best_program"] is not None:
            assert rep["best_lineage"][0]["id"] == rep["best_program"] and rep["best_lineage"][-1]["patch"] == "seed"
    r = subprocess.run(base + ["--control", "--mutation-control", "--out", str(tmp_path / "x")], capture_output=True,
                       text=True, timeout=300, check=False)
    assert r.returncode != 0 and "two different controls" in r.stderr
