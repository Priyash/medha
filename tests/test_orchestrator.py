"""The agent orchestrator (medha/orchestrator) on a CPU: team sizing, the supervisor end to end with a scripted model, the
reviewer's monopoly on marks, the librarian's skills across runs, and the ablation switches."""

import math

import pytest

from medha.discovery.loop import IDENTITY, LoopConfig
from medha.discovery.problems import get
from medha.discovery.propose import ControlProposer, ScriptedProposer
from medha.gateway.client import Proposal
from medha.orchestrator import ROLES, Budget, Request, Switches, TeamConfig, run
from medha.orchestrator.skills import Library
from medha.orchestrator.team import PRIOR_PROMPT_TOKENS, Meter, TeamInputs, kv_capacity, size_team
from medha.orchestrator.workers import Marks, analyse, review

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
QUIET = dict(log=lambda *_: None)


def _scripted():
    return ScriptedProposer([PERTURB.replace("STEP", s) for s in ("0.2", "0.05", "0.01", "0.1")])


def _loop(**kw):
    base = dict(islands=1, children_per_island=2, generations=2, budget_s=0.2, smoke_s=0.1, workers=4, seed=3)
    return LoopConfig(**{**base, **kw})


def _inputs(**kw):
    base = dict(cap=8, calls_per_agent=4, tokens_left=math.inf, kv_tokens=None, context_per_call=3000,
                tokens_per_agent_gen=12_000, measured=True)
    return TeamInputs(**{**base, **kw})


# ---------------------------------------------------------------------------------------------------- team size
def test_each_limit_binds_in_turn():
    # memory: 60k KV tokens / (4 calls x 3000) = 5 agents
    s = size_team(_inputs(kv_tokens=60_000))
    assert (s.n, s.binding, s.memory_slots) == (5, "memory", 5)
    # tokens: 30k tokens left / 12k a generation = 2 agents
    s = size_team(_inputs(kv_tokens=60_000, tokens_left=30_000))
    assert (s.n, s.binding, s.token_slots) == (2, "tokens", 2)
    # throughput: 400 tokens/s x 90 s / 12k = 3 agents
    s = size_team(_inputs(kv_tokens=60_000, tokens_per_s=400, target_gen_s=90))
    assert (s.n, s.binding, s.throughput_slots) == (3, "throughput", 3)
    # the cap, when nothing else binds
    s = size_team(_inputs(cap=2))
    assert (s.n, s.binding) == (2, "cap") and s.memory_slots == math.inf
    assert s.row()["memory_slots"] is None and s.row()["inputs"]["kv_tokens"] is None


def test_the_team_is_never_empty_and_a_fast_last_round_may_grow_it():
    assert size_team(_inputs(kv_tokens=1000, tokens_left=10)).n == 1
    # the rate measured at 2 agents allows 1, but the last generation finished inside the target: at least 3
    s = size_team(_inputs(tokens_per_s=100, target_gen_s=100, last_k=2, last_gen_s=40))
    assert (s.n, s.binding) == (3, "throughput")
    assert size_team(_inputs(tokens_per_s=100, target_gen_s=100, last_k=2, last_gen_s=150)).n == 1


def test_the_meter_uses_the_prior_until_the_ledger_has_data():
    m = Meter()
    x = m.inputs(cap=4, calls_per_agent=4, tokens_left=1e6, kv_tokens=None, max_answer_tokens=2048, target_gen_s=0)
    assert not x.measured and x.tokens_per_agent_gen == 4 * 3000 and x.context_per_call == PRIOR_PROMPT_TOKENS + 2048
    m.add_round(k=2, calls=8, tokens=16_000, wall_s=20.0)
    x = m.inputs(cap=4, calls_per_agent=4, tokens_left=1e6, kv_tokens=None, max_answer_tokens=2048, target_gen_s=0)
    assert x.measured and x.tokens_per_agent_gen == 8000 and x.context_per_call == 2000 and x.tokens_per_s == 800


def test_kv_capacity_comes_from_the_memory_planner():
    from medha.compute.models import MODELS

    spec = next(m for m in MODELS.values() if m.hf_id == "Qwen/Qwen3-4B")
    assert kv_capacity("Qwen/Qwen3-4B", 16, 1, False) == pytest.approx(spec.kv_capacity_tokens(16, 0.88, 1))
    assert kv_capacity("Qwen/Qwen3-4B", 80, 1, True) > kv_capacity("Qwen/Qwen3-4B", 16, 1, False) > 0
    assert kv_capacity("not/a-model", 16, 1, False) is None


# ---------------------------------------------------------------------------------------------------- the supervisor
def test_a_two_round_scripted_job_runs_end_to_end(tmp_path):
    req = Request("6.2", Budget(tokens=10**6), _loop(), team=TeamConfig(max_agents=2, kv_tokens=10**6),
                  skills_dir=str(tmp_path / "skills"), run_id="t1")
    res = run(req, _scripted(), save_to=tmp_path / "state.json", **QUIET)
    assert len(res.rounds) == 2 and len(res.team) == 2 and res.stop_reason.startswith("loop")
    assert res.ledger["driver"] == "langgraph"
    assert all(r["agents"] == 2 and r["calls"] == 4 for r in res.rounds)        # 2 evolvers x 1 island x 2 children
    assert res.team[0]["inputs"]["measured"] is False and res.team[1]["inputs"]["measured"] is True
    assert res.ledger["total"]["calls"] == 8 and res.best_value < 2.0           # the constant start scores 2
    assert res.review.consistent and "exact" in res.review.certified
    assert res.review.certified["value"] == pytest.approx(res.best_value, abs=1e-12)
    assert all(len(r["evolvers"]) == 2 and sum(e["children"] for e in r["evolvers"]) == 4 for r in res.rounds)
    assert any(n.startswith("analyst: ") for n in res.state.scratchpad)
    assert (tmp_path / "state.json").exists()
    d = res.to_dict()
    assert "state" not in d and d["switches"]["orchestrator"]


def test_the_plain_driver_gives_the_same_run():
    req = Request("6.2", loop=_loop(generations=1), team=TeamConfig(max_agents=2))
    res = run(req, _scripted(), driver="plain", **QUIET)
    assert res.ledger["driver"] == "plain" and len(res.rounds) == 1 and res.ledger["total"]["calls"] == 4


def test_the_llm_analyst_spends_from_the_same_budget():
    class Gate(ScriptedProposer):
        def complete(self, role, prompts):
            assert role == ROLES["analyst"].gateway_role
            return [Proposal("- try larger steps\n- keep the mass centred", "heavy@t0.8", 50, 0.0) for _ in prompts]

    req = Request("6.2", Budget(llm_calls=40), _loop(generations=2), team=TeamConfig(max_agents=2))
    res = run(req, Gate([PERTURB.replace("STEP", "0.1")]), **QUIET)
    assert res.rounds[0]["analyst"]["source"] == "llm" and res.ledger["analyst"]["calls"] == 2
    assert res.ledger["total"]["calls"] == res.ledger["evolver"]["calls"] + 2
    assert "analyst: try larger steps" in res.state.scratchpad


# ---------------------------------------------------------------------------------------------------- the reviewer
def test_only_the_reviewer_marks_a_record():
    res = run(Request("6.2", loop=_loop(generations=1), switches=Switches(librarian=False)), _scripted(), **QUIET)
    assert res.marks and all(m["by"] == "reviewer" for m in res.marks)
    assert res.marks[0]["exact"] and res.marks[0]["program"] == res.state.best_program
    for name in ("evolver", "analyst", "librarian"):
        with pytest.raises(PermissionError):
            Marks().mark(ROLES[name], {"value": 1.0})
    assert [r for r in ROLES.values() if r.allows("mark_record")] == [ROLES["reviewer"]]
    with pytest.raises(PermissionError):                       # and the analyst cannot certify either
        ROLES["analyst"].require("certify")


def test_the_reviewer_refuses_a_claim_the_construction_does_not_back():
    res = run(Request("6.2", loop=_loop(generations=1)), _scripted(), **QUIET)
    st = res.state
    st.best_value = 1.40                                        # a claim better than the stored construction scores
    marks = Marks()
    rep = review(P62, st, marks)
    assert not rep.consistent and not marks.rows and "skipped" in rep.certified and not rep.beats_record


# ---------------------------------------------------------------------------------------------------- the librarian
def test_skills_round_trip_across_runs(tmp_path):
    skills = tmp_path / "skills"
    first = run(Request("6.2", loop=_loop(), skills_dir=str(skills), run_id="a"), _scripted(), **QUIET)
    assert first.librarian.offered == [] and first.librarian.saved
    saved = Library(skills).load("6.2")
    assert {s.name for s in saved} == set(first.librarian.saved)
    assert all(s.source == "a" and s.gain > 0 and s.value < 2.0 for s in saved)
    second = run(Request("6.2", loop=_loop(generations=1), skills_dir=str(skills), run_id="b"),
                 ControlProposer(IDENTITY), **QUIET)
    assert second.librarian.offered == [s.name for s in Library(skills).offer(P62, 2)]
    seeds = {p.code for p in second.state.programs if p.patch == "seed"}
    assert {s.program for s in saved if s.name in second.librarian.offered} <= seeds
    assert any(n.startswith("skill ") for n in second.state.scratchpad)
    # a later run without the librarian is offered nothing
    off = run(Request("6.2", loop=_loop(generations=1), switches=Switches(librarian=False), skills_dir=str(skills)),
              ControlProposer(IDENTITY), **QUIET)
    assert off.librarian.offered == [] and not off.switches["librarian"]


def test_the_library_keeps_the_best_few(tmp_path):
    first = run(Request("6.2", loop=_loop(generations=3), skills_dir=str(tmp_path), team=TeamConfig(keep_skills=1)),
                _scripted(), **QUIET)
    kept = Library(tmp_path).load("6.2")
    assert len(kept) == 1 and first.librarian.saved == [kept[0].name]


# ---------------------------------------------------------------------------------------------------- ablations
def test_ablation_switches_are_recorded_and_honoured():
    budget = Budget(llm_calls=8)
    off = run(Request("6.2", budget, _loop(generations=10), Switches(orchestrator=False),
                      TeamConfig(max_agents=4)), _scripted(), **QUIET)
    assert off.switches == {"orchestrator": False, "analyst": False, "librarian": False, "adaptive_team": False,
                            "reviewer": True}
    assert all(r["n"] == 1 and r["binding"] == "orchestrator off" for r in off.team)
    assert all("analyst" not in r for r in off.rounds) and off.ledger["total"]["calls"] == 8
    on = run(Request("6.2", budget, _loop(generations=10), team=TeamConfig(max_agents=4)), _scripted(), **QUIET)
    assert on.switches["orchestrator"] and on.switches["analyst"]
    assert not on.switches["librarian"]                         # no skills directory: recorded as off
    assert on.ledger["total"]["calls"] == 8 and on.stop_reason == "budget: LLM calls"   # equal LLM calls
    assert max(r["agents"] for r in on.rounds) > 1
    no_analyst = run(Request("6.2", Budget(llm_calls=4), _loop(), Switches(analyst=False)), _scripted(), **QUIET)
    assert not no_analyst.switches["analyst"] and all("analyst" not in r for r in no_analyst.rounds)


def test_the_rules_analyst_writes_notes_from_the_archive():
    res = run(Request("6.2", loop=_loop(generations=2), switches=Switches(analyst=False)), _scripted(), **QUIET)
    rep = analyse(P62, res.state)
    assert rep.source == "rules" and rep.notes[0].startswith("best ")
    assert res.state.scratchpad[-len(rep.notes):] == ["analyst: " + n for n in rep.notes]
