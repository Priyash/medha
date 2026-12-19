"""The agent orchestrator (medha/orchestrator) on a CPU: team sizing, the dispatcher's rules and LLM plans, the role
workers (coders on directions, the debugger, the researcher, the strategist), the supervisor end to end with scripted
models, the reviewer's monopoly on marks, the librarian's skills across runs, and the ablation switches."""

import math

import pytest

from medha.discovery.loop import IDENTITY, Loop, LoopConfig
from medha.discovery.problems import get
from medha.discovery.propose import ControlProposer, ScriptedProposer
from medha.gateway.client import Proposal
from medha.orchestrator import ROLES, Budget, DispatchConfig, Request, Switches, TeamConfig, run
from medha.orchestrator.dispatch import Signals, rules, validate
from medha.orchestrator.research import DIGESTS
from medha.orchestrator.roles import DIRECTION_HEADER, Direction, Note, role
from medha.orchestrator.skills import Library
from medha.orchestrator.team import PRIOR_PROMPT_TOKENS, Meter, TeamInputs, kv_capacity, size_team
from medha.orchestrator.workers import Marks, analyse, build, coder_children, research, review, strategise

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
BROKEN = "def search(best, budget_s, seed):\n    raise RuntimeError('broken STEP')\n"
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


class Recording(ControlProposer):
    """The control (no model), keeping every prompt it was sent."""

    def __init__(self):
        super().__init__(IDENTITY)
        self.prompts = []

    def propose(self, prompts):
        self.prompts += prompts
        return super().propose(prompts)


# ---------------------------------------------------------------------------------------------------- team size
def test_each_limit_binds_in_turn():
    s = size_team(_inputs(kv_tokens=60_000))                    # 60k KV tokens / (4 calls x 3000) = 5
    assert (s.n, s.binding, s.memory_slots) == (5, "memory", 5)
    s = size_team(_inputs(kv_tokens=60_000, tokens_left=30_000))   # 30k left / 12k a generation = 2
    assert (s.n, s.binding, s.token_slots) == (2, "tokens", 2)
    s = size_team(_inputs(kv_tokens=60_000, tokens_per_s=400, target_gen_s=90))   # 400 x 90 / 12k = 3
    assert (s.n, s.binding, s.throughput_slots) == (3, "throughput", 3)
    s = size_team(_inputs(cap=2))
    assert (s.n, s.binding) == (2, "cap") and s.memory_slots == math.inf
    assert s.row()["memory_slots"] is None and s.row()["inputs"]["kv_tokens"] is None


def test_the_team_is_never_empty_and_a_fast_last_round_may_grow_it():
    assert size_team(_inputs(kv_tokens=1000, tokens_left=10)).n == 1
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


# ---------------------------------------------------------------------------------------------------- the catalog
def test_the_catalog_has_every_role_and_evolver_is_an_alias():
    assert {"coder", "debugger", "strategist", "researcher", "analyst", "reviewer", "librarian"} <= set(ROLES)
    assert role("evolver") is ROLES["coder"]
    assert ROLES["strategist"].tier == ROLES["researcher"].tier == "heavy"
    assert ROLES["coder"].tier == ROLES["debugger"].tier == "fast"
    assert not ROLES["reviewer"].gateway_role and not ROLES["librarian"].gateway_role     # no LLM
    with pytest.raises(ValueError):
        Switches(disabled=("evolver",)).disabled_roles()                                  # no run without coders


# ---------------------------------------------------------------------------------------------------- the dispatcher
def _sig(**kw):
    base = dict(round=5, generation=4, valid_share=0.9, failed=0, stalled=0, new_best=False)
    return Signals(**{**base, **kw})


def test_the_rules_staff_what_the_state_calls_for():
    cfg = DispatchConfig(low_valid=0.5, plateau=3, early=2, analyst_every=10)
    calm = rules(_sig(), 3, cfg, set())
    assert calm.counts == {"coder": 3, "debugger": 0, "strategist": 0, "researcher": 0, "analyst": 0, "reviewer": 0}
    broken = rules(_sig(valid_share=0.25, failed=3), 3, cfg, set())
    assert broken.counts["debugger"] == 1 and "0.25 < 0.5" in broken.reasons["debugger"]
    assert rules(_sig(valid_share=0.25, failed=0), 3, cfg, set()).counts["debugger"] == 0   # nothing to fix
    flat = rules(_sig(stalled=4), 3, cfg, set())
    assert flat.counts["strategist"] == flat.counts["researcher"] == 1 and "flat for 4" in flat.reasons["strategist"]
    assert rules(_sig(round=2, generation=1), 3, cfg, set()).counts["analyst"] == 1     # early run
    first = rules(_sig(round=1, generation=0), 3, cfg, set())
    assert first.counts["analyst"] == 0 and first.reasons["analyst"] == "nothing archived yet"
    assert rules(_sig(new_best=True), 3, cfg, set()).counts["reviewer"] == 1
    off = rules(_sig(stalled=4), 3, cfg, {"researcher"})
    assert off.counts["researcher"] == 0 and off.reasons["researcher"].startswith("disabled")


def test_a_debugger_is_staffed_when_children_fail_and_asks_for_their_fixes():
    prop = ScriptedProposer([BROKEN.replace("STEP", str(i)) for i in range(20)])
    res = run(Request("6.2", loop=_loop(generations=2)), prop, **QUIET)
    first, second = res.rounds
    assert first["team"]["debugger"] == 0 and second["team"]["debugger"] == 1          # nothing failed before round 1
    assert "valid share 0.00" in second["reasons"]["debugger"]
    failed = {p.id for p in res.state.programs if p.generation == 0 and p.patch == "full" and not p.valid}
    tried = set(second["debugger"]["attempted"])
    assert len(tried) == 2 and tried <= failed and second["debugger"]["fixed"] == 0   # one coder's worth of calls
    fixes = [p for p in res.state.programs if p.parent in failed]
    assert {p.parent for p in fixes} == tried and res.ledger["debugger"]["calls"] == 2
    assert res.ledger["total"]["calls"] == res.ledger["coder"]["calls"] + res.ledger["debugger"]["calls"]


def test_a_plateau_staffs_strategist_and_researcher_whose_directions_reach_the_coders():
    prop = Recording()                                           # the identity never improves: the best stays flat
    req = Request("6.2", loop=_loop(generations=4), team=TeamConfig(max_agents=2),
                  dispatch=DispatchConfig(plateau=2))
    res = run(req, prop, **QUIET)
    staffed = [r["round"] for r in res.rounds if r["team"]["strategist"]]
    assert staffed and staffed == [r["round"] for r in res.rounds if r["team"]["researcher"]]
    r = next(r for r in res.rounds if r["team"]["strategist"])
    ideas = [d["idea"] for d in r["strategist"]["directions"]]
    assert 2 <= len(ideas) <= 5 and r["researcher"]["notes"]
    assert [c["direction"] for c in r["coders"]] == [ideas[a % len(ideas)] for a in range(r["agents"])]
    with_dir = [p for p in prop.prompts if DIRECTION_HEADER in p]
    assert with_dir and all(any(i in p for i in ideas) for p in with_dir)
    assert not any(DIRECTION_HEADER in p for p in prop.prompts[:2])       # none before the strategist ran


def test_an_invalid_llm_plan_falls_back_to_the_rules():
    class Gate(ScriptedProposer):
        def __init__(self, plan):
            super().__init__([PERTURB.replace("STEP", "0.1")])
            self.plan = plan

        def complete(self, role_name, prompts):
            return [Proposal(self.plan if role_name == "plan" else "- a note", "heavy", 10, 0.0) for _ in prompts]

    req = Request("6.2", Budget(llm_calls=100), _loop(generations=1, budget_s=0.05, smoke_s=0.05),
                  team=TeamConfig(max_agents=2),
                  dispatch=DispatchConfig(llm_plan=True))
    for bad in ('{"team": {"coder": 99}}', '{"team": {"wizard": 1, "coder": 1}}', "I would hire two coders.",
                '{"team": {"coder": 1, "debugger": 2}}'):
        res = run(req, Gate(bad), **QUIET)
        assert res.rounds[0]["plan_source"].startswith("rules (llm plan invalid"), bad
        assert res.rounds[0]["team"]["coder"] == 2 and res.ledger["dispatcher"]["calls"] == 1
    good = run(req, Gate('```json\n{"team": {"evolver": 1, "analyst": 0}, "why": "small first"}\n```'), **QUIET)
    assert good.rounds[0]["plan_source"] == "llm" and good.rounds[0]["team"]["coder"] == 1
    assert good.switches["llm_plan"] and good.ledger["total"]["calls"] == good.ledger["coder"]["calls"] + 1
    with pytest.raises(ValueError, match="disabled"):
        validate({"team": {"coder": 1, "researcher": 1}}, 2, {"researcher"}, 10)
    with pytest.raises(ValueError, match="calls left"):
        validate({"team": {"coder": 2, "analyst": 1}}, 2, set(), 2)


# ---------------------------------------------------------------------------------------------------- the workers
def test_coders_get_distinct_parents_under_puct():
    seeds = tuple(PERTURB.replace("STEP", s) for s in ("0.2", "0.05", "0.01"))
    lp = Loop(P62, Recording(), _loop(islands=2, children_per_island=1, selection="puct", seed_programs=seeds,
                                         budget_s=0.05, smoke_s=0.05))
    st = lp.init()                                              # 2 islands x 3 seeds: six lineages
    teams = coder_children(lp, st, 3)                           # 3 coders x 2 parents each
    parents = [c.parent for t in teams for c in t]
    assert [len(t) for t in teams] == [2, 2, 2] and len(set(parents)) == 6
    assert all(c.prompt for t in teams for c in t)


def test_each_coder_works_on_its_own_direction():
    prop = Recording()
    lp = Loop(P62, prop, _loop())
    st = lp.init()
    dirs = [Direction("use blocks", "single moves stall", "the move step"),
            Direction("anneal", "greedy is stuck", "the acceptance rule")]
    rnd = build(lp, st, 3, dirs)
    assert [r.direction for r in rnd.coders] == ["use blocks", "anneal", "use blocks"]
    assert [sum("use blocks" in p for p in prop.prompts), sum("anneal" in p for p in prop.prompts)] == [4, 2]
    assert rnd.coder_calls == 6 and st.generation == 1


def test_the_researcher_cites_a_digest_file(tmp_path):
    lp = Loop(P62, Recording(), _loop())
    st = lp.init()
    rep = research(P62, st, digests_dir=DIGESTS)
    assert rep.source == "retrieval" and rep.notes
    assert any(n.source.startswith("research/digests/") and ":L" in n.source for n in rep.notes)
    assert all(n.source.startswith("research/digests/") or n.source == "problem hints" for n in rep.notes)
    assert any("[research/digests/" in s for s in st.scratchpad)
    # with a model: a note keeps its citation only if it is one it was given; an invented one is dropped
    (tmp_path / "x.md").write_text("# x\n- A continuation in the number of steps escapes the plateau of local "
                                   "optimisers on step function autocorrelation bounds (L10-12).\n")
    cited = next(n.source for n in research(P62, lp.init(), digests_dir=tmp_path).notes if "x.md" in n.source)

    def complete(role_name, prompts):
        return [Proposal(f"- double the steps and reoptimise [{cited}]\n- trust me [made/up.md:L1]", "heavy", 5)]

    rep = research(P62, lp.init(), complete, calls_left=1, tokens_left=100, digests_dir=tmp_path)
    assert rep.source == "llm" and [(n.text, n.source) for n in rep.notes] == [("double the steps and reoptimise",
                                                                                cited)]


def test_the_strategist_validates_the_models_directions():
    lp = Loop(P62, Recording(), _loop())
    st = lp.init()
    good = '[{"idea": "blocks", "why": "stall", "part": "moves"}, {"idea": "anneal", "why": "greedy", "part": "accept"}]'
    rep = strategise(P62, st, [], 2, lambda r, p: [Proposal(good, "heavy", 9)], calls_left=1, tokens_left=99)
    assert rep.source == "llm" and [d.idea for d in rep.directions] == ["blocks", "anneal"] and rep.llm_calls == 1
    rep = strategise(P62, st, [Note("double the steps", "research/digests/x.md:L2")], 3,
                     lambda r, p: [Proposal('[{"idea": "only one"}]', "heavy", 9)], calls_left=1, tokens_left=99)
    assert rep.source == "rules" and len(rep.directions) == 3 and rep.directions[0].idea == "double the steps"


# ---------------------------------------------------------------------------------------------------- the supervisor
def test_a_two_round_scripted_job_runs_end_to_end(tmp_path):
    req = Request("6.2", Budget(tokens=10**6), _loop(), team=TeamConfig(max_agents=2, kv_tokens=10**6),
                  skills_dir=str(tmp_path / "skills"), run_id="t1")
    res = run(req, _scripted(), save_to=tmp_path / "state.json", **QUIET)
    assert len(res.rounds) == 2 and len(res.team) == 2 and res.stop_reason.startswith("loop")
    import importlib.util
    assert res.ledger["driver"] == ("langgraph" if importlib.util.find_spec("langgraph") else "plain")   # CI may lack langgraph
    assert all(r["agents"] == 2 and r["calls"] == 4 for r in res.rounds)        # 2 coders x 1 island x 2 children
    assert res.team[0]["inputs"]["measured"] is False and res.team[1]["inputs"]["measured"] is True
    assert res.ledger["total"]["calls"] == 8 and res.best_value < 2.0           # the constant start scores 2
    assert res.review.consistent and "exact" in res.review.certified
    assert res.review.certified["value"] == pytest.approx(res.best_value, abs=1e-12)
    assert all(len(r["coders"]) == 2 and sum(c["children"] for c in r["coders"]) == 4 for r in res.rounds)
    assert [r["team"]["analyst"] for r in res.rounds] == [0, 1] and res.rounds[1]["reasons"]["analyst"] == "early run"
    assert res.rounds[0]["team"]["reviewer"] == 1 and "review" in res.rounds[0]          # a new best in round 1
    assert res.rounds[0]["reasons"]["reviewer"] == "new best this round"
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
        def complete(self, role_name, prompts):
            assert role_name == ROLES["analyst"].gateway_role
            return [Proposal("- try larger steps\n- keep the mass centred", "heavy@t0.8", 50, 0.0) for _ in prompts]

    req = Request("6.2", Budget(llm_calls=40), _loop(generations=3), team=TeamConfig(max_agents=2))
    res = run(req, Gate([PERTURB.replace("STEP", "0.1")]), **QUIET)
    assert "analyst" not in res.rounds[0] and res.rounds[1]["analyst"]["source"] == "llm"
    assert res.ledger["analyst"]["calls"] == 2                                           # rounds 2 and 3 (early)
    assert res.ledger["total"]["calls"] == res.ledger["coder"]["calls"] + 2
    assert "analyst: try larger steps" in res.state.scratchpad


# ---------------------------------------------------------------------------------------------------- the reviewer
def test_only_the_reviewer_marks_a_record():
    prop = ScriptedProposer([PERTURB.replace("STEP", "0.1")] + [BROKEN.replace("STEP", str(i)) for i in range(9)])
    res = run(Request("6.2", loop=_loop(generations=3), dispatch=DispatchConfig(plateau=1)), prop, **QUIET)
    staffed = {r for row in res.rounds for r, n in row["team"].items() if n}
    assert {"coder", "reviewer"} <= staffed and len(staffed) > 2            # several kinds of worker ran
    assert res.marks and all(m["by"] == "reviewer" for m in res.marks)
    assert res.marks[-1]["exact"] and res.marks[-1]["program"] == res.state.best_program
    for name in ROLES:
        if name != "reviewer":
            with pytest.raises(PermissionError):
                Marks().mark(ROLES[name], {"value": 1.0})
    assert [r for r in ROLES.values() if r.allows("mark_record")] == [ROLES["reviewer"]]
    with pytest.raises(PermissionError):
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
    assert all(s.source == "a" and 0 < s.gain < math.inf and s.value < 2.0 for s in saved)
    expected = [s.name for s in Library(skills).offer(P62, 2)]       # before the run: it may save skills of its own
    second = run(Request("6.2", loop=_loop(generations=1), skills_dir=str(skills), run_id="b"),
                 ControlProposer(IDENTITY), **QUIET)
    assert second.librarian.offered == expected
    seeds = {p.code for p in second.state.programs if p.patch == "seed"}
    assert {s.program for s in saved if s.name in second.librarian.offered} <= seeds
    assert any(n.startswith("skill ") for n in second.state.scratchpad)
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
    assert not off.switches["orchestrator"] and not off.switches["adaptive_team"]
    assert off.switches["disabled"] == sorted(set(ROLES) - {"coder", "reviewer"})
    assert off.switches["coder"] and off.switches["reviewer"] and not off.switches["strategist"]
    assert all(r["n"] == 1 and r["binding"] == "orchestrator off" for r in off.team)
    staffed = {r for row in off.rounds for r, n in row["team"].items() if n}
    assert staffed <= {"coder", "reviewer"} and off.ledger["total"]["calls"] == 8
    on = run(Request("6.2", budget, _loop(generations=10), team=TeamConfig(max_agents=4)), _scripted(), **QUIET)
    assert on.switches["orchestrator"] and on.switches["analyst"]
    assert not on.switches["librarian"] and on.switches["disabled"] == ["librarian"]   # no skills directory
    assert on.ledger["total"]["calls"] == 8 and on.stop_reason == "budget: LLM calls"   # equal LLM calls
    assert max(r["agents"] for r in on.rounds) > 1
    some = run(Request("6.2", Budget(llm_calls=12), _loop(), Switches(analyst=False, disabled=("debugger",)),
                       TeamConfig(max_agents=2)), _scripted(), **QUIET)
    assert some.switches["disabled"] == ["analyst", "debugger", "librarian"] and len(some.rounds) == 2
    assert all(r["team"]["analyst"] == 0 for r in some.rounds)
    assert some.rounds[1]["reasons"]["analyst"] == "disabled (would have run: early run)"
    assert all("team" in r and "reasons" in r for r in some.rounds)


def test_the_rules_analyst_writes_notes_from_the_archive():
    res = run(Request("6.2", loop=_loop(generations=2), switches=Switches(analyst=False)), _scripted(), **QUIET)
    rep = analyse(P62, res.state)
    assert rep.source == "rules" and rep.notes[0].startswith("best ")
    assert res.state.scratchpad[-len(rep.notes):] == ["analyst: " + n for n in rep.notes]


def test_the_researcher_leaves_the_hints_out_when_the_run_has_hints_off():
    from medha.discovery.problems import get
    from medha.orchestrator import research as lib

    p = get("6.2")
    assert any(x.source == "problem hints" for x in lib.passages(p))
    assert not any(x.source == "problem hints" for x in lib.passages(p, hints=False))
