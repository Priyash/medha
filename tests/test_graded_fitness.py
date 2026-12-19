"""Program grading (medha/discovery/grading.py, LoopConfig(fitness="graded")): a program is scored as a search method on a
fixed benchmark, so a method that only helps away from the optimum is no longer tied with a do-nothing program.

The programs run in-process here (InlineRunner) so the tests are fast and deterministic; the sandboxed ProgramRunner is the
same interface."""

import math
import time

import numpy as np
import pytest

from medha.core.runner import RunResult
from medha.discovery import grading, prompt
from medha.discovery.evaluate import Evaluator
from medha.discovery.loop import IDENTITY, Loop, LoopConfig
from medha.discovery.problems import get
from medha.discovery.problems.no_five_sphere_policy import NoFiveSpherePolicy660
from medha.discovery.propose import ControlProposer, MutationProposer, ScriptedProposer


class InlineRunner:
    """ProgramRunner's interface, in this process; records every call's (start, seed)."""

    def __init__(self):
        self.calls = []

    def call(self, src, entry, args, budget_s):
        self.calls.append((src, args[0], args[2]))
        ns = {}
        try:
            exec(compile(src, "<program>", "exec"), ns)
            return RunResult(True, ns[entry](*args), "", 0.01)
        except Exception as e:                       # noqa: BLE001  a crash is a failed run, as in the sandbox
            return RunResult(False, None, f"{type(e).__name__}: {e}", 0.01)


# a coarse hill climber: large multiplicative kicks, a fixed number of tries. It lifts a poor start a lot and can do
# nothing for a polished one, so from the best construction it ties the identity.
CLIMB_66 = '''
import numpy as np

STEPS = 300
KICK = 0.5

def r(m, a):
    n = len(a)
    c = np.correlate(a, a, mode="full")[n - 1:]
    lags = c[: m + 1] if m < n else np.concatenate([c, np.zeros(m + 1 - n)])
    return m * lags.min() / np.abs(a).sum() ** 2

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    m, a = best["steps_per_unit"], np.array(best["heights"], dtype=float)
    cur = r(m, a)
    out = a.copy()
    for _ in range(STEPS):
        b = out.copy()
        i = rng.integers(len(b))
        b[i] = max(0.0, b[i] * np.exp(KICK * rng.standard_normal()))
        v = r(m, b)
        if v > cur * (1 + 1e-9):
            out, cur = b, v
    return best if cur <= r(m, a) * (1 + 1e-9) else {"steps_per_unit": m, "heights": out.tolist()}
'''

CLIMB_62 = '''
import numpy as np

STEPS = 300
KICK = 0.5

def r(a):
    return 2 * len(a) * np.convolve(a, a).max() / a.sum() ** 2

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    cur, out = r(a), a.copy()
    for _ in range(STEPS):
        b = out.copy()
        i = rng.integers(len(b))
        b[i] = b[i] * np.exp(KICK * rng.standard_normal())
        v = r(b)
        if v < cur * (1 - 1e-9):
            out, cur = b, v
    return best if cur >= r(a) * (1 - 1e-9) else out.tolist()
'''

CRASH = "def search(best, budget_s, seed):\n    raise RuntimeError('no')\n"


def graded_loop(problem, proposer, **kw):
    cfg = LoopConfig(fitness="graded", islands=2, children_per_island=2, generations=1, workers=4, reflect_every=0,
                     reset_every=0, **kw)
    return Loop(problem, proposer, cfg, evaluator=Evaluator(problem, runner=InlineRunner(), budget_s=1, smoke_s=0.5))


# ---------------------------------------------------------------------------------------------------- default mode
def test_value_mode_is_the_default_and_leaves_no_graded_trace():
    p = get("6.6")
    cfg = LoopConfig(islands=1, children_per_island=2, generations=1, workers=2)
    assert cfg.fitness == "value" and not cfg.graded
    loop = Loop(p, ScriptedProposer([CLIMB_66]), cfg, evaluator=Evaluator(p, runner=InlineRunner(), budget_s=1,
                                                                          smoke_s=0.5))
    assert loop.bench is None and loop.grader is None
    st = loop.run(log=lambda *_: None)
    assert all("grade" not in h for h in st.history)
    for q in st.programs:
        assert "cases" not in q.detail and "gain_over_seed" not in q.detail
        if q.valid:
            assert q.fitness == q.value                    # 6.6 is maximised: fitness is the value itself
    assert math.isnan(st.seed_grade)
    par = st.programs[0]
    assert prompt.build(p, par, [], best_value=0.3) == prompt.build(p, par, [], best_value=0.3, objective="")
    assert "graded mode" not in prompt.build(p, par, [], best_value=0.3)


def test_graded_mode_refuses_a_problem_without_hooks_and_a_bad_fitness_name():
    with pytest.raises(ValueError):
        LoopConfig(fitness="grades")
    with pytest.raises(ValueError, match="benchmark"):
        Loop(get("6.42"), ScriptedProposer([IDENTITY]), LoopConfig(fitness="graded"))


# ---------------------------------------------------------------------------------------------------- separation
@pytest.mark.parametrize("key, climber", [("6.6", CLIMB_66), ("6.2", CLIMB_62)])
def test_graded_mode_separates_a_good_program_from_a_do_nothing_one_where_value_mode_ties(key, climber):
    p = get(key)
    bench = grading.Benchmark(p)
    runner = InlineRunner()
    # value mode, from a polished construction: the climber's own fixed point, which neither program can improve
    ev = Evaluator(p, runner=runner, budget_s=1, smoke_s=0.5)
    start = bench.cases[0].start
    for _ in range(3):
        start = ev(climber, start, 7).construction
    good, idle = ev(climber, start, 7), ev(IDENTITY, start, 7)
    assert good.score.valid and idle.score.valid and good.score.value == idle.score.value
    # graded mode: the same two programs on the benchmark
    grader = grading.Grader(p, bench, runner=runner, smoke_s=0.5)
    g_good, g_idle, g_crash = grader.grade_all([climber, IDENTITY, CRASH], workers=4)
    assert g_good.score.valid and g_idle.score.valid
    assert g_good.score.value > g_idle.score.value + bench.noise
    assert not g_crash.score.valid                          # invalid on every case: an invalid program
    assert [r["case"] for r in g_good.cases] == [c.name for c in bench.cases]
    for r_good, r_idle in zip(g_good.cases, g_idle.cases):  # the climber never does worse than standing still
        assert p.better(r_good["value"], r_idle["value"]) or r_good["value"] == r_idle["value"]


def test_a_case_that_fails_gets_the_worst_result_for_that_case():
    p = get("6.6")
    bench = grading.Benchmark(p)
    half = ("def search(best, budget_s, seed):\n    if best['steps_per_unit'] == 64:\n        raise ValueError('x')\n"
            "    return best\n")
    g = grading.Grader(p, bench, runner=InlineRunner(), smoke_s=0.5)(half)
    rows = {r["case"]: r for r in g.cases}
    assert g.score.valid and not rows["random_m64"]["valid"] and "ValueError" in rows["random_m64"]["reason"]
    ok = [r["value"] for r in g.cases if r["valid"]]
    assert g.score.value == pytest.approx(sum(ok) / len(bench.cases))      # the failed case counts as R = 0


# ---------------------------------------------------------------------------------------------------- determinism
def test_cases_are_fixed_and_every_program_sees_the_same_starts_and_seeds():
    for key in ("6.6", "6.2", "6.60p12"):
        p = get(key)
        a, b = grading.Benchmark(p).cases, grading.Benchmark(p).cases
        assert [(c.name, c.seed, c.budget_s) for c in a] == [(c.name, c.seed, c.budget_s) for c in b]
        def body(s):                                        # 6.6: heights; 6.60p: {"construction", "max_steps"}
            return s if isinstance(s, list) else s.get("heights", [s.get("construction"), s.get("max_steps")])
        assert all(np.array_equal(np.asarray(body(x.start), dtype=object), np.asarray(body(y.start), dtype=object))
                   for x, y in zip(a, b))
        assert len({c.seed for c in a}) == len(a)
    p = get("6.6")
    runner = InlineRunner()
    grader = grading.Grader(p, grading.Benchmark(p), runner=runner, smoke_s=0.5)
    g1, g2 = grader.grade_all([CLIMB_66, CLIMB_66 + "# again\n"], workers=4)
    assert g1.score.value == g2.score.value
    assert [r["value"] for r in g1.cases] == [r["value"] for r in g2.cases]
    seen = {}
    for src, start, seed in runner.calls:
        seen.setdefault(src, set()).add((start["steps_per_unit"], len(start["heights"]), seed))
    assert len(set(map(frozenset, seen.values()))) == 1     # both programs: the same (start, seed) pairs


def test_grade_budget_override_applies_to_every_case():
    bench = grading.Benchmark(get("6.6"), budget_s=3)
    assert {c.budget_s for c in bench.cases} == {3}


# ---------------------------------------------------------------------------------------------------- the loop
def test_graded_loop_records_grades_gain_over_seed_and_still_updates_the_record_track():
    p = get("6.6")                                          # starts from the baseline (0.25): the cases beat it
    variants = [CLIMB_66.replace("STEPS = 300", f"STEPS = {n}") for n in (200, 300, 400, 500)]
    loop = graded_loop(p, ScriptedProposer(variants), promote_k=1, promote_s=1)
    st = loop.init()
    assert st.programs[0].valid and st.seed_grade == st.programs[0].fitness   # the identity seed, graded once
    assert st.best_value > 0.39                             # its m100 case already beat the baseline's 0.25
    st = loop.run(st, log=lambda *_: None)
    kids = [q for q in st.programs if q.patch in ("full", "diff")]
    assert kids and all(q.valid and q.detail["cases"] and q.fitness == q.detail["grade"] for q in kids)
    assert all(q.detail["gain_over_seed"] > 0 for q in kids)
    row = st.history[-1]["grade"]
    assert row["children"] == len(kids) and row["beat_parent"] == len(kids) and row["max"] >= row["mean"]
    promoted = [q for q in st.programs if q.patch == "promoted"]
    assert promoted and promoted[0].fitness == st.by_id(promoted[0].parent).fitness
    assert "target_value" in promoted[0].detail and st.history[-1]["promoted"][0]["grade"] == promoted[0].fitness
    assert p.evaluate(st.best_construction).value == pytest.approx(st.best_value)
    text = prompt.build(p, kids[0], [], best_value=kids[0].fitness,
                        objective=grading.objective(loop.bench, kids[0], seed_grade=st.seed_grade,
                                                    best_grade=kids[0].fitness))
    assert "graded mode" in text and "m100_perturbed" in text and "noise floor" in text
    rep = grading.report(st, loop.bench)
    assert rep["seed_grade"] == st.seed_grade and rep["beat_seed"] == len(kids) and rep["per_generation"]


@pytest.mark.parametrize("arm", ["control", "mutation"])
def test_controls_are_graded_identically(arm):
    p = get("6.6")
    prop = ControlProposer(CLIMB_66) if arm == "control" else MutationProposer(CLIMB_66, seed=3)
    loop = graded_loop(p, prop, seed_programs=(CLIMB_66,))
    st = loop.run(log=lambda *_: None)
    names = [c.name for c in loop.bench.cases]
    kids = [q for q in st.programs if q.patch in ("full", "diff")]
    assert len(kids) == 4
    for q in kids:
        assert [r["case"] for r in q.detail["cases"]] == names and "gain_over_seed" in q.detail
    if arm == "control":                                    # the seed again, same fixed seeds: the same grade
        assert all(q.fitness == pytest.approx(st.seed_grade) for q in kids)
        assert st.history[-1]["grade"]["beat_parent"] == 0
    assert "beat_parent_share" in st.history[-1]["grade"]


# ---------------------------------------------------------------------------------------------------- 6.60p
def test_policy_660_benchmark_composes_the_policy_for_each_n_and_keeps_the_tie_break_below_one_point():
    p = get("6.60p12")
    hooks = grading.hooks_for(p)
    cases = hooks.benchmark()
    assert [c.name for c in cases] == [f"n{n}s{k}" for n in (10, 11, 12) for k in (1, 2, 3)]
    assert all(c.start == {"construction": [], "max_steps": 800} for c in cases) and len({c.seed for c in cases}) == len(cases)
    seed = p.seed_program()
    for c in cases:
        n = int(c.name[1:3])
        if c.instance is None:                              # n = 12 is 6.60p12's own instance: the record track
            assert n == p.n and c.adapt is None
            continue
        src = c.adapt(seed)
        assert c.instance.n == n and c.instance.check_program(src) is None
        assert p.program_view(src) == p.program_view(seed)
    rows = [{"case": c.name, "valid": True, "value": 20.0, "budget_s": 20.0,
             "detail": {"best_at_move": 0, "max_steps": 800, "best_at_s": 19.0}} for c in cases]
    top = hooks.grade(rows)
    assert 180 < top < 181                                  # nine perfect tie-breaks are still under one point
    rows[0]["detail"]["best_at_s"] = 0.0                    # under a step budget the tie-break ignores wall time
    assert hooks.grade(rows) == top
    rows[0]["detail"]["best_at_move"] = 700                 # ... and reads the step clock
    assert 180 < hooks.grade(rows) < top
    old = [{"case": c.name, "valid": True, "value": 20.0, "budget_s": 6.0, "detail": {"best_at_s": 0.0}} for c in cases]
    assert hooks.grade(old) == pytest.approx(top)           # a result without a step budget: the time tie-break
    old[0]["detail"]["best_at_s"] = 5.5
    assert 180 < hooks.grade(old) < top
    rows[0]["valid"] = False
    assert hooks.grade(rows) < 161
    assert hooks.promote_start([[1, 2, 3]]) == []           # promotion on the target instance runs from scratch
    p11 = grading.hooks_for(get("6.60p11")).benchmark()
    assert [c.instance is None for c in p11] == [n == 11 for n in (10, 11, 12) for _ in range(3)]


def test_policy_660_cases_run_a_fixed_step_budget_leave_headroom_and_the_noise_floor_is_the_seed_spread():
    """The 18 Dec pilot: on n = 8..11 at 15 s every control child graded within 0.02 of the seed, under the 0.5 floor;
    then a 14B child graded +1.95 inside a busy run and +0.04 re-graded on the same seeds (6 s wall-clock cases). The
    cases now run 800 policy steps each (wall time only a safety cap), sit below every record (the tabu seed finds 26-27
    / 29 / 31-32 against 28 / 31 / 33) and the floor is the tabu seed's seed-to-seed sd over five seed sets (1.23)."""
    p = get("6.60p12")
    bench = grading.Benchmark(p)
    assert bench.noise == 1.2 and len(bench.cases) == 9
    assert {c.budget_s for c in bench.cases} == {20.0}       # the safety cap: ~3x the slowest seed case (5.8 s)
    assert {c.start["max_steps"] for c in bench.cases} == {800}
    seed_sizes = {10: 27, 11: 29, 12: 32}                   # the tabu seed's best per size in the calibration
    for c in bench.cases:
        inst = c.instance or p
        assert inst.best_known > seed_sizes[inst.n]          # every case can still be improved on
    over = grading.Benchmark(p, budget_s=30)                 # --grade-budget-s moves the cap, never the step budget
    assert {c.budget_s for c in over.cases} == {30.0} and {c.start["max_steps"] for c in over.cases} == {800}


class SlowInlineRunner(InlineRunner):
    """InlineRunner whose program sleeps before every policy call: the same program on a machine several times slower."""

    def __init__(self, pause):
        super().__init__()
        self.pause = pause

    def call(self, src, entry, args, budget_s):
        ns = {"__name__": "__slow__"}
        exec(compile(src, "<program>", "exec"), ns)
        fast, pause = ns["propose_move"], self.pause

        def slow(state, rng):
            time.sleep(pause)
            return fast(state, rng)

        ns["propose_move"] = slow
        try:
            return RunResult(True, ns[entry](*args), "", 0.01)
        except Exception as e:                       # noqa: BLE001
            return RunResult(False, None, f"{type(e).__name__}: {e}", 0.01)


class SmallPolicyBenchmark(grading.PolicyBenchmark660):
    SIZES = (6, 7)
    REPEATS = 2
    MAX_STEPS = 70


def test_policy_660_grades_are_identical_whatever_the_speed_and_on_repeat(monkeypatch):
    """The step budget makes a grade a function of (program, seeds) only: graded twice, and once several times slower,
    the same program gets the identical grade (the real benchmark's check, on a small grid for speed)."""
    monkeypatch.setattr(grading, "ADAPTERS", [(grading._is_policy660, SmallPolicyBenchmark)])
    p = NoFiveSpherePolicy660(7)
    bench = grading.Benchmark(p)
    assert [c.instance is None for c in bench.cases] == [False, False, True, True]   # both paths: adapted and target
    grades = []
    for runner in (InlineRunner(), InlineRunner(), SlowInlineRunner(0.01)):
        g = grading.Grader(p, bench, runner=runner, smoke_s=0.5)(p.seed_program(), workers=2)
        assert g.score.valid and all(r["detail"]["max_steps"] == 70 and r["detail"]["moves"] == 70
                                     and r["detail"]["time_capped"] == 0 for r in g.cases)
        grades.append((g.score.value, [(r["value"], r["detail"]["best_at_move"]) for r in g.cases],
                       [r["detail"]["moves_per_s"] for r in g.cases]))
    assert grades[0][:2] == grades[1][:2] == grades[2][:2]
    assert sum(grades[0][2]) > 1.3 * sum(grades[2][2])      # the slow run really was slower (robust on a busy CI machine)


# ---------------------------------------------------------------------------------------------------- behavioural check
def _policy_loop(p, answers, **kw):
    seed = p.seed_program("tabu_stuck800")
    cfg = LoopConfig(islands=1, children_per_island=len(answers), generations=1, workers=2, reflect_every=0,
                     reset_every=0, novelty=0.995, seed_programs=(seed,), budget_s=0.5, smoke_s=0.3, **kw)
    return Loop(p, ScriptedProposer(answers), cfg, evaluator=Evaluator(p, runner=InlineRunner(), budget_s=0.5,
                                                                       smoke_s=0.3)), seed


def test_graded_mode_grades_one_line_constant_changes_and_labels_a_behavioural_twin(monkeypatch):
    """19 Dec 2026 (results/failure_decomp): the text near-duplicate filter discarded all five correct one-line fixes of
    the 6.60p seed (STUCK 800 -> 120, similarity 0.998). Graded mode grades such a change instead, still refuses an exact
    copy, and labels a child whose grade equals its parent's bit for bit (here STUCK 800 -> 120 under a 70-step budget:
    the ruin fires in neither, so the change is dead code) as behaviourally identical, never as beating it."""
    monkeypatch.setattr(grading, "ADAPTERS", [(grading._is_policy660, SmallPolicyBenchmark)])
    p = NoFiveSpherePolicy660(7)
    view = p.program_view(p.seed_program("tabu_stuck800"))
    dead, live = view.replace("STUCK = 800", "STUCK = 120"), view.replace("SAMPLE = 12", "SAMPLE = 2")
    assert dead != view and live != view
    loop, seed = _policy_loop(p, [dead, live, view], fitness="graded")
    assert loop.novelty is None                                              # no text filter in graded mode
    st = loop.run(log=lambda *_: None)
    par = st.programs[0]
    kids = [q for q in st.programs if q.patch in ("full", "diff")]
    k_dead, k_live, k_copy = kids
    from medha.discovery.novelty import NoveltyFilter
    text = NoveltyFilter(0.995, view=p.program_view)
    assert text.check([par], [k_dead]) and text.check([par], [k_live])     # value mode's filter would drop both
    for k in (k_dead, k_live):
        assert k.valid and not k.reason and k.detail["cases"] and k.fitness == k.detail["grade"]
    assert k_copy.reason == "unchanged copy of the parent" and not k_copy.valid   # exact repeats are still refused
    assert k_dead.fitness == par.fitness and k_dead.detail["behaviour"] == grading.IDENTICAL
    assert grading.identical_to_parent(k_dead) and not grading.beat_parent(st, k_dead, -1.0)   # even below the floor
    assert k_live.fitness != par.fitness and "behaviour" not in k_live.detail
    row = st.history[-1]["grade"]
    assert row["identical_to_parent"] == 1 and grading.report(st, loop.bench)["identical_to_parent"] == 1
    from medha.discovery.loop import tried_lines
    assert any(grading.IDENTICAL in line and "no effect" in line for line in tried_lines(st, par, loop.bench.noise))


def test_value_mode_keeps_the_text_near_duplicate_filter():
    p = NoFiveSpherePolicy660(7)
    view = p.program_view(p.seed_program("tabu_stuck800"))
    loop, seed = _policy_loop(p, [view.replace("STUCK = 800", "STUCK = 120")])
    assert loop.novelty is not None
    st = loop.run(log=lambda *_: None)
    (kid,) = [q for q in st.programs if q.patch in ("full", "diff")]
    assert kid.reason.startswith("near-duplicate") and not kid.valid and kid.stage == ""   # never evaluated
    assert "behaviour" not in kid.detail and all("grade" not in h for h in st.history)
