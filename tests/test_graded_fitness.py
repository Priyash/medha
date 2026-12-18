"""Program grading (medha/discovery/grading.py, LoopConfig(fitness="graded")): a program is scored as a search method on a
fixed benchmark, so a method that only helps away from the optimum is no longer tied with a do-nothing program.

The programs run in-process here (InlineRunner) so the tests are fast and deterministic; the sandboxed ProgramRunner is the
same interface."""

import math

import numpy as np
import pytest

from medha.core.runner import RunResult
from medha.discovery import grading, prompt
from medha.discovery.evaluate import Evaluator
from medha.discovery.loop import IDENTITY, Loop, LoopConfig
from medha.discovery.problems import get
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
        assert all(np.array_equal(np.asarray(x.start if isinstance(x.start, list) else x.start["heights"]),
                                  np.asarray(y.start if isinstance(y.start, list) else y.start["heights"]))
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
    assert all(c.start == [] for c in cases) and len({c.seed for c in cases}) == len(cases)
    seed = p.seed_program()
    for c in cases:
        n = int(c.name[1:3])
        if c.instance is None:                              # n = 12 is 6.60p12's own instance: the record track
            assert n == p.n and c.adapt is None
            continue
        src = c.adapt(seed)
        assert c.instance.n == n and c.instance.check_program(src) is None
        assert p.program_view(src) == p.program_view(seed)
    rows = [{"case": c.name, "valid": True, "value": 20.0, "budget_s": 6.0, "detail": {"best_at_s": 0.0}}
            for c in cases]
    top = hooks.grade(rows)
    assert 180 < top < 181                                  # nine perfect tie-breaks are still under one point
    rows[0]["detail"]["best_at_s"] = 5.5
    assert 180 < hooks.grade(rows) < top
    rows[0]["valid"] = False
    assert hooks.grade(rows) < 161
    assert hooks.promote_start([[1, 2, 3]]) == []           # promotion on the target instance runs from scratch
    p11 = grading.hooks_for(get("6.60p11")).benchmark()
    assert [c.instance is None for c in p11] == [n == 11 for n in (10, 11, 12) for _ in range(3)]


def test_policy_660_cases_leave_headroom_and_the_noise_floor_is_one_point_of_size():
    """The 18 Dec pilot: on n = 8..11 at 15 s every control child graded within 0.02 of the seed, under the 0.5 floor.
    The recalibrated cases (n = 10..12, 6 s, 3 seeds each) sit below every record (the tabu seed finds 26-27 / 28-29 /
    31-32 against 28 / 31 / 33) and the floor is the measured seed-to-seed spread (one point of size)."""
    p = get("6.60p12")
    bench = grading.Benchmark(p)
    assert bench.noise == 1.0 and {c.budget_s for c in bench.cases} == {6.0} and len(bench.cases) == 9
    seed_sizes = {10: 27, 11: 29, 12: 32}                   # the tabu seed's best per size in the calibration
    for c in bench.cases:
        inst = c.instance or p
        assert inst.best_known > seed_sizes[inst.n]          # every case can still be improved on
    assert sum(c.budget_s for c in bench.cases) <= 4 * 15.0  # no dearer than the old benchmark
