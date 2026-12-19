"""Problem binpack (problems/bin_packing.py, seeds/bin_packing_engine.py): the online simulator on hand cases, the L1
bound, best/first/worst fit against independent reference implementations, determinism of instances and gradings, the
scorer's independent checks, the frame's refusals, the random-heuristic control, and the loop on a small budget."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from medha.discovery import prompt as prompts
from medha.discovery.grading import Benchmark, Grader, supports_grading
from medha.discovery.loop import Loop, LoopConfig
from medha.discovery.problems import bin_packing as bp
from medha.discovery.problems import get
from medha.discovery.propose import ControlProposer
from medha.discovery.state import Program

PACK = bp._NS["pack"]
CAP = bp.CAPACITY


def best_fit_priority(item, bins_remaining, params):
    return -(bins_remaining - item).astype(float)


def reference_best_fit(items, capacity=CAP):
    """Textbook best fit in pure Python: the open bin with the least room that still fits (earliest on ties)."""
    rem, out = [], []
    for x in items:
        best = None
        for b, r in enumerate(rem):
            if r >= x and (best is None or r < rem[best]):
                best = b
        if best is None:
            rem.append(capacity)
            best = len(rem) - 1
        rem[best] -= x
        out.append(best)
    return out


def small(evals=6):
    return bp.BinPacking(evals=evals)


# ---------------------------------------------------------------------------------------------------- the simulator
def test_simulator_hand_cases():
    items = [50, 60, 40, 30, 20, 50]
    a, nb, rem = PACK(items, best_fit_priority, np.zeros(0))
    assert a == [0, 1, 1, 0, 0, 2] and nb == 3 and rem.tolist() == [0, 0, 50]       # 40 goes to the tight bin
    a, nb, _ = PACK(items, lambda i, b, p: np.zeros(len(b)), np.zeros(0))           # first fit: ties -> earliest
    assert a == [0, 1, 0, 1, 2, 2] and nb == 3
    a, nb, _ = PACK([100, 100, 1], best_fit_priority, np.zeros(0))                  # a full bin never takes more
    assert a == [0, 1, 2] and nb == 3
    a, _, _ = PACK([30, 30, 30, 10], lambda i, b, p: b.astype(float), np.zeros(0))  # worst fit
    assert a == [0, 0, 0, 0]
    # a priority sees only the open bins that fit, never an empty bin, and cannot change the simulator's state
    seen = []

    def spy(item, b, p):
        seen.append((item, b.tolist()))
        b[:] = 0
        return np.zeros(len(b))
    a, nb, _ = PACK([70, 50, 20], spy, np.zeros(0))
    assert seen == [(20, [30, 50])] and a == [0, 1, 0] and nb == 2
    # nan scores never win; a scalar score broadcasts
    a, _, _ = PACK([10, 10, 5], lambda i, b, p: np.where(b < 90, np.nan, 1.0), np.zeros(0))
    assert a == [0, 0, 0]
    assert PACK([10, 10], lambda i, b, p: 0.0, np.zeros(0))[0] == [0, 0]


def test_l1_bound_and_excess():
    assert bp.l1_bound([50, 50]) == 1 and bp.l1_bound([50, 51]) == 2 and bp.l1_bound([100] * 3) == 3
    assert bp.l1_bound([1]) == 1
    assert bp.excess([60, 60, 30], [0, 1, 0]) == 0                    # 2 bins, L1 = 2
    assert bp.excess([60, 60, 30], [0, 1, 2]) == 50                    # 3 bins: 50% over
    assert isinstance(bp.excess([60, 60, 30], [0, 1, 2]), type(bp.excess([1], [0])))   # exact (a Fraction)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_best_fit_matches_reference_implementations(seed):
    r = random.Random(seed)
    items = [min(CAP, max(1, int(45 * (-math.log(1 - r.random())) ** (1 / 3) + 0.5))) for _ in range(400)]
    ref = reference_best_fit(items)
    assert bp.any_fit(items, "best") == ref
    assert PACK(items, best_fit_priority, np.zeros(0))[0] == ref
    ns = {}                                                            # the seed heuristic at its defaults is best fit
    exec(bp.SEED + "\nimport numpy as np\n", ns)
    assert PACK(items, ns["priority"], np.array(ns["init_params"](None), dtype=float))[0] == ref
    for variant, rule in (("firstfit", "first"), ("worstfit", "worst")):
        ns = {"np": np}
        exec(bp.SEED_VARIANTS[variant], ns)
        assert PACK(items, ns["priority"], np.zeros(0))[0] == bp.any_fit(items, rule)


def test_instances_are_fixed_and_weibull():
    assert bp._NS["weibull_items"](2000, 12) == [38, 64, 39, 51, 52, 63, 30, 53, 43, 24, 50, 27]  # pinned stream
    ev = bp.eval_items(0)
    assert len(ev) == 5 and all(len(x) == 5000 for x in ev) and len(bp.train_items(0)) == 5
    assert sum(ev[0]) == 199797 and bp.l1_bound(ev[0]) == 1998
    allx = [x for inst in ev for x in inst]
    assert 1 <= min(allx) and max(allx) <= 100 and 39.5 < np.mean(allx) < 40.7      # Weibull(3, 45) mean 40.2
    assert bp.eval_items(0) != bp.eval_items(1) and bp.eval_items(0, bp.SEED_TEST) != bp.eval_items(0)
    assert bp.train_items(0)[0] != list(bp.eval_items(0)[0][:1000])


def test_baselines_match_the_recorded_numbers():
    got = bp.baselines()
    for name, row in bp.BASELINES.items():
        for k, v in row.items():
            assert got[name][k] == pytest.approx(v, abs=1e-4), (name, k)
    assert got["best fit"]["set0"] == bp.BinPacking.prior_best
    b = bp.BASELINES
    assert b["best fit"]["set0"] < b["first fit"]["set0"] < b["worst fit"]["set0"]


# ---------------------------------------------------------------------------------------------------- scoring
def test_evaluate_scores_exactly_and_checks_independently():
    p = small()
    base = p.baseline()
    s = p.evaluate(base)
    assert s.valid and s.value == pytest.approx(bp.BASELINES["first fit"]["set0"], abs=1e-4)
    items = bp.eval_items(0)
    bf = {"set": 0, "assignments": [bp.any_fit(it, "best") for it in items]}
    assert p.evaluate(bf).value == pytest.approx(bp.BASELINES["best fit"]["set0"], abs=1e-4)

    def broken(fn):
        a = [list(x) for x in bf["assignments"]]
        fn(a)
        return p.evaluate({"set": 0, "assignments": a})
    overflow = broken(lambda a: a[0].__setitem__(slice(0, 4), [0] * 4))     # sizes 38, 64, ...: 64 overflows bin 0
    assert not overflow.valid and "overflows" in overflow.reason
    skip = broken(lambda a: a[2].__setitem__(0, 5))
    assert not skip.valid and "next new one" in skip.reason
    short = broken(lambda a: a[1].pop())
    assert not short.valid and "one bin per item" in short.reason
    # offline cheating: a new bin opened while an open bin had room
    lazy = {"set": 0, "assignments": [list(range(5000))] + [x for x in bf["assignments"][1:]]}
    assert not p.evaluate(lazy).valid and "any-fit" in p.evaluate(lazy).reason
    assert not p.evaluate({"set": 0, "eval_base": 12345, "assignments": []}).valid
    assert not p.evaluate([1, 2, 3]).valid
    smoke = p.evaluate({**bf, "smoke": True})                    # checked, but never a result
    assert smoke.valid and smoke.value == bp.WORST and smoke.detail["smoke_excess"] == pytest.approx(4.1282, abs=1e-4)


def test_search_runs_fits_and_is_deterministic():
    p = small(evals=8)
    r1 = bp.run_inline(p, bp.SEED, {"set": 0, "evals": 8})
    r2 = bp.run_inline(p, bp.SEED, {"set": 0, "evals": 8})
    for r in (r1, r2):                                                   # (wall-clock stats aside)
        r["stats"].pop("seconds"), r["stats"].pop("first_eval_s")
    assert r1 == r2
    s = p.evaluate(r1)
    assert s.valid and s.detail["evals"] == 8 and s.detail["n_params"] == 2 and "fitted params" in p.diagnostics(r1)
    assert s.value == pytest.approx(bp.BASELINES["best fit"]["set0"], abs=1e-4)   # its fit keeps best fit on set 0
    smoke = bp.run_inline(p, bp.SEED, {"set": 0}, budget_s=2.0)                     # the evaluator's smoke check
    assert smoke["smoke"] and p.evaluate(smoke).value == bp.WORST
    test = bp.run_inline(p, bp.SEED, p.test_start(0) | {"evals": 2})
    assert p.evaluate(test).value == pytest.approx(bp.BASELINES["best fit"]["test0"], abs=1e-4)


# ---------------------------------------------------------------------------------------------------- the frame
def test_registered_and_seeds_pass_the_frame_check():
    p = get("binpack")
    assert isinstance(p, bp.BinPacking) and p.direction == "min" and supports_grading(p)
    for variant in bp.SEED_VARIANTS:
        code = p.seed_program(variant)
        assert p.check_program(code) is None, variant
        assert p.program_from_view(p.program_view(code)) == code
        assert bp.START not in p.program_view(code) and "def search(" not in p.program_view(code)
    assert set(p.editable_hooks(p.seed_program())) == {"priority", "init_params"}
    assert p.hook_for("grow", p.seed_program()) == "priority"


@pytest.mark.parametrize("edit, why", [
    (lambda c: c.replace("CAPACITY = 100\n", "CAPACITY = 101\n", 1), "engine part differs"),
    (lambda c: c.replace("        if fit_.size:", "        if False:", 1), "engine part differs"),
    (lambda c: c.replace("def init_params(rng):", "def init_param(rng):"), "no top-level init_params"),
    (lambda c: c.replace("    leftover = bins_remaining - item\n",
                         "    leftover = bins_remaining - item\n    q = pack([item], priority, params)\n", 1),
     "fixed part's pack"),
    (lambda c: c.replace(bp.END, "def pack(items, f, p):\n    return [0], 1, None\n" + bp.END), "redefines"),
    (lambda c: c.replace(bp.END, "SEED_EVAL = 7\n" + bp.END), "assigns the fixed part's name"),
    (lambda c: c.replace("    return [0.0, 0.0]", "    return list(np.random.rand(2))"), "np.random"),
    (lambda c: c.replace("def priority(", "import os\n\n\ndef priority(", 1), "import only numpy"),
    (lambda c: c.replace("    leftover = bins_remaining - item\n", "    leftover = magic(bins_remaining)\n", 1),
     "never defines"),
    (lambda c: c.replace("    leftover = bins_remaining - item\n",
                         "    leftover = bins_remaining.__class__\n", 1), "private attribute"),
    (lambda c: c.replace(bp.END, "\n".join(f"x{i} = {i}" for i in range(70)) + "\n" + bp.END), "longer than 60"),
    (lambda c: c + "print(1)\n", "after the heuristic block"),
])
def test_tampering_and_inadmissible_blocks_are_refused(edit, why):
    p = get("binpack")
    reason = p.check_program(edit(p.seed_program()))
    assert reason and why in reason, reason


def test_prompt_shows_only_the_heuristic():
    p = get("binpack")
    par = Program(0, p.seed_program(), 0, None, 0, value=-4.16, fitness=-4.16)
    text = prompts.build(p, par, [], best_value=-4.16, budget_s=30.0, substantive=True)
    assert "def priority(" in text and "def search(" not in text and "def pack(" not in text
    assert "priority(item, bins_remaining, params)" in text and "4.128" in text and "IDEA:" in text
    code, patch, why = prompts.extract("```python\n" + bp.FIRST_FIT + "```", p.program_view(par.code), entry="priority")
    assert code is not None and p.check_program(p.program_from_view(code)) is None


# ---------------------------------------------------------------------------------------------------- graded mode
def test_graded_benchmark_is_deterministic():
    p = small(evals=4)
    bench = Benchmark(p)
    assert [c.name for c in bench.cases] == ["set0", "set1"] and bench.noise == pytest.approx(0.02)
    g = Grader(p, bench)
    a, b = g.grade_all([p.seed_program(), p.seed_program("firstfit")], workers=2)
    assert a.score.valid and b.score.valid
    assert a.score.value == pytest.approx(-(bp.BASELINES["best fit"]["set0"] + bp.BASELINES["best fit"]["set1"]) / 2,
                                          abs=1e-3)
    assert b.score.value == pytest.approx(-(bp.BASELINES["first fit"]["set0"] + bp.BASELINES["first fit"]["set1"]) / 2,
                                          abs=1e-4)
    assert g(p.seed_program()).score.value == a.score.value                         # bit-identical regrading
    broken = p.compose(bp.SEED.replace("    return score", "    return score[:1]"))
    bad = g(broken)
    assert not bad.score.valid                                                      # invalid on every case
    assert p.grade([{"valid": False, "value": math.nan}, {"valid": True, "value": 4.0}]) == -(bp.WORST + 4.0) / 2


# ---------------------------------------------------------------------------------------------------- the control
def test_random_heuristic_control_proposes_admissible_programs_that_run():
    p = small(evals=3)
    prop = p.control_proposer("random", seed=3)
    seed_prog = Program(0, p.seed_program(), 0, None, 0, value=-4.1, fitness=-4.1, detail={"n_params": 2})
    prop.set_context([seed_prog] * 6, [seed_prog])
    answers = prop.propose(["x"] * 6)
    assert len(answers) == 6 and all(a.model == "heuristic-control-random" for a in answers)
    blocks = []
    for a in answers:
        code, _, _ = prompts.extract(a.text, p.program_view(seed_prog.code), entry="priority")
        assert code is not None and p.check_program(p.program_from_view(code)) is None
        blocks.append(code)
    assert len(set(blocks)) == 6
    r = bp.run_inline(p, blocks[0], {"set": 0, "evals": 3})
    assert p.evaluate(r).valid
    again = p.control_proposer("random", seed=3)
    again.set_context([seed_prog] * 6, [seed_prog])
    assert [x.text for x in again.propose(["x"] * 6)] == [a.text for a in answers]   # deterministic per seed
    mix = p.control_proposer("parent-mix", seed=1)
    other = Program(1, p.seed_program("firstfit"), 0, None, 0, value=-4.4, fitness=-4.4)
    mix.set_context([seed_prog], [seed_prog, other])
    text = mix.propose(["x"])[0].text
    code, _, _ = prompts.extract(text, p.program_view(seed_prog.code), entry="priority")
    assert "parent-mix" in text and p.check_program(p.program_from_view(code)) is None
    assert p.evaluate(bp.run_inline(p, code, {"set": 0, "evals": 2})).valid


def test_graded_loop_with_the_seed_control():
    p = small(evals=2)
    cfg = LoopConfig(islands=1, children_per_island=1, generations=1, budget_s=20.0, workers=2, fitness="graded",
                     seed_programs=(p.seed_program(),))
    loop = Loop(p, ControlProposer(p.seed_program()), cfg)
    st = loop.run()
    assert st.generation == 1 and st.seed_grade == pytest.approx(-4.1628, abs=1e-3)
    assert st.best_value == pytest.approx(bp.BASELINES["best fit"]["set0"], abs=1e-4)
