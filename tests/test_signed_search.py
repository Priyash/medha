"""Search-program mode for 6.4(b) (problems/signed_search.py, seeds/signed_search_engine.py, problems/signed_search_control.py):
the frame and its refusals, the engine's units budget, determinism and time cap, the graded hooks and the record track, the
prompt, and both no-model controls."""

from __future__ import annotations

import math

import numpy as np
import pytest

from medha.discovery import prompt as prompts
from medha.discovery.grading import Benchmark, supports_grading
from medha.discovery.problems import get
from medha.discovery.problems import signed_search as ss
from medha.discovery.propose import MutationProposer, tunable_constants
from medha.discovery.state import Program

P = get("6.4bp")
RNG = np.random.default_rng(0)
START_H = list(1.0 + 0.3 * RNG.standard_normal(120))          # a small, cheap start (not a case)


def run(block: str, units: float = 400, seed: int = 1, start=None, budget_s: float = 60.0):
    return ss.run_inline(P, block, {"heights": start or START_H, "units": units}, seed=seed, budget_s=budget_s)


def test_registered_with_the_grading_hooks_and_the_real_record():
    assert supports_grading(P) and P.direction == "min"
    assert P.best_known == get("6.4b").best_known == 1.44881                    # the live Einstein Arena leaderboard
    assert get("6.4a").best_known == 1.451299567136525 > P.best_known            # an (a) certificate also bounds (b)
    assert [c.name for c in P.benchmark()] == ["hyb14b_s1", "llm32b_s12", "ctrl_s11"]
    cases = P.cases()
    assert {c["role"] for c in cases} == {"graded", "held-out"} and len(cases) == 5
    for c in cases:                      # every case is a converged optimum: a polish gains (almost) nothing
        assert len(c["heights"]) == 600 and 1.454 < c["value"] < 1.464
    assert Benchmark(P).noise == P.grade_noise > 0


def test_the_seed_passes_and_only_its_block_constants_are_tunable():
    code = P.seed_program()
    assert P.check_program(code) is None
    assert set(tunable_constants(code)) == {"KICK", "CBETA", "STAGES", "ITERS"}
    mut = MutationProposer(code, seed=3)
    for _ in range(20):
        child, changed = mut.mutate()
        assert changed and P.check_program(child) is None


@pytest.mark.parametrize("block, why", [
    ("def strategy(eng, rng):\n    try:\n        eng.polish(eng.start)\n    except:\n        pass\n", "budget stop"),
    ("def strategy(eng, rng):\n    try:\n        eng.polish(eng.start)\n    except BaseException:\n        pass\n",
     "budget stop"),
    ("def strategy(eng, rng):\n    eng._used = 0\n", "private attribute"),
    ("def strategy(eng, rng):\n    Engine(eng.start, 1e9, 1e18).polish(eng.start)\n", "Engine"),
    ("def strategy(eng, rng):\n    search({}, 1, 1)\n", "search"),
    ("import os\n\n\ndef strategy(eng, rng):\n    pass\n", "import only numpy"),
    ("def helper(eng):\n    pass\n", "strategy()"),
    ("def strategy(eng, rng):\n    undefined_thing(eng)\n", "never defines"),
])
def test_check_program_refuses(block, why):
    msg = P.check_program(P.compose(block))
    assert msg and why in msg and "family" not in msg


def test_check_program_refuses_a_changed_engine_and_long_blocks():
    code = P.seed_program().replace("unit_n = 600", "unit_n = 6000")
    assert "fixed part differs" in P.check_program(code)
    long_block = "def strategy(eng, rng):\n" + "    x = 1\n" * (ss.MAX_BLOCK_LINES + 1)
    assert "longer than" in P.check_program(P.compose(long_block))


def test_the_budget_ends_an_endless_strategy_and_is_counted_in_units():
    res = run(ss.SEED_VARIANTS["kick"], units=600)
    st = res["stats"]
    assert st["units_budget"] == 600 and 600 <= st["units"] < 600 + 2 * 120 / 600 + 1e-9
    assert not st["time_capped"] and "error" not in st and st["polishes"] >= 1
    assert P.evaluate(res).valid and st["value"] <= st["start_value"]
    assert math.isclose(P.evaluate(res).value, st["value"], rel_tol=1e-12)


def test_the_engine_is_deterministic_per_seed():
    one = lambda seed: run(ss.SEED_VARIANTS["kick"], units=4000, seed=seed)   # noqa: E731  (past the first polish)
    a, b, c = one(4), one(4), one(5)
    assert a["construction"] == b["construction"] and a["stats"]["units"] == b["stats"]["units"]
    assert a["construction"] != c["construction"]


def test_cost_scales_with_n_and_the_time_cap_is_a_safety_net():
    block = "def strategy(eng, rng):\n    x = eng.resample(eng.start, 4 * eng.n)\n    while True:\n        eng.score(x)\n"
    st = run(block, units=10)["stats"]
    assert 250 <= st["scores"] <= 251                                       # 480 heights: 0.04 units a score
    slow = "def strategy(eng, rng):\n    while True:\n        eng.polish(eng.start)\n"
    st = run(slow, units=1e12, budget_s=0.5)["stats"]
    assert st["time_capped"] and st["seconds"] < 5


def test_a_crashing_strategy_keeps_its_best_and_says_why():
    block = "def strategy(eng, rng):\n    eng.polish(eng.start, iters=20)\n    raise ValueError('boom')\n"
    res = run(block, units=1e6)
    assert res["stats"]["error"] == "ValueError: boom" and res["stats"]["value"] < res["stats"]["start_value"]
    s = P.evaluate(res)
    assert s.valid and s.detail["strategy_error"] == "ValueError: boom"
    assert "raised ValueError: boom" in P.diagnostics(res)


def test_grade_counts_a_failed_case_as_its_start():
    names = [c.name for c in P.benchmark()]
    starts = {c["name"]: c["value"] for c in P.cases()}
    results = [{"case": names[0], "valid": True, "value": 1.45}, {"case": names[1], "valid": False, "value": math.nan},
               {"case": names[2], "valid": True, "value": 1.46}]
    assert math.isclose(P.grade(results), -(1.45 + starts[names[1]] + 1.46) / 3)


def test_promotions_start_from_the_record_base_unless_the_run_is_better():
    base = P.promote_start([1.0] * 50)                                      # a constant: worse than the base
    assert len(base["heights"]) == 2400 and base["units"] == ss.PROMOTE_UNITS
    assert P.base.evaluate(base["heights"]).value < 1.4540
    better = P.promote_start(base["heights"])
    assert better["heights"] == base["heights"]


def test_the_prompt_describes_the_engine_api_and_hides_the_frame():
    code = P.seed_program()
    hooks = P.editable_hooks(code)
    assert "strategy" in hooks and all(P.hook_for(h, code) in hooks for _, h, _ in P.search_directions)
    parent = Program(0, code, 0, None, 0, fitness=-1.4588, value=1.4588)
    text = prompts.build(P, parent, [], best_value=1.4588, substantive=True, tried=["x"], max_prompt_tokens=3800)
    assert "def strategy(eng, rng)" in text and "eng.polish(" in text and "eng.autoconv(" in text
    assert "EVOLVE-BLOCK" not in text and "class Engine" not in text and "1.4523" in text and "1.44881" in text
    assert "strategy(eng, rng)" in P.answer_instruction(120.0, False)


def test_the_random_strategy_control_is_valid_and_runs():
    ctl = P.control_proposer("random", seed=7)
    props = ctl.propose(["p"] * 40)
    assert all(pr.model == "strategy-control-random" and pr.text.startswith("IDEA: random strategy") for pr in props)
    blocks = [pr.text.split("```python\n", 1)[1].rsplit("```", 1)[0] for pr in props]
    assert all(P.check_program(P.compose(b)) is None for b in blocks)
    assert len(set(blocks)) > 30
    for b in blocks[:3]:
        st = run(b, units=300)["stats"]
        assert "error" not in st and st["units"] >= 300
    again = [pr.text for pr in P.control_proposer("random", seed=7).propose(["p"] * 40)]
    assert again == [pr.text for pr in props]
    with pytest.raises(ValueError):
        P.control_proposer("parent-mix")
