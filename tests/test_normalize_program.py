"""symbolic.normalize_program: a program rewritten to the canonical form its behaviour allows, window by window."""
import random

from medha.compounding.depth import run_fast, table
from medha.compounding.dsl import PRIMITIVES
from medha.compounding.symbolic import normalize_program, parse_step

T = table(4)         # the real loop uses the 5-step table; 4 keeps the test quick, the properties are the same
A = ("cumsum", "mul(3)", "cumsum", "mul(3)", "square", "add(3)", "mul(3)", "cumsum")
B = ("cumsum", "mul(3)", "mul(3)", "cumsum", "square", "add(3)", "mul(3)", "cumsum")     # the same function, another order
INPUTS = ([3, 1, 2, 2], [5, 0, 9, 4, 1], [7, 7, 1, 4, 8, 2], [2, 4, 4, 6, 1, 0], [], [1])


def _run(steps):
    return [run_fast([parse_step(s) for s in steps], list(x)) for x in INPUTS]


def _steps():
    return [f"{op}({k})" if k is not None else op for op, (ks, _) in sorted(PRIMITIVES.items()) for k in ks]


def test_two_orderings_of_one_function_get_one_form():
    assert _run(A) == _run(B) and A != B
    assert normalize_program(A, T) == normalize_program(B, T)


def test_it_keeps_the_behaviour_never_lengthens_and_is_idempotent_on_random_programs():
    rng, names = random.Random(0), _steps()
    for _ in range(150):
        p = tuple(rng.choice(names) for _ in range(rng.randint(2, 9)))
        n = normalize_program(p, T)
        assert len(n) <= len(p)
        assert normalize_program(n, T) == n
        try:
            before = _run(p)
        except Exception:      # noqa: BLE001 - a program past the size bound is not the point here
            continue
        assert _run(n) == before


def test_cancelling_steps_vanish_and_a_single_step_or_no_table_is_left_alone():
    assert normalize_program(("reverse", "reverse", "sort"), T) == ("sort",)
    assert normalize_program(("sort",), T) == ("sort",)
    assert normalize_program(A, None) == A


def test_the_flag_is_off_by_default_and_only_the_norm_arms_turn_it_on():
    import dataclasses

    from medha.compounding.leads import lead_config
    from medha.compounding.loop import Config
    assert Config().normalize_programs is False
    base = lead_config("cond-topk-prefix", 40)
    diff = {f.name for f in dataclasses.fields(base)
            if getattr(lead_config("cond-topk-prefix-norm", 40), f.name) != getattr(base, f.name)}
    assert diff == {"normalize_programs"}
