"""symbolic.mine_compositions: candidate macros a + b of two the library has, tried (prefix-closed) on the tasks the search failed on."""
import dataclasses

from medha.compounding.depth import run_fast
from medha.compounding.leads import ARMS, lead_config
from medha.compounding.loop import Config
from medha.compounding.symbolic import mine_compositions, parse_step

INPUTS = ([3, 1, 2, 2], [5, 0, 9, 4], [7, 7, 1, 4, 8], [2, 4, 4, 6, 1, 0])
A = ("sort", "square")
B = ("add(1)", "mul(2)", "dedupe")
C = ("reverse", "take(3)")


def _orphan(steps, inputs=INPUTS):
    return [(list(x), run_fast([parse_step(s) for s in steps], list(x))) for x in inputs]


def test_a_composition_that_explains_several_failures_is_proposed_and_costed():
    orphans = [_orphan(A + B), _orphan(A + B[:2]), _orphan(A + B, INPUTS[::-1])]       # two whole, one cut after b's 2nd step
    chunks, evals = mine_compositions(orphans, [("a", A)], [("a", A), ("b", B), ("c", C)])
    assert chunks == [A + B]
    assert evals == len(orphans) * 1 + len(orphans) * 1 * 3                              # a per orphan, then a + each b per orphan


def test_it_needs_min_hits_and_never_proposes_what_the_library_has():
    orphans = [_orphan(A + B)]
    assert mine_compositions(orphans, [("a", A)], [("b", B)], min_hits=2)[0] == []
    assert mine_compositions(orphans, [("a", A)], [("b", B)], min_hits=1)[0] == [A + B]
    assert mine_compositions(orphans, [("a", A)], [("b", B)], min_hits=1, known=[A + B])[0] == []


def test_a_task_that_a_alone_explains_is_not_a_hit_for_a_composition():
    orphans = [_orphan(A), _orphan(A, INPUTS[::-1])]
    assert mine_compositions(orphans, [("a", A)], [("b", B), ("c", C)], min_hits=1)[0] == []


def test_a_parent_that_fails_on_an_input_does_not_apply_and_does_not_stop_the_others():
    orphans = [_orphan(C + B), _orphan(C + B, INPUTS[::-1])]
    chunks, _ = mine_compositions(orphans, [("sq", ("square",) * 40), ("c", C)], [("b", B)])    # 40 squares: past the bound
    assert chunks == [C + B]


def test_it_is_off_unless_asked_and_the_arms_differ_from_cond_topk_only_there():
    assert Config().compose_mining is False
    base = lead_config("cond-topk", 40)
    diff = lambda arm: {f.name for f in dataclasses.fields(base)   # noqa: E731
                        if getattr(lead_config(arm, 40), f.name) != getattr(base, f.name)}
    assert diff("cond-topk-compose") == {"compose_mining"}
    assert diff("cond-topk-prefix-compose") == {"compose_mining", "search_prefix"}
    assert "compose_mining" not in ARMS["cond-topk"]


def test_oracle_propose_is_off_by_default_and_only_its_arm_turns_it_on():
    assert Config().oracle_propose == 0
    base = lead_config("cond-topk-prefix", 40)
    diff = {f.name for f in dataclasses.fields(base)
            if getattr(lead_config("cond-topk-prefix-oracle-propose", 40), f.name) != getattr(base, f.name)}
    assert diff == {"oracle_propose"}
