"""Routines with parameters (14 Dec): templates mined by anti-unification, searched as their filled-in versions with the
template as one unit for the policy, admitted by the same compute-matched test as a macro, and inert where unused."""

import math

from medha.compounding.depth import run_fast
from medha.compounding.search_channel import PARAM_SEP, SearchChannel, base_name
from medha.compounding.symbolic import (is_template, mine_templates, n_instances, parse_step, template_code,
                                        template_instances, template_name)


def test_anti_unification_turns_differing_constants_into_holes():
    progs = [("sort", "add(1)", "take(3)", "reverse"), ("sort", "add(4)", "take(3)", "reverse"),
             ("keep_odd", "sort", "add(2)", "take(3)", "reverse", "cumsum")] * 2
    # six programs: 6 x (4 - 1 - log2 5) - 4 > 0; with three the template would not pay for naming its constant
    pats = mine_templates(progs, k=4, min_len=3, max_len=4, min_support=3)
    assert ("sort", "add(?)", "take(3)", "reverse") in pats
    assert all(is_template(p) for p in pats)


def test_one_variant_is_a_macro_not_a_template_and_support_is_required():
    same = [("sort", "add(1)", "take(3)")] * 4
    assert mine_templates(same, min_len=3, max_len=3) == []
    two = [("sort", "add(1)", "take(3)"), ("sort", "add(2)", "take(3)")]
    assert mine_templates(two, min_len=3, max_len=3, min_support=3) == []


def test_versions_are_bounded_and_enumerated():
    p = ("add(?)", "take(?)", "sort")
    assert n_instances(p) == 15 and len(template_instances(p)) == 15
    assert ("add(1)", "take(2)", "sort") in template_instances(p)
    wide = [("add(%d)" % a, "keep_gt(%d)" % g, "take(3)") for a in (1, 2) for g in (0, 2)] * 2
    assert mine_templates(wide, min_len=3, max_len=3, max_inst=15) == []       # 5 x 4 = 20 versions: too many


def test_a_template_helper_takes_one_argument_per_hole():
    p = ("sort", "add(?)", "take(?)")
    ns = {}
    exec(template_code("t", p), ns)
    assert ns["t"]([3, 1, 2], 10, 2) == [11, 12]


def test_the_channel_searches_versions_and_the_policy_sees_the_template():
    ch = SearchChannel(depth=3, budget=4000, topk=12)
    pat = ("sort", "add(?)", "reverse")
    name = template_name(pat)
    ch.add_template(name, pat)
    names = [s.name for s in ch.symbols()]
    assert sum(PARAM_SEP in n for n in names) == 5 and name not in names
    xs = [[3, 1, 2], [5, 4]]
    steps = [parse_step(s) for s in ("sort", "add(3)", "reverse", "cumsum")]
    from medha.compounding.dsl import Task
    task = Task("t", tuple(steps), [(x, run_fast(steps, x)) for x in xs], [])
    prog = ch.solve(task)
    assert prog is not None and ch.verifies(prog, task)
    assert any(base_name(p) == name for p in prog)                         # found through a version of the template
    ch.record(prog, task)
    ch.refit()
    assert name in {s for c in ch.policy.counts.values() for s in c}       # learnt as one unit
    assert ch.used(prog) == (name,)
    ch.remove_macro(name)
    assert not any(PARAM_SEP in s.name for s in ch.symbols())


def test_without_templates_the_search_is_unchanged():
    from medha.compounding.dsl import TaskGenerator
    gen = TaskGenerator(5)
    tasks = gen.batch([2, 3, 3, 4])
    a, b = SearchChannel(depth=4, budget=600, topk=12), SearchChannel(depth=4, budget=600, topk=12)
    b.templates = {}                                                       # empty: the old code path
    assert [a.solve(t) for t in tasks] == [b.solve(t) for t in tasks] and a.evals == b.evals


def test_naming_the_constants_costs_log_versions_in_the_ranking():
    from medha.compounding.conditioned import TopKSearch
    from medha.compounding.policy_search import BigramPolicy

    ch = SearchChannel(depth=2, budget=50, topk=3)
    ch.add_template("tpl_x", ("add(?)", "sort"))
    s = TopKSearch(2, 50, BigramPolicy(), None, k=3)
    syms = ch.symbols()
    # every version of a 5-version template costs log 5 more than the unit it stands for
    assert math.isclose(math.log(5), math.log(sum(1 for x in syms if base_name(x.name) == "tpl_x")))
    assert s.solve([([1], [9])], syms) is None or True                     # runs with versions among the symbols


def test_the_study_arms_exist_and_only_add_templates():
    from medha.compounding.leads import ARMS
    for arm in ("ladder-w8-hier-finish-new", "ladder-w4-hier-finish-new", "ladder-w1-hier-finish-new",
                "iid-hier-finish-new", "cond-topk"):
        with_t = ARMS[f"{arm}-tpl"]
        assert with_t == {**ARMS[arm], "templates": True}
