"""Finishing a routine with one step (13 Dec; research/UNBOUNDED.md section 13 and the exploratory arms in leads.py).

A task one step past a routine (a macro) used to cost, in a library of n macros, about n squared evaluations: the macro's child waits
behind every cheaper node. `search_finish` tries the child of every macro against every primitive, and charges for it."""

import random
from dataclasses import asdict

import pytest

from medha.compounding.dsl import Task
from medha.compounding.leads import ARMS, lead_config
from medha.compounding.search_channel import SearchChannel
from medha.compounding.symbolic import macro_name
from medha.compounding.dsl import run_steps
from medha.compounding.symbolic import parse_step

OPS = ["add(1)", "add(2)", "mul(2)", "reverse", "sort", "dedupe", "cumsum", "keep_odd", "keep_gt(2)", "square", "drop(1)", "take(4)"]


def _task(steps, seed=0):
    rng = random.Random(seed)
    sts = [parse_step(s) for s in steps]
    ex = []
    while len(ex) < 4:
        xs = [rng.randrange(1, 9) for _ in range(rng.randrange(5, 9))]
        ys = run_steps(sts, xs)
        if ys:
            ex.append((xs, ys))
    return Task("t", tuple(sts), ex, [])


def _channel(finish, n_macros=30, seed=1):
    ch = SearchChannel(4, 600, 30, conditioned=True, topk=12, finish=finish, seed=0)
    rng = random.Random(seed)
    target = ("add(1)", "mul(2)", "sort", "add(3)")
    for chunk in {tuple(rng.choice(OPS) for _ in range(3)) for _ in range(n_macros)} | {target}:
        ch.add_macro(macro_name(chunk), chunk)
    return ch, macro_name(target)


def test_the_finishing_step_is_found_at_the_root_and_costs_about_seven_evaluations_a_macro():
    ch, target = _channel(finish=True)
    n = len(ch.macros)
    prog = ch.solve(_task(["add(1)", "mul(2)", "sort", "add(3)", "reverse"]))
    assert prog == (target, "reverse")
    assert ch.evals <= 7 * n + 23 + 10          # the root's applications, the finishing lump, a survivor or two
    assert ch.step_evals > 0


def test_without_it_the_same_task_costs_far_more_or_is_not_found():
    on, _ = _channel(finish=True)
    off, target = _channel(finish=False)
    task = _task(["add(1)", "mul(2)", "sort", "add(3)", "reverse"])
    assert on.solve(task) is not None
    found = off.solve(task)
    assert found is None or off.evals > 2 * on.evals


def test_the_finishing_step_is_charged_even_when_nothing_is_found():
    on, _ = _channel(finish=True)
    off, _ = _channel(finish=False)
    impossible = _task(["add(1)", "mul(2)", "sort", "add(3)", "reverse"])
    impossible.examples[0] = (impossible.examples[0][0], [999, 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5])   # no program makes this
    on.budget = off.budget = 2000
    assert on.solve(impossible) is None and off.solve(impossible) is None
    n = len(on.macros)
    assert on.evals >= off.evals - 1 or on.evals >= 6 * n   # the lump is on top of the applications, not instead of them


def test_it_only_exists_with_the_pruned_search_and_is_off_everywhere_it_was_not_asked_for():
    with pytest.raises(ValueError):
        SearchChannel(4, 600, 30, conditioned=True, topk=0, finish=True)
    on = [a for a in ARMS if lead_config(a, 4).search_finish]
    tpl = ["ladder-w8-hier-finish-new", "ladder-w8-hier-finish-new-tpl", "ladder-w4-hier-finish-new-tpl",
           "ladder-w1-hier-finish-new-tpl", "iid-hier-finish-new-tpl"]       # the template study (14 Dec, section 20)
    assert on == ["ladder-w1-hier-finish", "ladder-w1-hier-finish256", "ladder-w1-hier-finish-new", "ladder-w1-hier-finish-retire",
                  "iid-hier-finish-new", "ladder-w4-hier-finish-new", "ladder160-w1-hier-finish-new", *tpl]
    assert [a for a in ARMS if lead_config(a, 4).search_newest_first] == ["ladder-w1-hier-finish-new", "iid-hier-finish-new",
                                                                           "ladder-w4-hier-finish-new", "ladder160-w1-hier-finish-new",
                                                                           *tpl]
    with pytest.raises(ValueError):
        SearchChannel(4, 600, 30, conditioned=True, topk=0, newest_first=True)


def test_the_finishing_arms_are_the_audited_control_plus_the_one_switch():
    def diff(a, b):
        ca, cb = asdict(lead_config(a, 4)), asdict(lead_config(b, 4))
        return {k for k in ca if ca[k] != cb[k]}
    assert diff("ladder-w1-hier-finish", "ladder-w1-hier-audit") == {"search_finish"}
    assert diff("ladder-w1-hier-finish-retire", "ladder-w1-hier-retire") == {"search_finish"}
    assert diff("ladder-w1-hier-finish256", "ladder-w1-hier-finish") == {"library_max"}
    assert diff("ladder-w1-hier-finish-new", "ladder-w1-hier-finish256") == {"search_newest_first"}


def test_newest_first_tries_the_newest_macro_before_the_budget_runs_out():
    # a library so big that scanning it oldest first uses the whole budget; the target is the newest macro
    def channel(newest_first, n_macros=70):
        ch = SearchChannel(4, 600, 30, conditioned=True, topk=12, finish=True, newest_first=newest_first, seed=0)
        rng = random.Random(7)
        target = ("add(1)", "mul(2)", "sort", "add(3)")
        chunks = list({tuple(rng.choice(OPS) for _ in range(3)) for _ in range(n_macros)} - {target})
        for chunk in chunks + [target]:                      # the target is added last: the newest
            ch.add_macro(macro_name(chunk), chunk)
        return ch, macro_name(target)
    task = _task(["add(1)", "mul(2)", "sort", "add(3)", "reverse"])
    old, _ = channel(False)
    new, target = channel(True)
    assert new.solve(task) == (target, "reverse")
    assert new.evals < 120                                   # the root's applications of the 23 primitives, then the newest macro
    assert old.solve(task) is None or old.evals > 3 * new.evals


def test_the_confirm4_pairs_differ_in_exactly_the_settings_section_16_says():
    def diff(a, b):
        ca, cb = asdict(lead_config(a, 4)), asdict(lead_config(b, 4))
        return {k for k in ca if ca[k] != cb[k]}
    # the controls: the cap alone, in each world
    assert diff("ladder-w1-hier-audit256", "ladder-w1-hier-audit") == {"library_max"}
    assert diff("ladder-w4-hier-audit256", "ladder-w4-hier-audit") == {"library_max"}
    # the headline pair differs in the finishing step and the order it is scanned in, and nothing else; each one alone is a pair too
    assert diff("ladder-w1-hier-finish-new", "ladder-w1-hier-audit256") == {"search_finish", "search_newest_first"}
    assert diff("ladder-w1-hier-finish256", "ladder-w1-hier-audit256") == {"search_finish"}
    assert diff("ladder-w1-hier-finish-new", "ladder-w1-hier-finish256") == {"search_newest_first"}
    assert diff("ladder-w4-hier-finish-new", "ladder-w4-hier-audit256") == {"search_finish", "search_newest_first"}
    # the world is the only thing that changes in the other two
    assert diff("ladder-w4-hier-finish-new", "ladder-w1-hier-finish-new") == {"ladder_width"}
    assert diff("iid-hier-finish-new", "ladder-w1-hier-finish-new") == {"grammar"}
    # retirement against its control (confirm3's pair, repeated in confirm4)
    assert diff("ladder-w1-hier-retire", "ladder-w1-hier-audit") == {"retire_after"}
    # every confirm4 arm audits, and the cap of 256 is never below the library the pilots grew (93 macros)
    for a in ("ladder-w1-hier-finish-new", "ladder-w1-hier-audit256", "ladder-w1-hier-finish256", "ladder-w1-hier-audit",
              "ladder-w1-hier-retire", "ladder-w4-hier-finish-new", "ladder-w4-hier-audit256", "iid-hier-finish-new"):
        assert lead_config(a, 4).audit_every == 10


def test_the_longer_world_arm_is_the_finishing_arm_in_a_160_step_world():
    def diff(a, b):
        ca, cb = asdict(lead_config(a, 4)), asdict(lead_config(b, 4))
        return {k for k in ca if ca[k] != cb[k]}
    assert diff("ladder160-w1-hier-finish-new", "ladder-w1-hier-finish-new") == {"hier_max_steps", "ladder_len", "max_depth"}
