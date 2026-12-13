"""Prefix-closed search (conditioned.TopKSearch with prefix=True): applying a macro also tests every prefix of it against the goal.

A task is cut at its depth, so most end part-way through a routine. The states of a macro's steps are computed anyway; the
only addition is an equality test per state, so the evaluation count is the same."""
import dataclasses

from medha.compounding.conditioned import PREFIX_SEP, TopKSearch
from medha.compounding.depth import run_fast
from medha.compounding.dsl import Step
from medha.compounding.leads import ARMS, lead_config
from medha.compounding.loop import Config
from medha.compounding.policy_search import BigramPolicy
from medha.compounding.search_channel import SearchChannel, base_name, body_of
from medha.compounding.symbolic import expand, macro_name

INPUTS = ([3, 1, 2, 2], [5, 0, 9], [7, 7, 1, 4, 8], [2, 4, 4, 6, 1, 0])
BODY = ("add(1)", "mul(2)", "sort", "reverse")


def _step(n):
    op, _, rest = n.partition("(")
    return Step(op, int(rest[:-1]) if rest else None)


def _examples(steps):
    return [(list(x), run_fast([_step(s) for s in steps], list(x))) for x in INPUTS]


def _channel(prefix, depth=1, topk=12):
    ch = SearchChannel(depth, 5_000, 0, prefix=prefix, topk=topk)
    name = macro_name(BODY)
    ch.add_macro(name, BODY)
    return ch, name


def test_a_prefix_of_a_macro_is_one_symbol_deep_and_costs_the_same_evaluations():
    ex = _examples(BODY[:3])
    ch, name = _channel(prefix=True)
    p = TopKSearch(1, 5_000, BigramPolicy(), None, k=0, fee=0.0, prefix=True).solve(ex, ch.symbols())
    assert p == (f"{name}{PREFIX_SEP}3",)
    plain = TopKSearch(1, 5_000, BigramPolicy(), None, k=0, fee=0.0, prefix=False)
    assert plain.solve(ex, ch.symbols()) is None                       # one symbol deep it cannot spell three steps
    closed = TopKSearch(1, 5_000, BigramPolicy(), None, k=0, fee=0.0, prefix=True)
    closed.solve(_examples(("sort", "sort", "sort", "sort", "square")), ch.symbols())   # nothing solves it: all spent
    unclosed = TopKSearch(1, 5_000, BigramPolicy(), None, k=0, fee=0.0, prefix=False)
    unclosed.solve(_examples(("sort", "sort", "sort", "sort", "square")), ch.symbols())
    assert closed.evals == unclosed.evals == len(ch.symbols())          # one evaluation per symbol, with or without


def test_the_whole_macro_and_a_primitive_are_found_as_before():
    ch, name = _channel(prefix=True)
    assert TopKSearch(1, 5_000, BigramPolicy(), None, k=0, prefix=True).solve(_examples(BODY), ch.symbols()) == (name,)
    assert TopKSearch(1, 5_000, BigramPolicy(), None, k=0, prefix=True).solve(_examples(("sort",)), ch.symbols()) == ("sort",)


def test_the_channel_runs_resolves_and_credits_a_partial_use():
    ch, name = _channel(prefix=True)

    class T:   # the channel only reads a task's examples and tests
        examples, tests = _examples(BODY[:2]), _examples(BODY[:2])[:2]
        depth = 2

    p = ch.solve(T, learn=True)
    assert p == (f"{name}{PREFIX_SEP}2",)
    assert [str(s) for s in ch.steps_of(p)] == list(BODY[:2])
    assert ch.verifies(p, T)
    ns = {}
    exec(ch.code(p), ns)                                               # the code inlines the first two steps
    assert all(ns["solve"](list(x)) == y for x, y in T.examples)
    assert ch.used(p) == (name,) and base_name(p[0]) == name           # a partial use is a use of the macro
    ch.record(p, T)
    assert expand(ch.certified[0], ch.bodies) == BODY[:2]              # the miner sees primitive steps
    ch.refit()
    assert ch.policy.counts["<s>"][name] == 1 and p[0] not in ch.policy.counts["<s>"]   # the policy learns the macro


def test_prefix_without_top_k_is_refused_rather_than_silently_ignored():
    try:
        SearchChannel(prefix=True)
    except ValueError as e:
        assert "topk" in str(e)
    else:
        raise AssertionError("prefix with the exhaustive search should be refused")


def test_a_pruned_macro_can_still_be_read_back_from_a_partial_name():
    assert body_of(f"abc{PREFIX_SEP}2", {"abc": ("sort", "reverse", "dedupe")}) == ("sort", "reverse")
    assert body_of("sort", {}) == ("sort",) and body_of("abc", {"abc": ("sort", "reverse")}) == ("sort", "reverse")
    assert body_of(f"zzz{PREFIX_SEP}2", {}) == (f"zzz{PREFIX_SEP}2",)    # unknown base: left as it is (it will fail to run)


def test_it_is_off_unless_asked_and_the_arms_differ_from_cond_topk_only_there():
    assert Config().search_prefix is False and SearchChannel().prefix is False
    base = lead_config("cond-topk", 40)
    diff = {f.name for f in dataclasses.fields(base)
            if getattr(lead_config("cond-topk-prefix", 40), f.name) != getattr(base, f.name)}
    assert diff == {"search_prefix"}
    oracle = {f.name for f in dataclasses.fields(base)
              if getattr(lead_config("cond-topk-prefix-oracle-all", 40), f.name) != getattr(base, f.name)}
    assert oracle == {"search_prefix", "oracle_window", "library_max"}
    assert "search_prefix" not in ARMS["cond-topk"] and "search_prefix" not in ARMS["reference"]



def test_admission_counts_a_macro_used_only_through_its_prefix():
    """13 Dec: the loop's own admission counted `name in program`, so a candidate the prefix-closed search used only as
    `name~j` was 'never used' and rejected whatever it did for the validation tasks (the true routines solved more
    validation tasks in 120 of 228 probes and passed in 4)."""
    from medha.compounding.symbolic import SearchAdmission
    ch = SearchChannel(1, 5_000, 0, prefix=True, topk=12)
    name = macro_name(BODY)

    class T:                      # a task: its examples (and no hidden tests)
        def __init__(self, k):
            self.examples, self.tests = _examples(BODY[:k]), []

    tasks = [T(2), T(3)]          # both end part-way through the 4-step macro
    adm = SearchAdmission(ch)
    base = adm.baseline(tasks)
    d = adm.decide(name, ch.make_symbol(name, BODY), tasks, base)
    assert d.evidence["solved"] > base[0] and d.evidence["uses"] == d.evidence["solved"] > 0
    assert d.admitted


def test_token_space_mining_counts_a_cut_macro_as_the_macro_so_it_proposes_a_whole_composition():
    """The world composes whole routines and cuts tasks part-way through the last: a program ends in `b~j`. Counted as
    different tokens, (a, b~1) and (a, b~2) split the evidence and the chunk proposed ends part-way through b."""
    from medha.compounding.symbolic import mine_token_chunks
    bodies = {"a": ("sort", "square"), "b": ("add(1)", "mul(2)", "reverse"), "b~1": ("add(1)",),
              "b~2": ("add(1)", "mul(2)")}
    progs = [("a", "b~1"), ("a", "b~2"), ("a", "b~2"), ("a", "b")]
    raw = mine_token_chunks(progs, bodies, k=3, max_steps=32)
    merged = mine_token_chunks([tuple(base_name(t) for t in p) for p in progs], bodies, k=3, max_steps=32)
    assert merged == [("sort", "square", "add(1)", "mul(2)", "reverse")]
    assert ("sort", "square", "add(1)", "mul(2)", "reverse") not in raw or raw[0] != merged[0]
