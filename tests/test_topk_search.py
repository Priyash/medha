"""conditioned.TopKSearch: node expansion pruned by the policy.

The exhaustive search is its special case (nothing known yet, or k >= the symbols), a symbol the policy has no data on
is never starved, and the ranking is charged against the budget."""

from medha.compounding.conditioned import ConditionedPolicy, TopKSearch
from medha.compounding.policy_search import BigramPolicy, GuidedSearch
from medha.compounding.search_channel import SearchChannel

INPUTS = ([3, 1, 2, 2], [5, 0, 9], [7, 7, 1, 4, 8], [2, 4, 4, 6, 1, 0])


def _only(syms, taken=()):
    """a symbol that alone, among the base symbols, computes its own outputs on INPUTS (so it is the one that solves)"""
    for s in syms:
        if s.name in taken:
            continue
        ex = [(list(x), s.fn(list(x))) for x in INPUTS]
        if all(y != x for x, y in ex) and sum(all(t.fn(list(x)) == y for x, y in ex) for t in syms) == 1:
            return s, ex
    raise AssertionError("no unique symbol")


def test_with_nothing_known_it_is_the_exhaustive_search():
    syms = SearchChannel().symbols()
    target, ex = _only(syms)
    s = TopKSearch(1, 10_000, BigramPolicy(), None, k=3)
    assert s.solve(ex, syms) == (target.name,)
    assert s.evals == [t.name for t in syms].index(target.name) + 1       # every symbol tried in order, no ranking fee
    g = GuidedSearch(1, 10_000, BigramPolicy())
    assert g.solve(ex, syms) == (target.name,) and g.evals == s.evals


def test_it_prunes_the_known_but_unlikely_never_the_unseen_and_charges_for_ranking():
    ch = SearchChannel()
    syms, n = ch.symbols(), len(ch.symbols())
    a, _ = _only(syms)
    b, ex_b = _only(syms, taken={a.name})
    c, ex_c = _only(syms, taken={a.name, b.name})
    policy = BigramPolicy().fit([(a.name,)] * 5 + [(b.name,)])            # a is likely, b known but unlikely, c unseen
    pruned = TopKSearch(1, 10_000, policy, None, k=1, fee=0.1)
    assert pruned.solve(ex_b, syms) is None                              # b was known and ranked second: not tried
    assert pruned.evals == round(0.1 * n) + (n - 1)                       # the ranking fee plus every symbol but b
    wide = TopKSearch(1, 10_000, policy, None, k=2, fee=0.1)
    assert wide.solve(ex_b, syms) == (b.name,)                           # k=2 keeps it
    seen = TopKSearch(1, 10_000, policy, None, k=1, fee=0.1)
    assert seen.solve(ex_c, syms) == (c.name,)                           # c has no data: always tried


def test_the_budget_is_never_exceeded_whatever_the_fee():
    ch = SearchChannel()
    syms = ch.symbols()
    a, _ = _only(syms)
    b, ex_b = _only(syms, taken={a.name})
    policy = BigramPolicy().fit([(a.name,)] * 5 + [(b.name,)])
    for fee in (0.0, 0.1, 1.0):
        s = TopKSearch(3, 120, policy, None, k=1, fee=fee)
        s.solve(ex_b, syms)
        assert s.evals <= 120 + len(syms)                               # one node's children may straddle the budget


def test_the_channel_builds_the_search_the_config_asks_for():
    assert type(SearchChannel().searcher()) is GuidedSearch
    assert type(SearchChannel(topk=8).searcher()) is TopKSearch
    ch = SearchChannel(conditioned=True, topk=8, topk_fee=0.25)
    s = ch.searcher(300)
    assert isinstance(s, TopKSearch) and s.conditioned is ch.cond and s.k == 8 and s.fee == 0.25 and s.budget == 300
    assert isinstance(ch.cond, ConditionedPolicy)


def test_a_program_that_squares_past_the_size_bound_does_not_apply_and_returns_at_once():
    """A deep search over macros can compose dozens of squares; one seed of the 12 Dec run of the deeper search took
    99 minutes on such programs. Past the bound it raises, and the search takes a raising symbol as one that does
    not apply."""
    import time

    import pytest

    from medha.compounding.abduction import BoundedSearch
    from medha.compounding.depth import BOUND, MAX_BITS, run_bounded, run_fast
    from medha.compounding.dsl import Step
    from medha.compounding.search_channel import SearchChannel

    sq, add = Step("square", None), Step("add", 1)
    small = (add, sq, add, sq)                                    # an ordinary program: the same as run_fast
    assert run_bounded(small, [2, 3, 5]) == run_fast(small, [2, 3, 5])
    assert run_bounded((add,) * 40, [7]) == run_fast((add,) * 40, [7])    # no squares: never stopped

    BOUND["hits"] = 0
    t = time.time()
    with pytest.raises(OverflowError):
        run_bounded((sq,) * 60, [3, 5])                           # run_fast would not return: 2**60 digits
    assert time.time() - t < 5 and BOUND["hits"] == 1
    assert max(x.bit_length() for x in run_fast((sq,) * 5, [3])) < MAX_BITS     # well inside the bound

    ch = SearchChannel(depth=2, budget=50)                         # as a library symbol: not applicable, not a crash
    ch.add_macro("m", [sq] * 40)
    sym = ch.macros["m"]
    assert BoundedSearch(2)._apply(sym, ((3, 5),)) is None


def test_the_cap_control_arm_changes_only_the_cap_and_a_full_library_drops_a_new_unused_macro_first():
    """The mdl arms fill the 64-entry library by cycle ~20. When it is full the least used goes, oldest first, so a
    macro that has never been used is the first to leave and a macro used once stays: the library locks to what was
    useful early. cond-topk-mdl-cap256 is the same arm with room for 256 (LEADS.md, 13 Dec)."""
    import dataclasses

    from medha.compounding.leads import lead_config
    from medha.compounding.library import Entry, Library

    a, b = dataclasses.asdict(lead_config("cond-topk-mdl", 4)), dataclasses.asdict(lead_config("cond-topk-mdl-cap256", 4))
    assert {k for k in a if a[k] != b[k]} == {"library_max"} and (a["library_max"], b["library_max"]) == (64, 256)

    lib = Library(2)
    for name, cycle, uses in (("a", 1, 3), ("b", 2, 1)):
        lib.add(Entry(name, f"def {name}(xs):\n    return xs", cycle))
        lib.entries[name].uses = uses
    lib.add(Entry("c", "def c(xs):\n    return xs", 3))            # full, and every older macro has been used
    assert set(lib.names) == {"a", "b"}                             # the new one left at once
    lib.entries["a"].uses = 0                                       # an older macro nobody used is dropped before it
    lib.add(Entry("d", "def d(xs):\n    return xs", 4))
    assert set(lib.names) == {"b", "d"}


def test_the_oracle_arms_hand_the_library_the_newest_true_routines_and_nothing_else_changes(tmp_path):
    """DIAGNOSTIC arms (LEADS.md, 13 Dec): the library also holds the world's true routines (those of the last 6 cycles of
    growth, dropped as they age out, or all of them), and anything the loop admitted itself stays. Everything else is
    cond-topk's."""
    import dataclasses

    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun
    from medha.compounding.symbolic import macro_name

    ck = dataclasses.asdict(lead_config("cond-topk", 8))
    diff = lambda arm: {k for k, v in dataclasses.asdict(lead_config(arm, 8)).items() if ck[k] != v}   # noqa: E731
    assert diff("cond-topk-oracle6") == {"oracle_window"}
    assert diff("cond-topk-oracle-all") == {"oracle_window", "library_max"}
    assert diff("cond-topk-oracle-all-free") == {"oracle_window", "library_max", "search_topk_fee"}
    assert lead_config("cond-topk-oracle-all-free", 8).search_topk_fee == 0.0

    cfg = lead_config("cond-topk-oracle6", 8)
    cfg = dataclasses.replace(cfg, train_per_cycle=6, validation_per_cycle=2, sealed_per_cycle=2, frontier_probe=0)
    run = CACRun(cfg, "cac", 3, tmp_path / "o", backend=NullBackend())
    seen = []
    for c in range(1, 9):
        run.cycle(c)
        oracle = {n for n, e in run.library.entries.items() if e.evidence.get("oracle")}
        newest = {macro_name(r) for r in run.train.routines[-12:]}
        assert oracle == {n for n in newest if n in run.library.entries and run.library.entries[n].evidence.get("oracle")}
        assert oracle <= newest and set(run.channel.macros) >= oracle        # and the search can use them
        seen.append(len(oracle))
    assert seen[0] == 8 and max(seen) <= 12 and seen[-1] >= 10                # the 8 first routines, then the newest 12


def test_without_an_oracle_window_the_library_is_untouched(tmp_path):
    import dataclasses

    from medha.compounding.backends import NullBackend
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun

    cfg = dataclasses.replace(lead_config("reference", 4), train_per_cycle=6, validation_per_cycle=2, sealed_per_cycle=2,
                              frontier_probe=0)
    run = CACRun(cfg, "cac", 3, tmp_path / "r", backend=NullBackend())
    run.run(log=lambda *_: None)
    assert not any(e.evidence.get("oracle") for e in run.library.entries.values())


def test_the_all_routines_oracle_holds_the_whole_hierarchy_and_makes_every_test_task_writable(tmp_path):
    import dataclasses
    import sys
    from pathlib import Path

    from medha.compounding.backends import NullBackend
    from medha.compounding.dsl import TaskGenerator
    from medha.compounding.leads import lead_config
    from medha.compounding.loop import CACRun
    from medha.compounding.symbolic import macro_name

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from diagnose_leads import min_symbols

    cfg = dataclasses.replace(lead_config("cond-topk-oracle-all", 6), train_per_cycle=6, validation_per_cycle=2,
                              sealed_per_cycle=2, frontier_probe=0)
    run = CACRun(cfg, "cac", 3, tmp_path / "a", backend=NullBackend())
    for c in range(1, 7):
        run.cycle(c)
        held = {n for n, e in run.library.entries.items() if e.evidence.get("oracle")}
        assert held == {macro_name(r) for r in run.train.routines}              # every routine of the world, every cycle
    assert len(held) == len(run.train.routines) >= 8 + 2 * 4
    # with them in the library every task of the world is written in a handful of symbols (a prefix through its ancestors)
    gen = TaskGenerator(1000 * 3 + 6, grammar="growing", grammar_seed=3, irreducible=cfg.irreducible, depth_cap=cfg.depth_cap)
    gen.MAX_TRIES = 600
    for _ in range(5):
        gen.grow(cfg.world_grow)
    bodies = [s.body for s in run.channel.symbols()]
    sizes = [min_symbols(tuple(str(x) for x in gen.task(d).steps), bodies) for d in (2, 4, 6, 8, 10, 12) for _ in range(2)]
    assert max(sizes) <= 5 and sum(sizes) / len(sizes) <= 3
