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
