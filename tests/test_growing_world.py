"""The growing grammar (hierarchical, shared across streams), the challenger's novelty and regret, and the unboundedness
meter."""

from medha.compounding.dsl import TaskGenerator


def test_growing_grammar_is_hierarchical_and_shared_across_streams():
    a = TaskGenerator(1, grammar="growing", grammar_seed=0)
    b = TaskGenerator(2, grammar="growing", grammar_seed=0)
    n0 = len(a.routines)
    new_a, new_b = a.grow(), b.grow()
    assert new_a == new_b and len(a.routines) > n0
    assert any(r[: len(p)] == p for r in new_a for p in a.routines[:n0])   # built from existing routines
    assert a.weights[-1] > a.weights[0]                                    # the world moves to new structure


def test_challenger_novelty_regret_and_annecs():
    from medha.curriculum import Challenger

    ops = {"inc": lambda xs: [x + 1 for x in xs], "rev": lambda xs: xs[::-1], "dbl": lambda xs: [2 * x for x in xs]}

    def run(p, x):
        for n in p:
            x = ops[n](x)
        return x

    ch = Challenger(run, [[1, 2, 3], [5]], seed=0)
    props = ch.propose(4, list(ops), seeds=[("inc",)])
    sigs = {ch.signature(p) for p in props}
    assert len(props) == 4 and len(sigs) == 4                       # novel among themselves
    ch.record(props[0], solved_wake=True, solved_deployed=False)    # learnable, not yet learned
    ch.record(props[1], solved_wake=False, solved_deployed=False)   # not learnable: not archived
    assert len(ch.archive) == 1 and next(iter(ch.archive.values())).regret == 1.0
    ch.record(props[0], solved_wake=True, solved_deployed=True)
    assert ch.annecs == 1 and next(iter(ch.archive.values())).regret == 0.0


def test_unboundedness_meter_detects_each_condition():
    from medha.autonomy import UnboundednessMeter

    growing = UnboundednessMeter()
    for t in range(1, 13):
        growing.record(verified_bits=10.0, compute=1.0, sealed_score=0.3 + 0.05 * t, depth_cost_slope=2.0 - 0.1 * t)
    rep = growing.report()
    assert rep["C1_information"]["not_summable"] and rep["C2_reach"]["improving"]
    assert rep["C3_capacity"]["monotone"] and rep["C4_returns"]["positive"] and rep["unbounded_so_far"]
    drying = UnboundednessMeter()
    for t in range(1, 13):
        drying.record(verified_bits=100.0 / t ** 2, compute=1.0, sealed_score=min(0.8, 0.3 + 0.1 * t))
    assert not drying.report()["C1_information"]["not_summable"]       # V_t ~ t^-2 is summable
    stopping = UnboundednessMeter()
    for t in range(1, 21):
        stopping.record(verified_bits=10.0 if t <= 8 else 0.0, compute=1.0, sealed_score=0.5)
    assert not stopping.report()["C1_information"]["not_summable"]     # the stream dried up
    regress = UnboundednessMeter()
    for s in (0.5, 0.6, 0.55, 0.7, 0.72):
        regress.record(1.0, 1.0, s)
    assert regress.capacity()["drops"] == 1
    assert regress.capacity(tolerance=0.1)["drops"] == 0                # within noise
