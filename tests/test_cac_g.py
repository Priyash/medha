"""CAC-G across generations: reanalyse, gate with exact rollback, turnover, growth trigger, Stage 1b
growing grammar, and the Certified Library Commons."""

from medha.compounding.commons import CertifiedCommons, Contribution
from medha.compounding.compile import GateDecision
from medha.compounding.dsl import TaskGenerator
from medha.compounding.generations import GenerationManager


def test_reanalyse_keeps_shortest_and_never_drops():
    out = GenerationManager.reanalyse([("t1", "long solution"), ("t2", "abc")],
                                      lambda t: "short" if t == "t1" else None)
    assert out == [("t1", "short"), ("t2", "abc")]


def test_gate_promotes_or_rolls_back_exactly_and_needs_human_when_required():
    m = GenerationManager({"w": 1}, require_human=True)
    stay = m.promote({"w": 2}, GateDecision(True, []), human_ok=False)
    assert stay.index == 0 and stay.weights == {"w": 1} and "human" in m.failures[-1]["reasons"][0]
    g1 = m.promote({"w": 2}, GateDecision(True, []), human_ok=True)
    assert g1.index == 1
    assert m.promote({"w": 3}, GateDecision(False, ["no-library pass@1 ..."]), human_ok=True).index == 1
    assert m.rollback(0).weights == {"w": 1}


def test_turnover_retires_absorbed_helpers_revocably():
    m = GenerationManager({})
    kept = m.turnover({"a": "def a", "b": "def b"}, absorbed=lambda n: n == "a")
    assert kept == {"b": "def b"} and "a" in m.archive
    m.restore("a")
    assert "a" in m.current.library and not m.archive


def test_growth_triggers_only_when_capacity_binds():
    flat = [2.0, 1.5, 1.2, 1.2, 1.2, 1.2]
    assert GenerationManager.capacity_binds(flat, reference_loss=0.8, gates=[])
    assert not GenerationManager.capacity_binds(flat, reference_loss=1.5, gates=[])   # the 2x model is no better
    margin_only = [GateDecision(False, ["no-library pass@1 0.3 -> 0.31"])] * 2
    assert GenerationManager.capacity_binds([1.0], 0.5, margin_only)


def test_growing_grammar_is_hierarchical_and_shared_across_streams():
    a = TaskGenerator(1, grammar="growing", grammar_seed=0)
    b = TaskGenerator(2, grammar="growing", grammar_seed=0)
    n0 = len(a.routines)
    new_a, new_b = a.grow(), b.grow()
    assert new_a == new_b and len(a.routines) > n0
    assert any(r[: len(p)] == p for r in new_a for p in a.routines[:n0])   # built from existing routines
    assert a.weights[-1] > a.weights[0]                                    # the world moves to new structure


def test_commons_replication_revocation_and_r_ai():
    ok = {"i1": lambda c: True, "i2": lambda c: True, "i3": lambda c: c.name != "bad"}
    commons = CertifiedCommons(ok, k=2)
    assert commons.submit(Contribution("base", "def base", "i1"))
    assert commons.submit(Contribution("child", "def child", "i2", parents=("base",)))
    assert commons.submit(Contribution("grand", "def grand", "i3", parents=("child",)))
    assert not commons.submit(Contribution("bad", "def bad", "i1"))          # only 1 independent replication
    assert commons.r_ai("base") == 2
    assert commons.revoke("child") == {"child", "grand"}
    assert not commons.submit(Contribution("late", "x", "i1", parents=("grand",)))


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


def test_superoptimiser_finds_records_and_learns_general_rules():
    from medha.compounding.discovery_portfolio import Problem, Superoptimiser

    syms = {"rev": lambda xs: xs[::-1], "srt": lambda xs: sorted(xs), "inc": lambda xs: [x + 1 for x in xs]}
    tests = [[3, 1, 2], [5], [], [2, 2, 9, 0]]
    fresh = [[7, 0, 4, 1], [1], [9, 3]]
    opt = Superoptimiser(syms, tests, fresh, seed=1)
    p = Problem("p", ("rev", "rev", "inc", "srt", "srt"), 5)
    rules: list = []
    for _ in range(300):
        opt.step(p, rules, rules)
    assert len(p.program) <= 3 and p.records >= 1
    assert all(opt.is_rule(lhs, rhs) for lhs, rhs in rules)       # only general equivalences are kept
    q = Problem("q", ("srt", "srt", "inc"), 3)
    assert opt.step(q, [(("srt", "srt"), ("srt",))], None) and q.program == ("srt", "inc")
