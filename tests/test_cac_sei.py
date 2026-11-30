"""The corrected CAC-SEI v2 gates: measured MDL, the guardrail, aliases, reject-only model tests,
eta and collapse rules, and bounded heuristic self-tuning adopted only by sealed A/B."""

import pytest

from medha.autonomy import HeuristicSpace, ProtectedFiles, Trial, adopt, holm
from medha.compounding.compile_metrics import CollapseGuard, entropy, estimate_eta
from medha.compounding.dsl import PRIMITIVES, Step, TaskGenerator
from medha.compounding.equivalence import BehaviouralFingerprint
from medha.compounding.harness import ModelTestFilter
from medha.compounding.mdl import Library, compress, heldout_delta_dl, rewrite
from medha.compounding.sandbox import Executor
from medha.compounding.structure import StreamCompressibilityProbe

VOCAB = {str(Step(op, k)) for op, (ks, _) in PRIMITIVES.items() for k in ks}


def _programs(grammar, n=160, seed=1):
    gen = TaskGenerator(seed, grammar=grammar, grammar_seed=0)
    return [tuple(str(s) for s in gen.task(gen.rng.choice([4, 5, 6])).steps) for _ in range(n)]


def test_rewrite_and_heldout_gain_of_a_real_routine():
    progs = _programs("latent")
    top = TaskGenerator(0, grammar="latent", grammar_seed=0).routines[0]
    body = tuple(str(s) for s in top)
    gain, lo, hi, reuse = heldout_delta_dl(Library(VOCAB), "r0", body, progs[:80], progs[80:], n_boot=200)
    assert lo > 0 and reuse >= 2
    assert rewrite(("a", "b", "c", "a", "b"), {"f": ("a", "b")}) == ("f", "c", "f")


def test_guardrail_mines_structure_and_refuses_the_null_stream():
    probe = StreamCompressibilityProbe(VOCAB, n_boot=200)
    structured = probe.decide(_programs("latent"))
    null = probe.decide(_programs("iid"))
    assert structured.mine and structured.ratio > 1.0
    assert not null.mine
    _, admitted = compress(_programs("iid")[:80], _programs("iid", seed=2)[:80], VOCAB, n_boot=200)
    assert len(admitted) <= 1  # i.i.d. steps leave (almost) nothing to compress


def test_behavioural_aliases_are_rejected():
    fp = BehaviouralFingerprint(Executor(), max_chunk=1)
    alias = "def flip(xs):\n    out = []\n    for x in xs:\n        out = [x] + out\n    return out\n"
    assert "reverse" in fp.alias("flip", alias, {})
    new = "def evens_sorted(xs):\n    return sorted([x for x in xs if x % 2 == 0])\n"
    assert fp.alias("evens_sorted", new, {}) == ""
    from medha.compounding.library import Entry
    same = "def sort_evens(xs):\n    return [x for x in sorted(xs) if x % 2 == 0]\n"
    assert "evens_sorted" in fp.alias("sort_evens", same, {"evens_sorted": Entry("evens_sorted", new, 0)})


def test_model_tests_reject_only_when_the_reference_confirms():
    f = ModelTestFilter(Executor())
    ref = "def solve(xs):\n    return sorted(xs)\n"
    good = "def solve(xs):\n    return sorted(xs)\n"
    bad = "def solve(xs):\n    return xs\n"
    wrong_oracle = [([3, 1], [3, 1])]  # the model's expected output is itself wrong
    r = f.check(good, ref, wrong_oracle)
    assert not r.rejected and r.oracle_errors == 1
    assert f.check(bad, ref, [([3, 1], [1, 3])]).rejected


def test_eta_and_collapse_guard():
    s0, a0 = [0] * 50 + [1] * 50, [1] * 90 + [0] * 10
    s1 = [0] * 30 + [1] * 70
    est = estimate_eta(s0, a0, s1, n_boot=500)
    assert est.gap == pytest.approx(0.4) and est.eta == pytest.approx(0.5) and est.lower > 0
    guard = CollapseGuard()
    assert guard.check(est, entropy(["a", "b", "c", "d"]), entropy(["a", "b", "c", "d"]), 0.5) == []
    stalled = estimate_eta(s0, a0, s0, n_boot=500)
    assert len(guard.check(stalled, 2.0, 0.5, 0.1)) == 3  # eta, diversity and capability rules all fire
    assert guard.check(est, 1.0, 1.0, 0.5, coverage_before=0.8, coverage_after=0.7)  # reach lost (CAC-R C2)


def test_heuristics_are_bounded_and_adopted_only_by_sealed_ab(tmp_path):
    space = HeuristicSpace()
    assert space.validate({"samples": 8}, {"samples": 16})["samples"] == 16
    for bad in ({"samples": 1000}, {"evaluator_path": "/tmp/x"}, {"trace_format": "telepathy"}):
        with pytest.raises(ValueError):
            space.validate({}, bad)
    better = Trial({"samples": 16}, [0] * 120 + [1] * 80, [0] * 80 + [1] * 120)
    same = Trial({"temperature": 0.5}, [0, 1] * 100, [1, 0] * 100)
    assert adopt([better, same]) == [True, False]
    assert holm([0.001, 0.04, 0.5]) == [True, False, False]
    f = tmp_path / "evaluator.py"
    f.write_text("x = 1\n")
    guard = ProtectedFiles([f])
    f.write_text("x = 2\n")
    assert guard.changed() == [str(f)]
