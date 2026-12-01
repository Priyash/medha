"""CAC-R in code: compile step (tracking corpus, reach-preserving distillation, generation gate),
intrinsic law discovery with an amortised gate, domain admission, and the WACS evidence budget."""

import pytest
import torch

from medha.compounding.compile import CompileCorpus, GenerationGate, ReachPreservingDistiller, Trace, self_contained
from medha.compounding.compile_metrics import EtaEstimate
from medha.compounding.discovery import AmortisedGate, LawDiscovery, canonicalise
from medha.compounding.library import Entry
from medha.curriculum import DomainGate


def test_tracking_corpus_weights_recent_and_hard_won_and_keeps_an_anchor():
    c = CompileCorpus(window=2, decay=0.5, hard_won=1.0, anchor_share=0.2)
    old, new, hard = Trace("a", "x", cycle=1), Trace("b", "y", cycle=9), Trace("c", "z", cycle=9, samples=8)
    rows = c.build([old, new, hard], current=10, anchors=["plain text"])
    w = {p: wt for p, _, wt in rows}
    assert abs(sum(w.values()) - 1) < 1e-9 and w[""] == pytest.approx(0.2)
    assert w["a"] < w["b"] < w["c"]


def test_helpers_are_inlined_transitively():
    lib = {"inc": Entry("inc", "def inc(xs):\n    return [x + 1 for x in xs]\n", 0),
           "inc2": Entry("inc2", "def inc2(xs):\n    return inc(inc(xs))\n", 0),
           "unused": Entry("unused", "def unused(xs):\n    return xs\n", 0)}
    out = self_contained("def solve(xs):\n    return inc2(xs)\n", lib)
    assert "def inc(" in out and "def inc2(" in out and "unused" not in out
    assert out.index("def inc(") < out.index("def inc2(") < out.index("def solve(")


def test_reach_preserving_distillation_restarts_from_base():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
    base = transformers.Qwen2ForCausalLM(cfg)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    corpus = CompileCorpus(anchor_share=0.25).build(
        [Trace("q: 2+2=", " 4", 1), Trace("q: 3+3=", " 6", 1)], current=1, anchors=["the sky is blue"])
    d = ReachPreservingDistiller(base, lambda s: [b + 1 for b in s.encode()], kl=0.1, lr=3e-3, steps=40, batch=4)
    student, rep = d.distil(corpus)
    assert rep.loss_last < rep.loss_first
    assert rep.history[0][1] == pytest.approx(0.0, abs=1e-5)  # the student starts AS the base
    assert all(torch.equal(before[k], v) for k, v in base.state_dict().items())  # base untouched
    assert student is not base


def test_generation_gate():
    gate = GenerationGate()
    good = dict(prev_nolib=0.30, student_nolib=0.45, prev_lib=0.48, prev_lib_tokens=1000, student_tokens=400,
                anchor_before=0.60, anchor_after=0.60, eta=EtaEstimate(0.18, 0.8, 0.3, 1.2),
                diversity_before=3.0, diversity_after=2.9, pass_at_64=0.7, coverage_before=0.8, coverage_after=0.81)
    assert gate.decide(**good).promote
    narrowed = dict(good, coverage_after=0.70)  # pass@1 up, coverage down: reach lost
    d = gate.decide(**narrowed)
    assert not d.promote and any("reach" in r for r in d.reasons)


def test_laws_are_discovered_confirmed_and_amortised():
    laws = LawDiscovery(confirm=32).discover()
    text = {str(l) for l in laws}
    assert "sort.sort = sort" in text and "reverse.reverse = id" in text
    assert canonicalise(("sort", "sort", "reverse", "reverse", "add(1)"), laws) == ("sort", "add(1)")
    gate = AmortisedGate(horizon=1000)
    assert gate.admit(saving_per_task=0.5, discovery_cost=100)
    assert not gate.admit(saving_per_task=0.00005, discovery_cost=50_000)


def test_domain_gate_needs_an_externally_certified_verifier():
    gate = DomainGate(eps=0.05, delta=0.05, min_negatives=100)
    labelled = [(i, i % 2 == 0) for i in range(400)]           # 200 negatives (odd numbers)
    strict = gate.decide("evens", lambda c: c % 2 == 0, labelled)
    assert strict.admit and strict.fp_rate == 0.0 and strict.channels == ("intrinsic",)
    leaky = gate.decide("leaky", lambda c: c % 2 == 0 or c % 5 == 0, labelled)  # 20% false positives
    assert not leaky.admit
    assert not gate.decide("tiny", lambda c: True, labelled[:50]).admit  # too few labels to certify


def test_schema_router_two_speeds_and_absorption_budget():
    from medha.compounding.dsl import PRIMITIVES, Step, TaskGenerator
    from medha.compounding.mdl import Library, compress
    from medha.compounding.schema import SchemaRouter

    vocab = {str(Step(op, k)) for op, (ks, _) in PRIMITIVES.items() for k in ks}
    gen = TaskGenerator(1, grammar="latent", grammar_seed=0)
    progs = [tuple(str(s) for s in gen.task(5).steps) for _ in range(120)]
    lib, admitted = compress(progs[:60], progs[60:], vocab, n_boot=100)
    assert admitted
    known = progs[0]
    novel = ("reverse", "take(3)", "cumsum", "dedupe", "mul(2)")  # unlikely to be explained by the library
    from medha.compounding.schema import consistency
    mid = (consistency(known, lib, progs[:60]) + consistency(novel, lib, progs[:60])) / 2
    router = SchemaRouter(threshold=mid, replay_cycles=2)
    out = router.route([("known", known), ("novel", novel)], lib, progs[:60], cycle=1)
    assert out["scores"][0] > out["scores"][1]
    assert out["fast"] == ["known"] and out["slow"] == ["novel"]
    b1 = router.replay_batch()
    assert b1 == ["novel", "known"] and len(router.pending) == 1  # interleaved with its nearest neighbour
    router.replay_batch()
    assert not router.pending and any(i == "novel" for i, _ in router.consolidated)  # graduated
    assert router.absorption_budget(4) >= 4
    assert Library(vocab).cost() == 0


def test_accumulating_corpus_and_targeted_kl_and_reset():
    transformers = pytest.importorskip("transformers")
    acc = CompileCorpus(window=None, hard_won=0.0, anchor_share=0.0)
    rows = acc.build([Trace("a", "x", 1), Trace("b", "y", 50)], current=50)
    assert rows[0][2] == pytest.approx(rows[1][2])  # accumulate: old certified traces keep full weight
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
    base = transformers.Qwen2ForCausalLM(cfg)
    corpus = CompileCorpus().build([Trace("q: 2+2=", " 4", 1)], current=1)
    d = ReachPreservingDistiller(base, lambda s: [b + 1 for b in s.encode()], kl=1.0, lr=3e-3, steps=20,
                                 batch=2, kl_top=0.5)
    _, rep = d.distil(corpus)
    assert rep.loss_last < rep.loss_first
    from medha.compounding.compile import ReferenceReset
    assert ReferenceReset().decide(0.01) and not ReferenceReset().decide(-0.02)


def test_self_distilled_policy_finds_programs_with_fewer_evaluations():
    from medha.compounding.abduction import Symbol
    from medha.compounding.policy_search import BigramPolicy, GuidedSearch, UniformPolicy

    syms = [Symbol("inc", ("inc",), lambda xs: [x + 1 for x in xs]),
            Symbol("dbl", ("dbl",), lambda xs: [2 * x for x in xs]),
            Symbol("rev", ("rev",), lambda xs: xs[::-1]),
            Symbol("srt", ("srt",), lambda xs: sorted(xs)),
            Symbol("neg", ("neg",), lambda xs: [-x for x in xs])]
    target = lambda xs: [-x for x in sorted([2 * (x + 1) for x in xs])]  # noqa: E731  inc, dbl, srt, neg
    examples = [(xs, target(xs)) for xs in ([3, 1, 2], [5, -2, 0, 4], [7])]
    uni = GuidedSearch(4, 10_000, UniformPolicy())
    assert uni.solve(examples, syms) == ("inc", "dbl", "srt", "neg")
    pol = GuidedSearch(4, 10_000, BigramPolicy().fit([("inc", "dbl", "srt", "neg")] * 3))
    assert pol.solve(examples, syms) == ("inc", "dbl", "srt", "neg")
    assert pol.evals < uni.evals
    assert GuidedSearch(4, 5, UniformPolicy()).solve(examples, syms) is None  # the budget is a hard cap


def test_generation_verification_gap_and_plasticity_telemetry():
    from medha.compounding.compile_metrics import dormant_fraction, stable_rank
    from medha.verification import relative_gap

    correct = [True] * 50 + [False] * 50
    useful = [True] * 45 + [False] * 5 + [False] * 40 + [True] * 10    # keeps mostly right answers
    useless = [i % 2 == 0 for i in range(100)]                          # keeps at random
    assert relative_gap(correct, useful).trusted
    assert not relative_gap(correct, useless).trusted
    assert stable_rank(torch.eye(8)) == pytest.approx(8.0)
    assert stable_rank(torch.ones(8, 8)) == pytest.approx(1.0)
    acts = torch.ones(32, 10)
    acts[:, :3] = 0.0
    assert dormant_fraction(acts) == pytest.approx(0.3)


def test_sequential_gate_rejects_nulls_and_adopts_clear_gains():
    import random as _r

    from medha.verification import LORD, PairedEProcess, SequentialGate

    rng = _r.Random(0)
    false_alarms = 0
    for _ in range(200):                     # anytime validity: nulls rarely cross 1/alpha
        e = PairedEProcess()
        if any(e.update(rng.choice([-1.0, 0.0, 1.0])) >= 20 for _ in range(300)):
            false_alarms += 1
    assert false_alarms <= 200 * 0.05 * 1.5
    gate = SequentialGate(alpha=0.05, fdr="fixed")
    adopt, used = gate.test(iter([1.0] * 400))
    assert adopt and used < 50
    assert not gate.test(iter([0.0] * 400))[0]
    lord = LORD(0.05)
    assert lord.next_alpha() < 0.005  # the 'alpha death' that starved the pre-registered arm


def test_levin_policy_and_consensus_utilities():
    from medha.compounding.abduction import Symbol
    from medha.compounding.policy_search import LevinPolicy, LevinSearch
    from medha.verification import calibrate_share, consensus

    pol = LevinPolicy(steps=50).fit([("inc", "dbl"), ("inc", "dbl"), ("rev",)])
    assert pol.cost("inc", "dbl", 3) < pol.cost("inc", "rev", 3)
    syms = [Symbol("inc", ("inc",), lambda xs: [x + 1 for x in xs]),
            Symbol("dbl", ("dbl",), lambda xs: [2 * x for x in xs]),
            Symbol("rev", ("rev",), lambda xs: xs[::-1])]
    ex = [([1, 2], [4, 6])]
    assert LevinSearch(3, 1000, pol).solve(ex, syms) == ("inc", "dbl")
    run = lambda p, x: [v * len(p) for v in x]  # noqa: E731  a program's behaviour = its length
    c = consensus([("a", "b"), ("c", "d"), ("e", "f"), ("g",)], run, [[1, 2], [3]])
    assert len(c.program) == 2 and c.share == 0.75
    assert calibrate_share([0.9] * 60 + [0.4] * 20, [True] * 60 + [False] * 20, alpha=0.05) == 0.9
