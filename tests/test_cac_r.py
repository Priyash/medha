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
