"""Batched generation must change how many backend calls CAC makes, never what it computes."""

import json
from types import SimpleNamespace

from medha.compounding import PRESETS, CACRun
from medha.compounding.backends import Completion, LLMBackend, ScriptedBackend, VLLMBackend
from medha.compounding.dsl import TaskGenerator
from medha.compounding.library import Library
from medha.compounding.sandbox import Executor
from medha.compounding.solver import Solver


class Spy(LLMBackend):
    """Scripted completions, with every call recorded; `batched=False` hides generate_batch's batching."""

    def __init__(self, batched=True):
        self.inner, self.calls, self.batched = ScriptedBackend(0), [], batched

    def generate(self, prompt, n, max_tokens, temperature):
        self.calls.append(("one", 1))
        return self.inner.generate(prompt, n, max_tokens, temperature)

    def generate_batch(self, prompts, n, max_tokens, temperature):
        if not self.batched:
            return super().generate_batch(prompts, n, max_tokens, temperature)
        self.calls.append(("batch", len(prompts)))
        return [self.inner.generate(p, n, max_tokens, temperature) for p in prompts]


def test_attempt_many_equals_attempt_in_order():
    tasks = TaskGenerator(7).batch([2, 3, 4, 2, 3])
    lib = Library()
    one = Solver(ScriptedBackend(0), Executor(), 8, reveal_reference=True)
    many = Solver(ScriptedBackend(0), Executor(), 8, reveal_reference=True)
    a = [one.attempt(t, lib) for t in tasks]
    b = many.attempt_many(tasks, lib)
    assert [(x.solved, x.cost, x.samples, x.code) for x in a] == [(x.solved, x.cost, x.samples, x.code) for x in b]


def _run(arm, backend, tmp, match_to=None):
    cfg = PRESETS["smoke"]
    return CACRun(cfg, arm, 0, tmp, backend=backend, match_to=match_to).run(log=lambda *a, **k: None)


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "seconds"}
    if isinstance(o, float) and o != o:
        return "nan"
    return [_strip(v) for v in o] if isinstance(o, list) else o


def test_cac_run_is_identical_batched_or_not_and_batches_phases(tmp_path):
    for arm in ("cac", "exemplars", "everything"):
        fast, slow = Spy(batched=True), Spy(batched=False)
        a = _run(arm, fast, tmp_path / f"{arm}-fast")
        b = _run(arm, slow, tmp_path / f"{arm}-slow")
        assert _strip(a) == _strip(b), arm
        assert sum(k == "batch" for k, _ in fast.calls) > 0
        assert len(fast.calls) < len(slow.calls), arm   # fewer, larger backend calls


def test_exemplars_wake_phase_stays_sequential(tmp_path):
    spy = Spy(batched=True)
    _run("exemplars", spy, tmp_path)
    cfg = PRESETS["smoke"]
    singles = sum(k == "one" for k, _ in spy.calls)
    assert singles >= cfg.cycles   # each wake task is its own call: its prompt shows the latest solutions


def test_vllm_generate_batch_makes_one_engine_call():
    seen = []

    class FakeLLM:
        def chat(self, messages, params, chat_template_kwargs=None):
            seen.append((len(messages), params.n))
            return [SimpleNamespace(prompt_token_ids=[0] * 5,
                                    outputs=[SimpleNamespace(text=f"p{i}s{j}", token_ids=[1, 2]) for j in range(params.n)])
                    for i in range(len(messages))]

    import sys

    class SP:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    sys.modules.setdefault("vllm", SimpleNamespace(SamplingParams=SP, LLM=None))
    b = VLLMBackend.__new__(VLLMBackend)
    b.llm, b.thinking = FakeLLM(), False
    out = b.generate_batch(["a", "b", "c"], 4, 64, 0.8)
    assert seen == [(3, 4)]
    assert [[c.text for c in o] for o in out][2] == ["p2s0", "p2s1", "p2s2", "p2s3"]
    assert isinstance(out[0][0], Completion) and out[0][0].prompt_tokens == 5
    assert b.generate_batch([], 4, 64, 0.8) == []
    assert json.dumps([len(o) for o in out]) == "[4, 4, 4]"
