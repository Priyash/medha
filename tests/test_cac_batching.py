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



def test_thinking_samples_as_qwen_recommends_and_forces_an_answer_from_cut_off_reasoning():
    """Thinking mode: top-k 20 (Qwen's setting; unrestricted sampling risks endless repetition), and a completion
    whose reasoning hit max_tokens before </think> is closed and asked for its answer (budget forcing)."""
    import sys

    calls = {"chat": [], "generate": []}

    class SP:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Tok:
        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            return f"<user>{conv[0]['content']}</user><assistant>"

    class FakeLLM:
        def chat(self, convs, params, chat_template_kwargs=None):
            calls["chat"].append((params, chat_template_kwargs))
            return [SimpleNamespace(prompt_token_ids=[0] * 5, outputs=[
                SimpleNamespace(text="<think>long derivation", token_ids=[1] * 9, finish_reason="length"),
                SimpleNamespace(text="<think>ok</think>\n```python\ndef solve(xs):\n    return xs\n```",
                                token_ids=[1] * 4, finish_reason="stop")]) for _ in convs]

        def get_tokenizer(self):
            return Tok()

        def generate(self, prompts, params):
            calls["generate"].append((prompts, params))
            return [SimpleNamespace(outputs=[SimpleNamespace(text="```python\ndef solve(xs):\n    return sorted(xs)\n```",
                                                             token_ids=[1] * 3)]) for _ in prompts]

    sys.modules.setdefault("vllm", SimpleNamespace(SamplingParams=SP, LLM=None))
    monkey = SimpleNamespace(SamplingParams=SP, LLM=None)
    old = sys.modules.get("vllm")
    sys.modules["vllm"] = monkey
    try:
        b = VLLMBackend.__new__(VLLMBackend)
        b.llm, b.thinking = FakeLLM(), True
        out = b.generate_batch(["p1", "p2"], 2, 4096, 0.6)
    finally:
        sys.modules["vllm"] = old
    params, kwargs = calls["chat"][0]
    assert params.top_k == 20 and params.temperature == 0.6 and kwargs == {"enable_thinking": True}
    prompts, more = calls["generate"][0]
    assert len(prompts) == 2 and prompts[0].endswith("<think>long derivation\n</think>\n\n")   # one per cut-off
    assert more.max_tokens == VLLMBackend.ANSWER_TOKENS and more.n == 1
    forced, normal = out[0]
    assert forced.forced and "</think>" in forced.text and "sorted" in forced.text and forced.output_tokens == 12
    assert not normal.forced and normal.output_tokens == 4
