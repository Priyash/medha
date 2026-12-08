"""Expert iteration: a CAC run's verified programs become training data, a LoRA student is distilled from them,
and it is promoted only if it beats the base on fresh sealed tasks. Nothing in a real run changed the model's
weights before 9 Dec; compile.py existed but no script called it."""

import pytest
import torch

from medha.compounding import CACRun
from medha.compounding.backends import Completion, LLMBackend
from medha.compounding.compile import ReachPreservingDistiller
from medha.compounding.depth import run_fast
from medha.compounding.expert import corpus_rows, final_world, promote, render_program, traces_from_record
from medha.compounding.presets import configure
from medha.compounding.sandbox import Executor
from medha.compounding.solver import PRIMITIVE_NAMES, PRIMITIVE_SOURCE, Solver
from medha.compounding.symbolic import parse_step

EX = Executor()


class NullBackend(LLMBackend):
    name = "null"

    def generate(self, prompt, n, max_tokens, temperature):
        return [Completion("", len(prompt) // 4, 50) for _ in range(n)]


def test_render_program_with_and_without_primitives():
    prog = ("sort", "dedupe", "take(3)", "mul(2)")
    cases = [([3, 1, 3, 2, 5], None), ([9, 9, 0, 4], None)]
    cases = [(xs, run_fast([parse_step(s) for s in prog], xs)) for xs, _ in cases]
    composed = render_program(prog, primitives=True)
    assert "mul(take(dedupe(sort(xs)), 3), 2)" in composed
    assert EX.verify(composed, cases, PRIMITIVE_SOURCE, PRIMITIVE_NAMES).ok
    assert EX.verify(render_program(prog, primitives=False), cases).ok


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    cfg = configure("kaggle", all_leads=True, open_ended=True)
    cfg.cycles, cfg.train_per_cycle, cfg.sealed_per_cycle, cfg.frontier_probe, cfg.depth_cap = 4, 12, 6, 3, 4
    return CACRun(cfg, "cac", 0, tmp_path_factory.mktemp("run"), backend=NullBackend()).run(log=lambda *_: None)


def test_a_run_saves_its_verified_training_solves(record):
    v = record["verified"]
    assert v and all(x["examples"] and x["code"] for x in v)
    assert sum(x["cycle"] <= 4 for x in v) == len(v)
    trained = sum(c["train_solved"] for c in record["cycles"])
    assert len(v) == trained                             # sealed and probe solves never enter the corpus


def test_traces_are_prompts_without_a_library_and_verified_targets(record):
    solver = Solver(NullBackend(), EX, primitives=True)
    traces = traces_from_record(record, solver)
    assert len(traces) == len(record["verified"])
    for t, v in zip(traces, record["verified"]):
        assert str(v["examples"][0][0]) in t.prompt and "take(xs, k)" in t.prompt
        code = t.target.removeprefix("```python\n").removesuffix("```")
        assert EX.verify(code, [tuple(map(list, e)) for e in v["examples"]], PRIMITIVE_SOURCE, PRIMITIVE_NAMES).ok
    rows = corpus_rows(traces, 4, chat=lambda p: f"<user>{p}</user>", eos="<end>")
    assert abs(sum(w for *_, w in rows) - 1.0) < 1e-9 and rows[0][0].startswith("<user>") and rows[0][1].endswith("<end>")


def test_the_gate_uses_a_fresh_stream_of_the_final_world(record):
    gen = final_world(record)
    assert gen.seed == 1000 * record["seed"] + 5 and len(gen.routines) > 8   # grown to the run's last cycle
    assert gen.irreducible == record["config"]["irreducible"]


def test_promotion_needs_a_margin_and_no_lost_depth():
    base = {"overall": 0.30, "by_depth": {2: 0.6, 3: 0.3, 4: 0.0}}
    assert promote(base, {"overall": 0.40, "by_depth": {2: 0.7, 3: 0.4, 4: 0.1}}).promote
    assert not promote(base, {"overall": 0.31, "by_depth": {2: 0.6, 3: 0.33, 4: 0.0}}).promote
    lost = promote(base, {"overall": 0.45, "by_depth": {2: 0.3, 3: 0.75, 4: 0.3}})
    assert not lost.promote and any("depth 2" in r for r in lost.reasons)


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    return LlamaForCausalLM(cfg).eval()


def _encode(s):
    return list(s.encode("utf-8"))[:120]


def test_lora_distillation_learns_the_corpus_and_leaves_the_base_untouched():
    pytest.importorskip("peft")
    base = _tiny_model()
    w0 = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
    rows = [("solve [3, 1] ->", " sort(xs)", 0.5), ("solve [2, 2] ->", " dedupe(xs)", 0.5)]
    lora = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
            "task_type": "CAUSAL_LM"}
    student, rep = ReachPreservingDistiller(base, _encode, kl=0.1, lr=5e-3, steps=60, batch=4, lora=lora).distil(rows)
    assert rep.loss_last < rep.loss_first
    assert torch.equal(student.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight, w0)
    ids = torch.tensor([_encode("solve [3, 1] -> sort(xs)")])
    with student.disable_adapter():
        off = student(input_ids=ids).logits
    on = student(input_ids=ids).logits
    assert not torch.allclose(off, on)                    # the adapters hold the update


def test_full_copy_distillation_still_works_without_peft():
    base = _tiny_model()
    rows = [("solve [3, 1] ->", " sort(xs)", 1.0)]
    student, rep = ReachPreservingDistiller(base, _encode, kl=0.1, lr=5e-3, steps=30, batch=2).distil(rows)
    assert rep.loss_last < rep.loss_first and student is not base
