"""Expert iteration: a CAC run's verified programs become training data, a LoRA student is distilled from them,
and it is promoted only if it beats the base on fresh sealed tasks. Nothing in a real run changed the model's
weights before 9 Dec; compile.py existed but no script called it."""

import dataclasses
import random
from pathlib import Path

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


# ---------------------------------------------------------------- the pilot (rung compile-pilot), 12 Dec

def test_dream_controls_match_the_experience_corpus_in_size_length_and_weight(record):
    from medha.compounding.expert import _length, dream_tasks, dream_traces

    solver = Solver(NullBackend(), EX, primitives=True)
    exp, dreams, tasks = traces_from_record(record, solver), dream_traces(record, solver), dream_tasks(record)
    assert len(exp) == len(dreams) == len(tasks) == len(record["verified"])
    for e, d, t, v in zip(exp, dreams, tasks, record["verified"]):
        assert (e.cycle, e.samples) == (d.cycle, d.samples)           # the same corpus weights
        assert t.depth == _length(v)                                    # the same program length
        code = d.target.removeprefix("```python\n").removesuffix("```")
        assert EX.verify(code, list(t.examples) + list(t.tests), PRIMITIVE_SOURCE, PRIMITIVE_NAMES).ok
        assert str(t.examples[0][0]) in d.prompt and "take(xs, k)" in d.prompt
    assert [t.target for t in exp] != [t.target for t in dreams]


def test_covered_tells_recall_from_generalisation(record):
    from medha.compounding.dsl import Task
    from medha.compounding.expert import covered, split_by

    v = next(x for x in record["verified"] if x.get("program"))
    known = Task("k", (), [tuple(map(list, e)) for e in v["examples"]], [])
    novel = Task("n", (), [([1, 2], [99, 98, 97, 96, 95])], [])          # no list program computes this
    assert covered([known, novel], record) == [True, False]
    s = split_by({"solved": [1, 0, 1]}, [True, False, False])
    assert (s["covered"], s["n_covered"], s["uncovered"], s["n_uncovered"]) == (1.0, 1, 0.5, 2)


def test_pass_at_k_reports_every_task_in_order():
    from medha.compounding.expert import pass_at_k, task_fingerprint
    from medha.compounding.dsl import TaskGenerator

    tasks = TaskGenerator(3).batch([1, 1, 2])
    r = pass_at_k(Solver(NullBackend(), EX, primitives=True), tasks, 2)
    assert r["solved"] == [0, 0, 0] and r["overall"] == 0.0 and set(r["by_depth"]) == {1, 2}
    assert task_fingerprint(tasks) == task_fingerprint(list(tasks))
    assert task_fingerprint(tasks) != task_fingerprint(tasks[:2])


def test_replay_record_is_the_search_alone(tmp_path):
    from medha.compounding.expert import corpus_lengths, replay_record

    rec = replay_record(tmp_path, cycles=2, seed=0)
    assert (tmp_path / "cac__s0.json").exists() and len(rec["cycles"]) == 2
    assert rec["config"]["llm_primitives"] and rec["config"]["irreducible"] and rec["config"]["grammar"] == "growing"
    assert rec["verified"] and sum(corpus_lengths(rec).values()) == len(rec["verified"])


def test_logits_are_computed_only_where_they_are_scored():
    base = _tiny_model()
    a = _encode("solve [3, 1] -> sort(xs)")
    ids = torch.tensor([a, _encode("solve [2, 2] -> dedupe(x")[:len(a) - 1] + [0]])
    sel = torch.zeros(ids.shape[0], ids.shape[1] - 1, dtype=torch.bool)
    sel[0, 5:12], sel[1, 3:9] = True, True
    fast = ReachPreservingDistiller._logits_at(base, ids, sel)
    full = base(input_ids=ids).logits[:, :-1][sel].float()
    assert fast.shape == (int(sel.sum()), 260) and torch.allclose(fast, full, atol=1e-5)


def test_target_only_kl_with_checkpointing_learns_and_leaves_the_base_untouched():
    pytest.importorskip("peft")
    base = _tiny_model()
    w0 = base.model.layers[0].self_attn.q_proj.weight.detach().clone()
    rows = [("solve [3, 1] ->", " sort(xs)", 0.5), ("solve [2, 2] ->", " dedupe(xs)", 0.5)]
    lora = {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
            "task_type": "CAUSAL_LM"}
    student, rep = ReachPreservingDistiller(base, _encode, kl=0.1, lr=5e-3, steps=60, batch=4, lora=lora,
                                            kl_on="target", checkpointing=True).distil(rows)
    assert rep.loss_last < rep.loss_first and rep.history[0][1] == pytest.approx(0.0, abs=1e-5)
    assert torch.equal(student.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight, w0)
    with pytest.raises(ValueError):
        ReachPreservingDistiller(base, _encode, kl_on="prompt")


def test_both_loss_paths_agree_on_every_token():
    """kl_on="all" (the original rule) gives the same first step whichever way the logits are computed."""
    rows = [("solve [3, 1] ->", " sort(xs)", 1.0)]
    reps = []
    for fast in (True, False):
        base = _tiny_model()
        d = ReachPreservingDistiller(base, _encode, kl=0.1, lr=5e-3, steps=1, batch=1)
        if not fast:
            d._logits_at = lambda model, ids, sel: model(input_ids=ids).logits[:, :-1][sel].float()
        reps.append(d.distil(rows)[1])
    assert reps[0].loss_first == pytest.approx(reps[1].loss_first, abs=1e-5)


class _ByteTok:
    """The tokenizer surface HFBackend uses, over bytes (ids 1-256; 0 pads)."""
    chat_template, eos_token, pad_token, pad_token_id, eos_token_id = None, "\x00", "\x00", 0, 0

    def __init__(self):
        self.padding_side = "right"

    def __call__(self, texts, return_tensors="pt", padding=False):
        from transformers import BatchEncoding
        seqs = [[b + 1 for b in t.encode()] for t in ([texts] if isinstance(texts, str) else texts)]
        n, ids, mask = max(map(len, seqs)), [], []
        for s in seqs:
            pad = [0] * (n - len(s))
            left = self.padding_side == "left"
            ids.append(pad + s if left else s + pad)
            mask.append([0] * len(pad) + [1] * len(s) if left else [1] * len(s) + [0] * len(pad))
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})

    def decode(self, ids, skip_special_tokens=True):
        return bytes(int(i) - 1 for i in ids if 0 < int(i) <= 256).decode("utf-8", "replace")


def test_hf_backend_batches_prompts_without_changing_greedy_answers():
    from medha.compounding.backends import HFBackend

    b = HFBackend.from_model(_tiny_model(), _ByteTok())
    prompts = ["solve [3, 1] ->", "x", "a longer prompt than the others"]
    one = b.generate_batch(prompts, 1, 6, 0.0)
    b.prompts_per_call = 2
    many = b.generate_batch(prompts, 1, 6, 0.0)
    assert [[c.text for c in r] for r in one] == [[c.text for c in r] for r in many]
    assert [len(r) for r in many] == [1, 1, 1] and many[1][0].prompt_tokens == 1


def test_a_non_finite_loss_is_skipped_not_applied(monkeypatch):
    """fp16 on a T4 has no loss scaling: one overflow must not poison the adapters."""
    base = _tiny_model()
    rows = [("solve [3, 1] ->", " sort(xs)", 1.0)]
    d = ReachPreservingDistiller(base, _encode, kl=0.1, lr=5e-3, steps=4, batch=1, clip=1.0)
    real, calls = d._logits_at, {"n": 0}

    def flaky(model, ids, sel):
        out = real(model, ids, sel)
        calls["n"] += 1
        return out * float("nan") if calls["n"] == 1 else out    # the first student pass overflows

    d._logits_at = flaky
    student, rep = d.distil(rows)
    assert rep.skipped == 1 and len(rep.history) == 3
    assert all(torch.isfinite(p).all() for p in student.parameters())


# ---------------------------------------------------------------- generations (12 Dec)

def test_a_run_can_continue_the_world_where_the_last_one_ended(tmp_path):
    """world_offset: generation g's run starts its growing world where g-1's ended, and final_world judges a
    student at the world the run reached (offset + cycles - 1 growth steps)."""
    from medha.compounding.dsl import TaskGenerator

    cfg = dataclasses.replace(configure("kaggle", all_leads=True, open_ended=True), backend="vllm", cycles=2,
                              train_per_cycle=4, validation_per_cycle=2, sealed_per_cycle=2, samples=2,
                              admission_samples=1, frontier_probe=0, world_offset=3)
    random.seed(0)
    rec = CACRun(cfg, "cac", 0, tmp_path, backend=NullBackend()).run(log=lambda *_: None)
    assert rec["config"]["world_offset"] == 3
    ref = TaskGenerator(5, grammar="growing", grammar_seed=0, irreducible=True, depth_cap=cfg.depth_cap)
    for _ in range(3 + 2 - 1):
        ref.grow()
    a, b = final_world(rec).batch([2, 3, 4]), ref.batch([2, 3, 4])
    assert [t.examples for t in a] == [t.examples for t in b]


def test_merged_records_keep_every_solve_and_the_last_world():
    from medha.compounding.expert import merge_records

    r1 = {"seed": 0, "config": {"world_offset": 0}, "cycles": [{}, {}],
          "verified": [{"cycle": 1, "depth": 1}, {"cycle": 2, "depth": 2}]}
    r2 = {"seed": 0, "config": {"world_offset": 1}, "cycles": [{}, {}, {}], "verified": [{"cycle": 3, "depth": 4}]}
    m = merge_records([r1, r2])
    assert [v["cycle"] for v in m["verified"]] == [1, 2, 5] and m["config"]["world_offset"] == 1
    assert m["cycles"] is r2["cycles"] and merge_records([r1]) is r1
    assert r1["verified"][0]["cycle"] == 1                      # the inputs are not changed


def test_a_generation_runs_on_the_adapter_the_last_compile_chose(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_cac", Path(__file__).parents[1] / "scripts/run/run_cac.py")
    run_cac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_cac)
    f = tmp_path / "next_adapter.txt"
    assert run_cac.resolve_adapter(str(f), None) is None                  # no file yet: the base
    f.write_text("")
    assert run_cac.resolve_adapter(str(f), None) is None                  # not promoted, nothing before it
    f.write_text("results/compile/g1/adapter\n")
    assert run_cac.resolve_adapter(str(f), None) == "results/compile/g1/adapter"
    assert run_cac.resolve_adapter(None, "x") == "x"
