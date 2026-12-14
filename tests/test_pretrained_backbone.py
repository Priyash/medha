"""The retrofitted memory layer on a (tiny, randomly initialised) Hugging Face model."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from medha.config import WriteConfig  # noqa: E402
from medha.consolidation import Item, Writer  # noqa: E402
from medha.cortex.pretrained import HFTokenizer, PretrainedConfig, PretrainedCortex  # noqa: E402
from medha.inference import Decoder  # noqa: E402


class ByteHF:
    """Stands in for a Hugging Face tokenizer offline: bytes 0-255, specials 256-258."""

    bos_token_id, eos_token_id, pad_token_id = 256, 257, 258

    def __len__(self):
        return 300

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def tiny_qwen():
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture
def cortex():
    from medha.cortex.pretrained import HFTokenizer

    return PretrainedCortex(tiny_qwen(), HFTokenizer(ByteHF()), PretrainedConfig(mem_slots=256, mem_topk=4, max_len=64))


def test_retrofit_starts_as_exact_noop(cortex):
    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        assert torch.allclose(cortex(x), cortex.lm(input_ids=x).logits.float(), atol=1e-6)


def test_frozen_copy_shares_base_but_not_memory(cortex):
    twin = cortex.frozen_copy()
    assert twin.lm is cortex.lm and twin.mem is not cortex.mem
    with torch.no_grad():
        cortex.mem.values.add_(1.0)
    x = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        assert not torch.allclose(cortex(x), twin(x))
        assert torch.allclose(twin(x), cortex.lm(input_ids=x).logits.float(), atol=1e-6)


def test_snapshot_holds_only_the_memory_layer(cortex):
    state = cortex.mutable_state()
    assert state and all(k.startswith("mem.") for k in state)
    assert sum(v.numel() for v in state.values()) < cortex.base_params()


def test_sleep_write_changes_only_memory_slots(cortex):
    cortex.mem.bg_total += 1  # pretend background usage was recorded
    base = {n: p.clone() for n, p in cortex.lm.named_parameters()}
    writer = Writer.build(WriteConfig(objective="dream", target="sparse", steps=3, samples_per_query=1, max_new=4),
                          cortex, background=[("q:aa>", "bb")])
    writer.write(cortex, [Item("kkkkk>vvvv;", [("q:kkkkk>", "vvvv")])])
    assert all(torch.equal(p, base[n]) for n, p in cortex.lm.named_parameters())
    assert cortex.mem.values.abs().sum() > 0
    text, conf = Decoder(cortex).answer("q:kkkkk>", max_new=4)
    assert isinstance(text, str) and 0.0 <= conf <= 1.0


def test_scale_bench_runs_end_to_end_on_a_tiny_random_model(tmp_path):
    """Plumbing for scripts/run/validate_at_scale.py: the bench must run, record and summarise.
    (A random model knows no facts, so only the shape of the result is checked here.)"""
    from medha.experiments.pretrained_stream import PretrainedScaleBench

    def load():
        return PretrainedCortex(tiny_qwen(), HFTokenizer(ByteHF()),
                                PretrainedConfig(model_id="tiny-random", mem_slots=256, mem_topk=4, max_len=96))

    bench = PretrainedScaleBench(load, "tiny-random", n_writes=2, eval_every=2, out=tmp_path)
    res = bench.facts("cps-sft", 0)
    assert res.final["writes"] == 2 and 0.0 <= res.final["retention"] <= 1.0
    assert (tmp_path / "facts__cps-sft__s0.json").exists()


def _tiny_cortex():
    return PretrainedCortex(tiny_qwen(), HFTokenizer(ByteHF()),
                            PretrainedConfig(model_id="tiny-random", mem_slots=256, mem_topk=4, max_len=96))


def test_decoder_correct_is_evaluate_per_pair():
    """Per-pair exact match comes from the same batches as the score, so flips and scores agree."""
    dec = Decoder(_tiny_cortex())
    pairs = [("ab", "c"), ("hello", " w"), ("x", "yz"), ("The capital of A is", " B")]
    hits = dec.correct(pairs, batch=3)
    assert len(hits) == 4 and all(isinstance(h, bool) for h in hits)
    assert dec.evaluate(pairs, batch=3) == sum(hits) / 4


def test_fair_lora_baseline_replays_background_stops_early_and_tunes_on_validation_only():
    pytest.importorskip("peft")
    from medha.experiments.pretrained_stream import LoRAReplayBaseline, NaturalFacts, bank_text

    model = _tiny_cortex()
    bank = [("The capital of A is", " B")]
    lora = LoRAReplayBaseline(model, background=bank + bank_text(), max_steps=10, seed=0)
    seen = []
    real = lora.rng.sample
    lora.rng.sample = lambda pop, k: (seen.append(list(pop)), real(pop, k))[1]
    gen = NaturalFacts(1)
    item = gen.item(*gen.fact())
    rep = lora.write(item, [])
    assert 0 <= rep["steps"] <= 10 and "loss_first" in rep
    assert any(bank[0] in pop for pop in seen), "the protected background must be replayed"
    # the stopping check runs before the first step: a fact already answered costs no training at all
    lora.reader.evaluate = lambda pairs: 1.0
    assert lora.write(item, [])["steps"] == 0
    del lora.reader.evaluate
    # tuning: every learning rate tried from the untouched adapter, which is restored afterwards (the base model)
    lora.rng.sample = real
    out = lora.tune([gen.item(*gen.fact()) for _ in range(2)], bank, bank_text())
    assert [t["lr"] for t in out["trials"]] == list(LoRAReplayBaseline.LRS) and out["lr"] in LoRAReplayBaseline.LRS
    after = {n: p for n, p in model.lm.named_parameters() if p.requires_grad}
    assert after and all(torch.equal(lora._init[n], after[n]) for n in lora._init)


def test_facts_bench_records_a_same_way_base_and_every_write(tmp_path):
    from medha.experiments.pretrained_stream import PretrainedScaleBench

    bench = PretrainedScaleBench(_tiny_cortex, "tiny-random", n_writes=2, eval_every=1, out=tmp_path)
    res = bench.facts("cps-sft", 0)
    assert "base_known_held_out" in res.notes and "base_known_bank" in res.notes
    assert [w["write"] for w in res.writes] == [1, 2]
    w = res.writes[0]
    assert len(w["phrasings"]) == 2 and w["learned"] == all(w["phrasings"])      # two taught phrasings
    assert isinstance(w["new_phrasing"], bool)                                   # and one it never saw
    assert {"slots_added", "offsets_uncovered", "subject_gate", "steps"} <= set(w)
    assert {"held_out_damage", "bank_damage", "forgotten", "generalisation", "generalisation_of_learned"} <= set(res.final)


def test_cse_comparison_teaches_both_arms_the_same_forms(tmp_path, monkeypatch):
    """Until 9 Dec consolidate-everything was taught all three question forms and scored on them, while CSE was
    taught two and needed the third: "41% vs 0%" mostly measured teaching the test phrasing."""
    from medha.experiments import pretrained_stream as ps

    seen, configs = [], []

    class Stub:
        original = None

        def write(self, model, items, rng=None):
            seen.extend(items)

    monkeypatch.setattr(ps.Writer, "build", staticmethod(lambda cfg, model, background=(): configs.append(cfg) or Stub()))
    bench = ps.PretrainedScaleBench(_tiny_cortex, "tiny-random", out=tmp_path, cps={"cps_context": 1})
    res = bench.evolve("stream", 0, budget=5)
    assert len(seen) == 5 and all(len(it.queries) == 2 for it in seen)       # the third form is held out
    assert {"true_learned_taught", "true_learned_heldout", "true_learned"} <= set(res.final)
    assert configs and configs[0].cps_context == 1                          # --cps-context reaches the writer


def test_every_cps_write_reports_phrasings_left_without_a_gate(tmp_path):
    """A phrasing whose own gate key was rejected used to be gated by another phrasing's key that never fired
    for it: its slots could not open and nothing said why. Now it takes the unconditional path and is counted."""
    from medha.experiments.pretrained_stream import PretrainedScaleBench

    res = PretrainedScaleBench(_tiny_cortex, "tiny-random", n_writes=2, eval_every=2, out=tmp_path).facts("cps", 0)
    assert all("gate_missing" in w and w["gate_missing"] >= 0 for w in res.writes)
