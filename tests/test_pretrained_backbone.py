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
    """Plumbing for scripts/validate_at_scale.py: the bench must run, record and summarise.
    (A random model knows no facts, so only the shape of the result is checked here.)"""
    from medha.experiments.pretrained_stream import PretrainedScaleBench

    def load():
        return PretrainedCortex(tiny_qwen(), HFTokenizer(ByteHF()),
                                PretrainedConfig(model_id="tiny-random", mem_slots=256, mem_topk=4, max_len=96))

    bench = PretrainedScaleBench(load, "tiny-random", n_writes=2, eval_every=2, out=tmp_path)
    res = bench.facts("cps-sft", 0)
    assert res.final["writes"] == 2 and 0.0 <= res.final["retention"] <= 1.0
    assert (tmp_path / "facts__cps-sft__s0.json").exists()
