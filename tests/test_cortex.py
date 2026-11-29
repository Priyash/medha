import torch

from medha.cortex import LoRAAdapter, SlotOverlay, activate
from medha.tokenizer import decode, encode


def test_tokenizer_roundtrips_any_language():
    for text in ["hello", "আমি বাংলায় কথা বলি", "नमस्ते", "x = 1 + 2"]:
        assert decode(encode(text)) == text


def test_forward_shapes(model, cfg):
    x = torch.randint(0, 256, (2, 10))
    assert model(x).shape == (2, 10, cfg.vocab_size)


def test_new_adapter_and_overlay_change_nothing(model):
    x = torch.randint(0, 256, (2, 10))
    base = model(x)
    with activate(model, LoRAAdapter(model, 4), SlotOverlay(model)):
        assert torch.allclose(model(x), base, atol=1e-6)


def test_lora_merge_is_exact(model):
    x = torch.randint(0, 256, (2, 10))
    ad = LoRAAdapter(model, 4)
    with torch.no_grad():
        for b in ad.B.values():
            b.normal_(0, 0.05)
    with activate(model, ad):
        with_adapter = model(x)
    ad.merge_into(model)
    assert torch.allclose(model(x), with_adapter, atol=1e-4)


def test_lora_absorb_is_exact_when_rank_allows(model):
    small, big = LoRAAdapter(model, 2), LoRAAdapter(model, 8)
    with torch.no_grad():
        for b in small.B.values():
            b.normal_(0, 0.05)
        for b in big.B.values():
            b.zero_()
    x = torch.randint(0, 256, (2, 10))
    with activate(model, small):
        ref = model(x)
    big.absorb(small)
    with activate(model, big):
        assert torch.allclose(model(x), ref, atol=1e-4)


def test_overlay_only_affects_its_owner(model):
    x = torch.randint(0, 256, (2, 10))
    base = model(x)
    ov = SlotOverlay(model)
    with torch.no_grad():
        ov.delta.normal_(0, 1.0)
    with activate(model, ov):
        assert not torch.allclose(model(x), base)
    assert torch.allclose(model(x), base)


def test_elastic_width_and_thinking_passes_run(model, cfg):
    x = torch.randint(0, 256, (2, 10))
    assert model(x, width=0.5).shape == (2, 10, cfg.vocab_size)
    assert model(x, think_steps=3).shape == (2, 10, cfg.vocab_size)


def test_slot_selection_prefers_rare_slots(model):
    mem = model.memory
    mem.bg_counts[:] = 1000.0
    mem.bg_counts[5] = 0.0
    mem.bg_total.fill_(64000.0)
    idx = torch.tensor([[[5, 1, 2, 3]]])
    chosen = mem.select_slots(idx, torch.ones(1, 1), topt=1)
    assert chosen.tolist() == [5]
