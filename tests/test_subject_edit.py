"""Certified subject edits (medha/consolidation/targets/subject_edit.py) on a tiny Llama with a byte tokenizer:
the certificate (protected texts' outputs do not move), the edit (the taught prompts learn their answer),
sequential safety (a later edit does not move an earlier fact), exact rollback, and the capacity guard."""

from types import SimpleNamespace

import pytest
import torch

tokenizers = pytest.importorskip("tokenizers")

from medha.consolidation.targets.subject_edit import SubjectEditWriter  # noqa: E402
from medha.consolidation.item import Item  # noqa: E402


def _tok():
    from transformers import PreTrainedTokenizerFast

    vocab = {chr(i) if 32 <= i < 127 else f"<0x{i:02X}>": i for i in range(256)}
    vocab.update({"<pad>": 256, "<eos>": 257, "<unk>": 258})
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    t.decoder = tokenizers.decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def _cortex(ff=256, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    lm = LlamaForCausalLM(LlamaConfig(vocab_size=260, hidden_size=32, intermediate_size=ff, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, pad_token_id=256))
    # a random output layer this small caps every logit near 0.6 (NLL can't go below ~4.9 for 260 tokens): scale
    # it so a confident answer is reachable, as it is in a trained model
    lm.lm_head.weight.data.mul_(30)
    return SimpleNamespace(lm=lm.eval(), tokenizer=_tok())


BACKGROUND = [("The sky is", " blue"), ("Water is", " wet"), ("", "the quick brown fox")]
FACT = Item("Zorb's capital is Qa.", [("Zorb's capital is", " Qa"), ("The capital of Zorb is", " Qa")], "Zorb")
OTHER = Item("Mip's capital is Te.", [("Mip's capital is", " Te"), ("The capital of Mip is", " Te")], "Mip")


@torch.no_grad()
def logits(c, text):
    return c.lm(input_ids=torch.tensor([c.tokenizer(text, add_special_tokens=False)["input_ids"]])).logits[0]


def test_the_subject_position_is_its_last_token():
    w = SubjectEditWriter(_cortex(), background=[])
    assert w.subject_position("Zorb's capital is", "Zorb") == 3          # "Z o r b" -> index 3
    assert w.subject_position("The capital of Zorb is", "Zorb") == 18
    assert w.subject_position("no subject here", "Zorb") == len("no subject here") - 1


# A random model's attention does not carry a subject's attributes to a later position (a trained one does: that is
# what the edit relies on, and only a pretrained model can test it). Here the prompts end on the subject, so the
# edit at the subject's last token acts on the next-token prediction directly: the mechanics, not generalisation.
ENDS = Item("Zorb is Q.", [("Zorb", "Q"), ("The capital of Zorb", "Q")], "Zorb")


def _moved(c, before):
    return max(float((logits(c, t) - ref).abs().max()) for t, ref in before.items())


def test_an_edit_teaches_its_fact_and_certifies_the_protected_texts():
    """Unchanged in exact arithmetic; in fp32 only rounding remains, far below the same edit without the
    null-space projection (plain ROME)."""
    c = _cortex()
    before = {p + a: logits(c, p + a) for p, a in BACKGROUND}
    w = SubjectEditWriter(c, background=BACKGROUND, steps=40, clamp=1e9)
    rep = w.write(c, [ENDS])
    assert rep["written"] and rep["loss_last"] < 0.5 * rep["loss_first"] and rep["layer"] == 1
    certified = _moved(c, before)
    plain = _cortex()
    w2 = SubjectEditWriter(plain, background=BACKGROUND, steps=40, clamp=1e9)
    w2.basis = w2.basis[:, :0]                 # no protected directions: plain ROME
    w2._refresh_basis = lambda: None
    w2.write(plain, [ENDS])
    uncertified = _moved(plain, before)
    assert certified < 1e-2 and certified * 100 < uncertified, (certified, uncertified)   # 0.003 vs 18.9


def test_a_later_edit_does_not_move_an_earlier_fact_and_rollback_is_exact():
    c = _cortex()
    w0 = c.lm.model.layers[1].mlp.down_proj.weight.detach().clone()
    w = SubjectEditWriter(c, background=BACKGROUND, steps=30)
    assert w.write(c, [FACT], owner="zorb")["written"]
    taught = {p + a: logits(c, p + a) for p, a in FACT.queries}
    assert w.write(c, [OTHER], owner="mip")["written"]
    for text, ref in taught.items():          # the first fact's own keys were protected from the second edit
        assert torch.allclose(logits(c, text), ref, atol=2e-3), text
    assert w.release("mip") == 1
    for text, ref in taught.items():
        assert torch.allclose(logits(c, text), ref, atol=1e-6)
    assert w.release("zorb") == 1 and w.release("nobody") == 0
    assert torch.equal(c.lm.model.layers[1].mlp.down_proj.weight, w0)  # bit for bit


def test_no_room_when_the_protected_keys_span_the_layer():
    c = _cortex(ff=16)
    text = [("", "abcdefghijklmnopqrstuvwxyz " * 4)]          # far more independent keys than 16 dimensions
    w = SubjectEditWriter(c, background=text, steps=2)
    rep = w.write(c, [FACT])
    assert rep["written"] is False and rep["reason"] == "no room"
    assert not w.edits


def test_the_model_itself_is_never_trained():
    c = _cortex()
    SubjectEditWriter(c, background=BACKGROUND, steps=2).write(c, [FACT])
    assert not any(p.requires_grad for p in c.lm.parameters())


def test_it_works_through_medhas_tokenizer_wrapper():
    """A PretrainedCortex carries Medha's HFTokenizer (encode/decode/pad), not a Hugging Face tokenizer."""
    from medha.cortex.pretrained import HFTokenizer

    c = _cortex()
    c.tokenizer = HFTokenizer(c.tokenizer)
    w = SubjectEditWriter(c, background=BACKGROUND, steps=3)
    assert w.subject_position("The capital of Zorb is", "Zorb") == 18 and w._pad == 256
    assert w.write(c, [FACT])["written"]
