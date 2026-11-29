import random

import torch

from medha.config import WriteConfig
from medha.consolidation import Writer
from medha.cortex import SlotOverlay
from medha.inference import Decoder


def _item(world):
    return world.item(*world.new_fact())


def test_supervised_full_write_learns_a_fact(model, world):
    item = _item(world)
    w = Writer.build(WriteConfig(objective="supervised", target="full", steps=60, lr=1e-2, anchor_weight=0), model)
    rep = w.write(model, [item], rng=random.Random(0))
    assert rep["loss_last"] < rep["loss_first"]


def test_sparse_write_changes_only_selected_slots(model, world):
    item = _item(world)
    before = model.memory.values.detach().clone()
    other = {n: p.detach().clone() for n, p in model.named_parameters() if not n.endswith("mem.values")}
    w = Writer.build(WriteConfig(objective="supervised", target="sparse", steps=5, topt=3, anchor_weight=0), model)
    w.write(model, [item], rng=random.Random(0))
    changed_rows = int(((model.memory.values.detach() - before).abs().sum(1) > 0).sum())
    assert 0 < changed_rows <= 3
    for n, p in model.named_parameters():
        if n in other:
            assert torch.equal(p.detach(), other[n]), n


def test_overlay_write_leaves_shared_model_untouched(model, world):
    item = _item(world)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    ov = SlotOverlay(model)
    w = Writer.build(WriteConfig(objective="dream", target="overlay", steps=3, topt=4, anchor_weight=0), model, overlay=ov)
    w.write(model, [item], rng=random.Random(0))
    for k, v in model.state_dict().items():
        assert torch.equal(v, state[k]), k
    assert ov.rows_used() > 0


def test_dream_write_with_anchor_and_replay_runs(model, world):
    items = [_item(world) for _ in range(3)]
    background = world.background_closed(5)
    w = Writer.build(WriteConfig(objective="dream", target="sparse", steps=2, replay="weakest", replay_candidates=1),
                     model, background=background)
    rep = w.write(model, [items[2]], replay_pool=items[:2], rng=random.Random(0))
    assert "loss_last" in rep


def test_decoder_generate_and_evaluate(model, world):
    d = Decoder(model)
    outs = d.generate(["q:abc>", "w:de="], max_new=4)
    assert len(outs) == 2 and all(len(o) <= 4 for o in outs)
    acc = d.evaluate(world.background_closed(2))
    assert 0.0 <= acc <= 1.0
