"""Certified pattern-separated slots (CPS): the certificate must hold exactly, writes must be deletable."""

import torch

from medha.config import WriteConfig
from medha.consolidation import Writer
from medha.utils import model_batch


def _logits(model, pairs):
    with torch.no_grad():
        return model(model_batch(model, pairs).inp)


def test_preserved_prompts_stay_bit_identical(model, world):
    background = world.background_closed()
    before = _logits(model, background)
    writer = Writer.build(WriteConfig(objective="supervised", target="certified", steps=5, cps_siblings=1),
                          model, background=background)
    for _ in range(3):
        writer.write(model, [world.item(*world.new_fact())])
    side = model.memory.side
    assert side is not None and len(side) > 0
    assert torch.equal(_logits(model, background), before)  # exact, not approximately equal


def test_earlier_memories_are_preserved_exactly(model, world):
    writer = Writer.build(WriteConfig(objective="supervised", target="certified", steps=5, cps_siblings=0),
                          model, background=world.background_closed())
    first = world.item(*world.new_fact())
    writer.write(model, [first])
    after_first = _logits(model, first.queries)
    for _ in range(3):
        writer.write(model, [world.item(*world.new_fact())])
    assert torch.equal(_logits(model, first.queries), after_first)


def test_forgetting_a_memory_removes_exactly_its_slots(model, world):
    writer = Writer.build(WriteConfig(objective="supervised", target="certified", steps=5, cps_siblings=0),
                          model, background=world.background_closed())
    writer.write(model, [world.item(*world.new_fact())])
    side = model.memory.side
    n_first = len(side)
    writer.write(model, [world.item(*world.new_fact())])
    removed = side.remove(owner=2)
    assert removed == len(side) - n_first + removed and len(side) == n_first


def test_rollback_restores_the_state_before_side_slots(model, world):
    state = model.mutable_state()
    writer = Writer.build(WriteConfig(objective="supervised", target="certified", steps=5, cps_siblings=0),
                          model, background=world.background_closed())
    writer.write(model, [world.item(*world.new_fact())])
    assert model.memory.side is not None
    model.load_mutable_state(state)
    assert model.memory.side is None
