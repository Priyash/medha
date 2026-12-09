"""Certified pattern-separated slots (CPS): the certificate must hold exactly, writes must be deletable."""

import torch

from medha.config import CortexConfig, WriteConfig
from medha.consolidation import Item, Writer
from medha.consolidation.item import QueryRow
from medha.consolidation.targets.certified import CertifiedSlotTarget
from medha.cortex import Cortex
from medha.utils import answer_ids, continuation_batch, model_batch
from medha.world import FactWorld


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


# ----------------------------------------------------------------- subject-keyed memories (cps_key="subject")


def test_subject_positions_point_at_the_subjects_last_token(model):
    tok = model.tokenizer
    rows = [QueryRow("c", "q:abcde>", "wxyz", subject="abcde"), QueryRow("c", "w:abcde=", "wxyz", subject="abcde"),
            QueryRow("c", "q:zzzzz>", "wxyz", subject="abcde"), QueryRow("c", "q:abcde>", "wxyz")]
    b = continuation_batch(model, [r.prompt for r in rows], [answer_ids(tok, r.answer) for r in rows])
    pos = CertifiedSlotTarget._subject_positions(tok, rows, b.inp)
    assert pos[:2] == [7, 7] and pos[2] is None and pos[3] is None      # [BOS] q : a b c d e -> index 7
    assert int(b.inp[0, 7]) == tok.encode("e")[0]


def _held_out_gates(key, n=3, seed=0):
    torch.manual_seed(seed)
    model = Cortex(CortexConfig(d_model=64, n_layer=2, n_head=4, ffn_mult=2.0, max_len=48, mem_slots=64,
                                mem_topk=4)).eval()
    world = FactWorld(seed=seed, n_background=30)
    background = world.background_closed()
    before = _logits(model, background)
    writer = Writer.build(WriteConfig(objective="supervised", target="certified", steps=40, cps_siblings=1,
                                      cps_key=key, cps_context=1), model, background=background)
    opened, reports = 0, []
    tok = model.tokenizer
    for _ in range(n):
        full = world.item(*world.new_fact())
        writer.write(model, [Item(full.context, full.queries[:2], full.subject)])   # the third form is held out
        reports.append(writer.target.report())
        p, a = full.queries[2]
        b = continuation_batch(model, [p], [answer_ids(tok, a)])
        with torch.no_grad(), model.record_slots() as mem:
            model(b.inp)
        side = model.memory.side
        mine = (side.owner == side.owner.max()) & (side.stage == 1)
        opened += bool(side.gates(mem.last_q)[0][:, mine].sum() > 0)
    return model, opened, reports, torch.equal(_logits(model, background), before)


def test_a_subject_gate_opens_under_a_phrasing_it_was_never_taught():
    """Lab model, two phrasings taught, the third held out: the answer-start gate never opens there (0/3), the
    subject gate always does (3/3). The certificate holds either way, and subject gates never emit anything."""
    _, opened_answer, rep_a, exact_a = _held_out_gates("answer")
    model, opened_subject, rep_s, exact_s = _held_out_gates("subject")
    assert opened_answer == 0 and opened_subject == 3
    assert exact_a and exact_s                                            # preserved outputs bit-identical
    assert {r["gate_at"] for r in rep_s} == {"subject"} and {r["gate_at"] for r in rep_a} == {"answer"}
    side = model.memory.side
    assert torch.equal(side.values[side.stage == 1], torch.zeros_like(side.values[side.stage == 1]))


def test_rows_without_a_subject_fall_back_to_the_answer_key(model, world):
    writer = Writer.build(WriteConfig(objective="supervised", target="certified", steps=5, cps_siblings=0,
                                      cps_key="subject"), model, background=world.background_closed())
    full = world.item(*world.new_fact())
    writer.write(model, [Item(full.context, full.queries)])               # no subject
    assert writer.target.report()["gate_at"] == "answer"
    writer.write(model, [world.item(*world.new_fact())])                  # FactWorld names its subject
    assert writer.target.report()["gate_at"] == "subject"
