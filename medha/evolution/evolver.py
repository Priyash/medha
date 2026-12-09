"""The self-evolving sleep cycle: choose what to learn, write it, test it, keep it or undo it.

Every write is a transaction on certified side slots (CPS):
  1. the policy picks verified gaps, highest support first, within a write budget,
  2. the memory is written with only some of its question forms (dream distillation, no labels),
  3. self-test: the model must now answer a question form it was NOT trained on, closed book,
     with the teacher's answer; and the certificate keeps every preserved prompt bit-identical,
  4. pass -> commit, with provenance in a ledger; fail -> delete exactly the slots just added.
Learning progress is measured exactly: the change made by one sleep is the change from masking its slots.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..consolidation import Item
from ..inference import Decoder
from .policy import ConsolidationPolicy


@dataclass
class SleepLog:
    considered: int = 0
    skipped: dict = field(default_factory=dict)    # status -> count
    written: int = 0
    committed: int = 0
    rolled_back: int = 0
    ledger: list = field(default_factory=list)     # (slot owner, subject, episode uids)
    answers: dict = field(default_factory=dict)    # slot owner -> the answer written


class SelfEvolver:
    def __init__(self, model, writer, original, budget: int = 50, check_form: int = -1, seed: int = 0,
                 policy=None):
        """writer: a Writer with a certified target. check_form: the question form held out for self-testing.
        policy: how candidates are triaged (default: label-free teacher agreement; GroundedPolicy for WACS)."""
        self.model, self.writer, self.budget, self.check_form = model, writer, budget, check_form
        self.policy = policy or ConsolidationPolicy(original, model)
        self.reader = Decoder(model)
        self.rng = random.Random(seed)
        self.learned: set[str] = set()

    def sleep(self, episodes) -> SleepLog:
        log = SleepLog()
        cands = [c for c in self.policy.candidates(episodes) if c.subject not in self.learned]
        log.considered = len(cands)
        for c in cands:
            if c.status != "gap":
                log.skipped[c.status] = log.skipped.get(c.status, 0) + 1
                continue
            if log.written >= self.budget:
                log.skipped["budget"] = log.skipped.get("budget", 0) + 1
                continue
            log.written += 1
            if self._transaction(c, log):
                self.learned.add(c.subject)
        return log

    def _transaction(self, c, log) -> bool:
        side_before = len(self.model.memory.side) if self.model.memory.side is not None else 0
        forms = list(c.item.queries)
        held = forms.pop(self.check_form) if len(forms) > 1 else forms[0]
        self.writer.write(self.model, [Item(c.item.context, forms, getattr(c.item, "subject", None))], rng=self.rng)
        side = self.model.memory.side
        owner = int(side.owner.max()) if side is not None and len(side) > side_before else None
        ok = owner is not None and self.reader.answer(held[0])[0] == c.answer
        if ok:
            log.committed += 1
            log.ledger.append((owner, c.subject, [e.uid for e in c.episodes]))
            log.answers[owner] = c.answer
        else:
            if owner is not None:
                self._release(owner)  # exact undo: the model is again what it was before this write
            log.rolled_back += 1
        return ok

    def _release(self, owner: int) -> None:
        release = getattr(self.writer.target, "release", None)
        if release is not None:
            release(self.model, owner)
        elif self.model.memory.side is not None:
            self.model.memory.side.remove(owner)

    def undo(self, log: SleepLog) -> int:
        """Exactly remove everything one sleep committed (used by the safety sentinel's rollback)."""
        for owner, subject, _ in log.ledger:
            self._release(owner)
            self.learned.discard(subject)
        n = len(log.ledger)
        log.rolled_back += n
        log.committed -= n
        return n
