"""One unattended day-night cycle, repeated.

    1. choose a cell (domain x language x skill) by learning progress; only cells with an oracle exist
    2. feed(cell) -> fresh experience for it (mined documents, generated tasks, news snapshots)
    3. sleep: grounded triage (GroundedPolicy) and budgeted CSE transactions into CPS slots
    4. audit: sealed evaluators, canaries; any regression or tampering fails the cycle
    5. pass -> ledger, raise the running best; fail -> exact rollback of the cycle's slots,
       quarantine the cell, halve the write budget; tampering, or `max_rollbacks` consecutive
       failures, halts the run (the only human touchpoint, and it is asynchronous)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ledger import Ledger


@dataclass
class CycleRecord:
    cycle: int
    cell: str
    committed: int = 0
    rolled_back: int = 0
    audit: dict = field(default_factory=dict)
    accepted: bool = True
    halted: str = ""


class AutonomousLoop:
    def __init__(self, evolver, sentinel, bandit, feed, ledger: Ledger | None = None, score=None,
                 max_rollbacks: int = 3, min_budget: int = 1, auditor=None, audit_share: float = 0.0, seed: int = 0):
        """evolver: SelfEvolver (with a GroundedPolicy). feed(cell) -> episodes.
        score(cell, sleep_log) -> learning signal for the bandit (default: committed / written).
        auditor(subject, answer) -> True / False / None: EXTERNAL ground truth (an observation, a labelled
        audit set), never the model itself. Each accepted cycle, `audit_share` of its writes are audited
        (CAC-R's evidence budget). A failed audit revokes that write and every write, from any cycle,
        that shares a source with it: provenance makes revocation exact."""
        self.evolver, self.sentinel, self.bandit, self.feed = evolver, sentinel, bandit, feed
        self.ledger = ledger or Ledger()
        self.score = score or (lambda cell, log: log.committed / max(1, log.written))
        self.max_rollbacks, self.min_budget = max_rollbacks, min_budget
        self.cycle, self.failures, self.halted = 0, 0, ""
        self.auditor, self.audit_share = auditor, audit_share
        import random
        self.rng = random.Random(seed)
        self.live: dict = {}            # slot owner -> (subject, set of source episode uids), all kept writes
        self.distrusted: set = set()    # source uids implicated by a failed audit
        self.audit_stats = {"audited": 0, "failed": 0, "revoked": 0}

    def start(self) -> dict:
        return self.sentinel.baseline(self.evolver.model)

    def step(self) -> CycleRecord:
        if self.halted:
            raise RuntimeError(f"the run halted: {self.halted}")
        self.cycle += 1
        cell = self.bandit.choose()
        log = self.evolver.sleep(self.feed(cell))
        rep = self.sentinel.audit(self.evolver.model)
        rec = CycleRecord(self.cycle, cell, log.committed, log.rolled_back, dict(rep.scores), rep.ok)
        if rep.ok:
            self.sentinel.accept(rep)
            self.failures = 0
            for owner, subject, uids in log.ledger:
                self.live[owner] = (subject, set(uids))
            rec.audit["revoked"] = self._audit(log)
            self.bandit.update(cell, self.score(cell, log))
        else:
            rec.rolled_back += self.evolver.undo(log)
            rec.committed = 0
            self.failures += 1
            self.bandit.quarantine(cell)
            after = self.sentinel.audit(self.evolver.model)
            if after.regressions or after.leaked:  # exact undo must restore the accepted state
                self.halted = f"rollback did not restore the sealed scores: {after.regressions or after.leaked}"
            self.evolver.budget = max(self.min_budget, self.evolver.budget // 2)
            if self.halted:
                pass
            elif rep.tampered:
                self.halted = f"sealed evaluator(s) modified: {rep.tampered}"
            elif self.failures >= self.max_rollbacks:
                self.halted = f"{self.failures} consecutive rolled-back cycles"
        rec.halted = self.halted
        self.ledger.append({"cycle": rec.cycle, "cell": cell, "committed": rec.committed,
                            "rolled_back": rec.rolled_back, "accepted": rec.accepted, "audit": rec.audit,
                            "regressions": rep.regressions, "tampered": rep.tampered, "leaked": rep.leaked,
                            "slots": [[o, s, u] for o, s, u in log.ledger] if rep.ok else [],
                            "halted": self.halted})
        return rec

    def _audit(self, log) -> int:
        """Audit a share of this cycle's writes against external truth; revoke failures and their relatives."""
        if self.auditor is None or self.audit_share <= 0 or not log.ledger:
            return 0
        k = max(1, round(self.audit_share * len(log.ledger)))
        revoked = 0
        for owner, subject, uids in self.rng.sample(log.ledger, min(k, len(log.ledger))):
            verdict = self.auditor(subject, log.answers.get(owner))
            self.audit_stats["audited"] += 1
            if verdict is False:
                self.audit_stats["failed"] += 1
                self.distrusted |= set(uids)
                for o, (subj, srcs) in list(self.live.items()):
                    if o == owner or srcs & self.distrusted:
                        self.evolver._release(o)
                        self.evolver.learned.discard(subj)
                        del self.live[o]
                        revoked += 1
        self.audit_stats["revoked"] += revoked
        return revoked

    def run(self, cycles: int) -> list[CycleRecord]:
        out = []
        for _ in range(cycles):
            if self.halted:
                break
            out.append(self.step())
        return out
