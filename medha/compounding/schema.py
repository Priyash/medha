"""Schema-consistency routing (Literature sweep 2k, Lead 2): two speeds of consolidation.

Tse et al. (2007): with a schema in place, new associations consolidate in one trial. McClelland,
McNaughton & Lampinen (2020): what projects onto known dimensions is learned fast without interleaving;
a NEW dimension needs slow, interleaved learning. So each verified item is scored by how much of its
description length the current library already explains:

    consistency(rho) = (DL(rho | base) - DL(rho | L)) / DL(rho | base)          in [0, 1)

High consistency -> the fast route (straight into the compile corpus). Low consistency -> the slow route:
held exactly in a CPS-style side store (bit-identical elsewhere) and replayed, interleaved with its most
similar consolidated items, for `replay_cycles` compile cycles before it graduates. Absorption compute is
scaled to the measured arrival of low-consistency items (CAC-R: absorption must keep pace with arrival).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .mdl import Library


def consistency(program: tuple, lib: Library, train) -> float:
    base = Library(lib.base, lam=lib.lam, c_aic=lib.c_aic)
    b = base.corpus_dl(base.code(train), [program])[0]
    a = lib.corpus_dl(lib.code(train), [program])[0]
    return max(0.0, (b - a) / b) if b > 0 else 0.0


def similarity(a: tuple, b: tuple) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


@dataclass
class Pending:
    item: object
    program: tuple
    since: int
    replays: int = 0


@dataclass
class SchemaRouter:
    threshold: float = 0.3
    replay_cycles: int = 3
    neighbours: int = 2
    pending: list = field(default_factory=list)
    consolidated: list = field(default_factory=list)     # (item, program) already in the fast route
    arrivals: list = field(default_factory=list)         # low-consistency arrivals per cycle

    def route(self, items, lib: Library, train, cycle: int) -> dict:
        """items: [(item, program)]. Returns {'fast': [...], 'slow': [...], 'scores': [...]}."""
        fast, slow, scores = [], [], []
        for item, prog in items:
            c = consistency(prog, lib, train)
            scores.append(c)
            if c >= self.threshold:
                fast.append(item)
                self.consolidated.append((item, prog))
            else:
                slow.append(item)
                self.pending.append(Pending(item, prog, cycle))
        self.arrivals.append(len(slow))
        return {"fast": fast, "slow": slow, "scores": scores}

    def replay_batch(self) -> list:
        """This cycle's interleaved replay: each pending item with its most similar consolidated items.
        Items that have been replayed `replay_cycles` times graduate to the consolidated set."""
        batch, still = [], []
        for p in self.pending:
            near = sorted(self.consolidated, key=lambda ip: -similarity(p.program, ip[1]))[: self.neighbours]
            batch += [p.item] + [i for i, _ in near]
            p.replays += 1
            if p.replays >= self.replay_cycles:
                self.consolidated.append((p.item, p.program))
            else:
                still.append(p)
        self.pending = still
        return batch

    def absorption_budget(self, base_budget: int, window: int = 3) -> int:
        """Scale absorption compute with the recent arrival rate of new-dimension items."""
        recent = self.arrivals[-window:]
        if not recent:
            return base_budget
        rate = sum(recent) / len(recent)
        backlog = len(self.pending)
        return max(base_budget, round(base_budget * (1 + (rate + backlog) / max(1, base_budget))))
