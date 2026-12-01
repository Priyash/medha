"""The challenger: Medha proposes its own tasks (Layer 3 curiosity; the missing piece of self-evolution).

Built from what the evidence supports:
  * regret-curated edits (ACCEL, PLR-perp): keep an archive of self-made tasks scored by REGRET
    (solvable with the amplified wake search but not by the deployed solver: learnable, not yet learned);
    sample by score mixed with staleness; make new tasks by EDITING high-regret ones.
  * the encoding grows with the library (Enhanced POET): edits use the current certified vocabulary, so
    the space of expressible tasks grows as Medha learns. Freezing the encoding is the control.
  * observer-relative novelty (Hughes et al.): a proposal is kept only if its behaviour on fixed probe
    inputs differs from every archived task (novel) and the wake search can solve it (learnable).
  * ANNECS (Enhanced POET): accumulated number of novel tasks created and later solved by the deployed
    solver; a growing ANNECS is the open-endedness signal.
Every task is self-made with a known program, so its ground truth is execution (WACS tier A).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Proposal:
    program: tuple            # symbol names; ground truth by execution
    signature: tuple          # behaviour on the probe inputs (novelty key)
    regret: float = 0.0
    born: int = 0
    last_seen: int = 0
    solved_deployed: bool = False


class Challenger:
    def __init__(self, run, probes, seed: int = 0, staleness: float = 0.3, temperature: float = 0.5,
                 max_archive: int = 500):
        """run(program, xs) -> output (executes symbol names; raises on failure)."""
        self.run, self.probes = run, [list(p) for p in probes]
        self.rng, self.staleness, self.temperature = random.Random(seed), staleness, temperature
        self.archive: dict[tuple, Proposal] = {}
        self.max_archive, self.step = max_archive, 0
        self.annecs = 0

    def signature(self, program) -> tuple | None:
        out = []
        for x in self.probes:
            try:
                out.append(repr(self.run(program, list(x))))
            except Exception:  # noqa: BLE001
                return None
        return tuple(out)

    def _sample_parent(self):
        if not self.archive:
            return None
        items = sorted(self.archive.values(), key=lambda p: -p.regret)
        ranks = [1 / (i + 1) ** (1 / self.temperature) for i in range(len(items))]
        stale = [self.step - p.last_seen + 1 for p in items]
        w = [(1 - self.staleness) * r / sum(ranks) + self.staleness * s / sum(stale) for r, s in zip(ranks, stale)]
        p = self.rng.choices(items, w)[0]
        p.last_seen = self.step
        return p

    def edit(self, program, vocab, max_len: int = 6) -> tuple:
        prog, op = list(program), self.rng.random()
        if not prog or op < 0.5:
            prog.append(self.rng.choice(vocab))
        elif op < 0.8:
            prog[self.rng.randrange(len(prog))] = self.rng.choice(vocab)
        elif len(prog) > 1:
            del prog[self.rng.randrange(len(prog))]
        return tuple(prog[:max_len])

    def propose(self, n: int, vocab, seeds=(), random_edits: bool = False) -> list[tuple]:
        """n novel programs. Parents: high-regret archive tasks (or seeds / random when the archive is empty,
        or uniformly at random when random_edits: the control)."""
        self.step += 1
        out, tries = [], 0
        while len(out) < n and tries < 50 * n:
            tries += 1
            if random_edits or not self.archive:
                base = self.rng.choice(list(seeds)) if seeds else ()
            else:
                base = self._sample_parent().program
            prog = self.edit(base, vocab)
            sig = self.signature(prog)
            if sig is None or sig in self.archive or any(sig == self.signature(p) for p in out):
                continue
            out.append(prog)
        return out

    def record(self, program, solved_wake: bool, solved_deployed: bool) -> None:
        """Regret = learnable-but-not-learned. Only learnable tasks enter the archive."""
        sig = self.signature(program)
        if sig is None or not solved_wake:
            return
        prev = self.archive.get(sig)
        p = prev or Proposal(tuple(program), sig, born=self.step, last_seen=self.step)
        p.regret = 0.0 if solved_deployed else 1.0
        if solved_deployed and not p.solved_deployed:
            p.solved_deployed = True
            self.annecs += 1
        self.archive[sig] = p
        if len(self.archive) > self.max_archive:  # drop the least useful (low regret, stale)
            worst = min(self.archive.values(), key=lambda q: (q.regret, q.last_seen))
            del self.archive[worst.signature]
