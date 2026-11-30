"""The source-coding guardrail, measured: is there latent structure in this task stream worth mining?

Fit certified compression on training programs, measure the held-out compression ratio, and compare
it with a NULL stream that has the same symbol frequencies and lengths but independent symbols
(a shuffle across programs). Mine only if the structured ratio beats the null with a bootstrap lower
bound > 0. Otherwise a library could only memorise, and would pay its description length for nothing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .mdl import Library, compress


def shuffled_null(seqs, seed: int = 0) -> list[tuple]:
    rng = random.Random(seed)
    pool = [s for seq in seqs for s in seq]
    rng.shuffle(pool)
    out, i = [], 0
    for seq in seqs:
        out.append(tuple(pool[i:i + len(seq)]))
        i += len(seq)
    return out


@dataclass
class ProbeResult:
    mine: bool
    ratio: float
    null_ratio: float
    lower: float
    abstractions: list


class StreamCompressibilityProbe:
    def __init__(self, base_vocab, n_boot: int = 300, seed: int = 0, lam: float = 2.0):
        self.base, self.n_boot, self.seed, self.lam = set(base_vocab), n_boot, seed, lam

    def _ratio_parts(self, train, heldout):
        lib, admitted = compress(train, heldout, self.base, lam=self.lam, n_boot=self.n_boot)
        base = Library(self.base)
        b = base.corpus_dl(base.code(train), heldout)
        a = lib.corpus_dl(lib.code(train), heldout)
        return b, a, lib.cost(), admitted

    def decide(self, programs) -> ProbeResult:
        rng = random.Random(self.seed)
        programs = list(programs)
        rng.shuffle(programs)
        half = len(programs) // 2
        train, heldout = programs[:half], programs[half:]
        null = shuffled_null(programs, self.seed)
        ntrain, nheld = null[:half], null[half:]
        b, a, cost, admitted = self._ratio_parts(train, heldout)
        nb, na, ncost, _ = self._ratio_parts(ntrain, nheld)
        idx = list(range(len(heldout)))
        diffs = []
        for _ in range(self.n_boot):
            s = [rng.choice(idx) for _ in idx]
            r = sum(b[i] for i in s) / (cost + sum(a[i] for i in s))
            nr = sum(nb[i] for i in s) / (ncost + sum(na[i] for i in s))
            diffs.append(r - nr)
        diffs.sort()
        ratio, nratio = sum(b) / (cost + sum(a)), sum(nb) / (ncost + sum(na))
        lower = diffs[int(0.05 * self.n_boot)]
        return ProbeResult(lower > 0 and bool(admitted), ratio, nratio, lower, admitted)
