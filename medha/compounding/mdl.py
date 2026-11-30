"""Description length of verified programs, and the held-out MDL admission utility (orchestrator-side).

Programs are sequences of symbols (here DSL steps such as "add(3)"; for another domain, an adapter
parses verified programs into symbols). The code is a unigram model over symbols, refit by
Dirichlet-smoothed maximum likelihood after every library change (the uniform-code penalty
log2(|V|+1) is a special case and is not used: under a fitted code, adding a symbol re-prices every
other one). An abstraction is a chunk of symbols; programs are rewritten by greedy left-to-right
replacement.

    DL(rho | L)  = -sum log2 p_theta(symbol)            theta refit on the rewritten training corpus
    DL(L)        = lam * sum size(a) + c_aic * |L|       definition size + one parameter per symbol
    dDL_ho(A)    = sum_ho DL(rho | L) - sum_ho DL(rho | L+A) - (DL(L+A) - DL(L))

Admission needs the bootstrap lower bound of dDL_ho > 0 and reuse on >= 2 distinct held-out programs.
Only measured, executor-verified programs enter; nothing a model asserts about reuse is used.
"""

from __future__ import annotations

import math
import random
from collections import Counter

Seq = tuple


def rewrite(seq: Seq, chunks: dict) -> Seq:
    """Replace occurrences of each chunk (longest first) by its name."""
    order = sorted(chunks.items(), key=lambda kv: -len(kv[1]))
    out, i = [], 0
    while i < len(seq):
        for name, body in order:
            if tuple(seq[i:i + len(body)]) == body:
                out.append(name)
                i += len(body)
                break
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class UnigramCode:
    def __init__(self, alpha: float = 0.5):
        self.alpha, self.p = alpha, {}

    def fit(self, corpus, vocab) -> "UnigramCode":
        counts = Counter(s for seq in corpus for s in seq)
        total = sum(counts.values()) + self.alpha * len(vocab)
        self.p = {v: (counts[v] + self.alpha) / total for v in vocab}
        return self

    def dl(self, seq: Seq) -> float:
        return -sum(math.log2(self.p[s]) for s in seq)


class Library:
    """A set of named chunks over a base vocabulary, with its own description length."""

    def __init__(self, base_vocab, chunks: dict | None = None, lam: float = 2.0, c_aic: float = 1.0):
        self.base, self.chunks, self.lam, self.c_aic = set(base_vocab), dict(chunks or {}), lam, c_aic

    def plus(self, name: str, body: Seq) -> "Library":
        return Library(self.base, {**self.chunks, name: tuple(body)}, self.lam, self.c_aic)

    @property
    def vocab(self) -> set:
        return self.base | set(self.chunks)

    def cost(self) -> float:
        return self.lam * sum(len(b) for b in self.chunks.values()) + self.c_aic * len(self.chunks)

    def code(self, train, alpha: float = 0.5) -> UnigramCode:
        return UnigramCode(alpha).fit([rewrite(s, self.chunks) for s in train], self.vocab)

    def corpus_dl(self, code: UnigramCode, seqs) -> list[float]:
        return [code.dl(rewrite(s, self.chunks)) for s in seqs]


def heldout_delta_dl(lib: Library, name: str, body: Seq, train, heldout, n_boot: int = 1000, seed: int = 0):
    """(mean gain in bits, 95% lower bound, upper bound, distinct held-out programs that use it)."""
    new = lib.plus(name, body)
    before = lib.corpus_dl(lib.code(train), heldout)
    after = new.corpus_dl(new.code(train), heldout)
    per = [b - a for b, a in zip(before, after)]
    penalty = new.cost() - lib.cost()
    reuse = sum(name in rewrite(s, new.chunks) for s in heldout)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(per) for _ in per) - penalty for _ in range(n_boot))
    return sum(per) - penalty, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], reuse


def propose_chunks(train, max_len: int = 3, top: int = 10) -> list[Seq]:
    """Stitch-lite proposer: frequent n-grams ranked by approximate saving (occurrences x (len - 1)).
    It only proposes; heldout_delta_dl decides."""
    counts = Counter(tuple(s[i:i + n]) for s in train for n in range(2, max_len + 1) for i in range(len(s) - n + 1))
    return [c for c, _ in sorted(counts.items(), key=lambda kv: -kv[1] * (len(kv[0]) - 1))[:top]]


def compress(train, heldout, base_vocab, rounds: int = 8, max_len: int = 3, lam: float = 2.0, n_boot: int = 300):
    """Greedy certified compression: admit the best proposed chunk while its held-out lower bound is > 0."""
    lib, admitted = Library(base_vocab, lam=lam), []
    for r in range(rounds):
        best = None
        for body in propose_chunks([rewrite(s, lib.chunks) for s in train], max_len):
            gain, lo, hi, reuse = heldout_delta_dl(lib, f"f{r}", body, train, heldout, n_boot)
            if lo > 0 and reuse >= 2 and (best is None or gain > best[1]):
                best = (body, gain, lo, reuse)
        if best is None:
            break
        lib = lib.plus(f"f{r}", best[0])
        admitted.append({"name": f"f{r}", "body": best[0], "gain": best[1], "lower": best[2], "reuse": best[3]})
    return lib, admitted
