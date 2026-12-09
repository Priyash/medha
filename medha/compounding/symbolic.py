"""The symbolic library: abstractions mined from verified programs and admitted by the channel that uses them.

On 8 Dec the library stayed empty for 20 cycles. Its only source was the LLM: Qwen3-4B proposed 86 helpers, 73
were one-primitive aliases, and one reached the admission test, which measured only the LLM. But the LLM solved
1 of 519 tasks; the symbolic search solved the rest, and nothing it found ever became a helper. A CPU replay of
that run (null LLM) showed what this module does: mining repeated chunks of the search's certified programs and
handing them to the search as macros of any length took reach from 6 to 11-13 in 20 cycles.

    mine_chunks       repeated chunks of certified programs, expanded to primitive steps, scored by description
                      length saved (programs that contain the chunk x steps saved, minus the chunk's own length),
                      reduced to their shortest equivalent (depth.FunctionTable) so `reverse reverse cumsum`
                      becomes `cumsum` and collapses are never admitted
    SearchAdmission   compute-matched admission on the validation stream, by the search itself: with the candidate
                      the search must solve more tasks, or the same tasks with fewer symbol evaluations, at the
                      same budget, and use the candidate in its solutions
    macro_name/code   an admitted chunk as a library helper the LLM can call (`def name(xs): ...`)
"""

from __future__ import annotations

import re
import zlib
from collections import Counter
from dataclasses import dataclass

from .dsl import Step


def parse_step(name: str) -> Step:
    op, _, rest = name.partition("(")
    return Step(op, int(rest[:-1]) if rest else None)


def expand(program, macros: dict) -> tuple[str, ...]:
    """A program of symbol names with every macro replaced by its primitive steps. `macros`: name -> Symbol, or
    name -> body (a tuple of step names)."""
    out: list[str] = []
    for s in program:
        m = macros.get(s)
        out.extend((m if isinstance(m, tuple) else m.body) if m is not None else (s,))
    return tuple(out)


def mine_token_chunks(programs, bodies: dict, k: int = 8, max_tokens: int = 4, max_steps: int = 32,
                      known=(), table=None) -> list[tuple]:
    """Hierarchical mining: repeated chunks of certified programs in TOKEN space (macro names kept), so a new macro
    can be a composition of existing macros of any primitive length up to `max_steps`. Flat mining (mine_chunks
    over primitive steps, at most 12) could never absorb a concept longer than 12 steps, and token depth grows
    with concept depth unless macros compose (the simulator's absorption threshold). Returns primitive-step chunks
    (expanded, normal form where the depth table knows a shorter one) of candidates that contain a macro."""
    counts: Counter = Counter()
    for p in programs:
        seen = set()
        for n in range(2, min(max_tokens, len(p)) + 1):
            for i in range(len(p) - n + 1):
                c = tuple(p[i:i + n])
                if c not in seen and any(t in bodies for t in c):
                    seen.add(c)
                    counts[c] += 1
    known = {tuple(c) for c in known}
    scored = []
    for c, n in counts.items():
        if n < 2:
            continue
        steps = expand(c, bodies)
        if len(steps) > max_steps or steps in known:
            continue
        if table is not None and len(steps) <= table.max_len:
            short = table.min_depth([parse_step(s) for s in steps])
            if short is not None and short < len(steps):
                continue
        gain = n * (len(c) - 1) - len(c)          # in tokens: what the search saves
        if gain > 0:
            scored.append((gain, len(steps), steps))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out: list[tuple] = []
    for _, _, steps in scored:
        if steps not in out:
            out.append(steps)
        if len(out) >= k:
            break
    return out


def mine_chunks(programs, k: int = 8, min_len: int = 2, max_len: int = 12, known=(), table=None) -> list[tuple]:
    """Up to k chunks (tuples of step names) that would shorten these programs the most.

    programs: sequences of primitive step names (expand macros first). A chunk is counted once per program that
    contains it. gain = programs * (len - 1) - len: what replacing it by one symbol saves across the programs,
    minus the chunk's own description. Chunks equivalent to a shorter program are replaced by that program
    (`table`, a depth.FunctionTable); a chunk that collapses to one step or less is dropped. `known`: chunks
    already in the library. Sub-chunks of a chosen chunk with no more support are skipped (they add nothing)."""
    counts: Counter = Counter()
    for p in programs:
        seen = set()
        for n in range(min_len, min(max_len, len(p)) + 1):
            for i in range(len(p) - n + 1):
                c = tuple(p[i:i + n])
                if c not in seen:
                    seen.add(c)
                    counts[c] += 1
    known = {tuple(c) for c in known}
    scored = []
    for c, n in counts.items():
        if n < 2:
            continue
        if table is not None:
            short = table.min_depth([parse_step(s) for s in c])
            if short is not None and short < len(c):
                if short < 2:
                    continue          # an alias of one primitive, or the identity
                w = table.witness[table.key([parse_step(s) for s in c])]
                c = tuple(str(s) for s in w)
        gain = n * (len(c) - 1) - len(c)
        if gain > 0 and c not in known:
            scored.append((gain, n, c))
    scored.sort(key=lambda t: (-t[0], -len(t[2]), t[2]))
    chosen: list[tuple] = []
    support: dict = {}
    for gain, n, c in scored:
        if len(chosen) >= k:
            break
        if c in support:
            continue
        if any(_contains(o, c) and support[o] >= n for o in chosen):
            continue
        chosen.append(c)
        support[c] = n
    return chosen


def _contains(big: tuple, small: tuple) -> bool:
    return any(big[i:i + len(small)] == small for i in range(len(big) - len(small) + 1))


def macro_name(chunk) -> str:
    """A readable, valid, unique helper name: the first ops, the length and a short checksum."""
    ops = [re.sub(r"\W", "", str(s).replace("(", "")) for s in chunk[:3]]
    tag = zlib.crc32(" ".join(str(s) for s in chunk).encode()) % 0xFFFF
    return f"{'_'.join(ops)}_{len(chunk)}s_{tag:04x}"


def macro_code(name: str, chunk) -> str:
    body = "\n".join(f"    xs = {parse_step(str(s)).code()}" for s in chunk)
    return f"def {name}(xs):\n{body}\n    return xs\n"


@dataclass
class SearchDecision:
    admitted: bool
    reason: str
    evidence: dict


class SearchAdmission:
    """Admission by the search channel on validation tasks, at the same budget with and without the candidate."""

    def __init__(self, channel, min_use: float = 0.1):
        self.channel, self.min_use = channel, min_use
        self.evals = 0          # symbol evaluations spent on admission (charged to the cac arm's compute)

    def _run(self, tasks, symbols):
        solved, evals, progs = 0, 0, []
        extra = {s.name: s for s in symbols if s.name not in self.channel.steps}
        for t in tasks:
            s = self.channel.searcher()          # the search the loop uses (conditioned, if it is on)
            p = s.solve(t.examples, symbols)
            evals += s.evals
            if p is not None and self.channel.verifies(p, t, extra):
                solved += 1
                progs.append(p)
        self.evals += evals
        return solved, evals, progs

    def baseline(self, tasks):
        return self._run(tasks, self.channel.symbols())[:2]

    def decide(self, name: str, symbol, tasks, baseline, heldout_gain: float = 0.0) -> SearchDecision:
        """Two ways in, both on data the miner never saw, and never at the cost of a validation solve:
        utility    the search solves more validation tasks, or the same ones with fewer evaluations, and uses it;
        MDL        it shortens held-out certified programs by more than its own length (`heldout_gain`, the
                   simulator's surviving selection rule), while the search solves as many validation tasks.
        Utility alone was too strict: 8 validation tasks at the frontier rarely show a strict gain, and one of
        three replayed seeds stalled at reach 4 with most candidates rejected."""
        base_solved, base_evals = baseline
        solved, evals, progs = self._run(tasks, self.channel.symbols() + [symbol])
        uses = sum(1 for p in progs if name in p)
        ev = {"base_solved": base_solved, "base_evals": base_evals, "solved": solved, "evals": evals, "uses": uses,
              "heldout_gain": heldout_gain, "source": "symbolic"}
        if solved < base_solved:
            return SearchDecision(False, "the search solves fewer validation tasks with it", ev)
        if (solved > base_solved or evals < base_evals) and uses >= self.min_use * max(solved, 1):
            return SearchDecision(True, "admitted: extends the search or cuts its cost", ev)
        if heldout_gain > 0:
            return SearchDecision(True, "admitted: compresses held-out programs", ev)
        return SearchDecision(False, "neither extends the search nor compresses held-out programs", ev)


def heldout_gain(chunk, programs) -> float:
    """Description length a chunk saves on programs it was not mined from: programs containing it x (len - 1),
    minus the chunk's own length."""
    c = tuple(chunk)
    n = sum(1 for p in programs if _contains(tuple(p), c))
    return n * (len(c) - 1) - len(c)
