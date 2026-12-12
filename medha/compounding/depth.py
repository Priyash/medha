"""How deep a task really is: the length of the shortest DSL program that computes the same function.

A task's nominal depth is the number of hidden steps, but many compositions collapse: sort.sort = sort,
add(1).add(2) = add(3), reverse.reverse = identity, a filter after a take, and so on. On 8 Dec, 23 of 30 nominal
depth-6 tasks of the growing world had an equivalent program of at most 4 steps. The run's reach plateau at 6
was the symbolic search's own depth limit (search_depth=4) seen through nominal depth.

`FunctionTable` measures depth by behaviour. It enumerates, breadth first, every distinct function the DSL
computes in up to `max_len` steps. Each function is keyed by its outputs on fixed probe inputs (the
BehaviouralFingerprint inputs, edge cases included). A program's minimal depth is the level at which its function
first appears. Beyond `max_len` only a lower bound (`max_len + 1`) is known. Each function keeps one shortest
program as a witness, so a helper's behaviour can be mapped back to a step chunk of any length up to `max_len`.

Equivalence is behavioural on the probe inputs: two programs that agree on all of them count as one function.
Keys are Python's 64-bit tuple hashes of integer outputs; they are deterministic across processes, and a
collision among the ~10^5 functions is about a 1-in-10^9 event.
"""

from __future__ import annotations

from .dsl import PRIMITIVES, Step
from .equivalence import probe_inputs


def _cumsum(xs):
    out, s = [], 0
    for x in xs:
        s += x
        out.append(s)
    return out


# the same semantics as dsl.PRIMITIVES (tests/test_world.py checks every op and parameter), without eval
FAST = {
    "add": lambda xs, k: [x + k for x in xs],
    "mul": lambda xs, k: [x * k for x in xs],
    "square": lambda xs, k: [x * x for x in xs],
    "keep_even": lambda xs, k: [x for x in xs if x % 2 == 0],
    "keep_odd": lambda xs, k: [x for x in xs if x % 2 == 1],
    "keep_gt": lambda xs, k: [x for x in xs if x > k],
    "reverse": lambda xs, k: xs[::-1],
    "sort": lambda xs, k: sorted(xs),
    "take": lambda xs, k: xs[:k],
    "drop": lambda xs, k: xs[k:],
    "cumsum": lambda xs, k: _cumsum(xs),
    "dedupe": lambda xs, k: list(dict.fromkeys(xs)),
}
assert set(FAST) == set(PRIMITIVES), "depth.FAST must cover every DSL primitive"


def run_fast(steps, xs) -> list:
    xs = list(xs)
    for s in steps:
        xs = FAST[s.op](xs, s.k)
    return xs


MAX_BITS = 1 << 20                      # about 315,000 digits; no task of the world gets near it
BOUND = {"hits": 0}                     # evaluations the bound has stopped (a diagnostic; DiagRun resets and records it)


def run_bounded(steps, xs, max_bits: int = MAX_BITS) -> list:
    """`run_fast` for the search: a program whose values pass `max_bits` bits is not applicable (it raises, and the
    search treats a symbol that raises as one that does not apply). Each `square` doubles the digits, so a deep
    search over macros can ask for a number no machine holds: a 6-symbol program over macros of up to 12 steps is 72
    steps, 13 squares are already past 4,300 digits, and one evaluation then takes minutes or never ends (one seed
    of the 12 Dec run of the deeper search took 99 minutes). The check follows each square, so the largest number ever made is about
    twice the bound and a stopped evaluation costs milliseconds."""
    xs = list(xs)
    for s in steps:
        xs = FAST[s.op](xs, s.k)
        if s.op == "square" and any(x.bit_length() > max_bits for x in xs):
            BOUND["hits"] += 1
            raise OverflowError("a value past the size bound")
    return xs


class FunctionTable:
    def __init__(self, max_len: int = 4, inputs=None):
        self.max_len = max_len
        self.inputs = tuple(tuple(x) for x in (inputs or probe_inputs()))
        self.steps = [Step(op, k) for op, (ks, _) in sorted(PRIMITIVES.items()) for k in ks]
        self.level: dict[int, int] = {}            # behaviour key -> length of the shortest program
        self.witness: dict[int, tuple] = {}        # behaviour key -> one shortest program (tuple of Steps)
        start = tuple(tuple(x) for x in self.inputs)
        key = hash(start)
        self.level[key], self.witness[key] = 0, ()
        frontier = [(start, ())]
        for n in range(1, max_len + 1):
            nxt = []
            for outs, prog in frontier:
                for st in self.steps:
                    f = FAST[st.op]
                    new = tuple(tuple(f(list(xs), st.k)) for xs in outs)
                    key = hash(new)
                    if key in self.level:
                        continue
                    self.level[key], self.witness[key] = n, prog + (st,)
                    if n < max_len:
                        nxt.append((new, prog + (st,)))
            frontier = nxt

    def key_of_outputs(self, outputs) -> int:
        """The behaviour key of a function given its outputs on `self.inputs` (e.g. a helper run in the sandbox)."""
        return hash(tuple(tuple(o) for o in outputs))

    def key(self, steps) -> int:
        return hash(tuple(tuple(run_fast(steps, xs)) for xs in self.inputs))

    def min_depth(self, steps) -> int | None:
        """The length of the shortest program computing the same function, if it is at most `max_len`."""
        return self.level.get(self.key(steps))

    def lower_bound(self, steps) -> int:
        """The exact minimal depth when it is at most `max_len`, otherwise `max_len + 1` (a lower bound)."""
        d = self.min_depth(steps)
        return self.max_len + 1 if d is None else d

    def chunk_for_outputs(self, outputs) -> tuple | None:
        """A shortest step chunk with these outputs on the probe inputs, if one of at most `max_len` steps exists."""
        return self.witness.get(self.key_of_outputs(outputs))


_TABLES: dict[int, FunctionTable] = {}


def table(max_len: int = 4) -> FunctionTable:
    """One shared table per length per process (building the 4-step table takes some seconds)."""
    if max_len not in _TABLES:
        _TABLES[max_len] = FunctionTable(max_len)
    return _TABLES[max_len]
