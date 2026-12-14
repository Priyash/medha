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

import random
import re
import zlib
from collections import Counter
from dataclasses import dataclass

from .depth import run_fast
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
                      known=(), table=None, assoc: float = 0.0) -> list[tuple]:
    """Hierarchical mining: repeated chunks of certified programs in TOKEN space (macro names kept), so a new macro
    can be a composition of existing macros of any primitive length up to `max_steps`. Flat mining (mine_chunks
    over primitive steps, at most 12) could never absorb a concept longer than 12 steps, and token depth grows
    with concept depth unless macros compose (the simulator's absorption threshold). Returns primitive-step chunks
    (expanded, normal form where the depth table knows a shorter one) of candidates that contain a macro.

    assoc > 0 (13 Dec): keep a candidate only if its parts stick together: for every split into a left and a right part, the
    candidate occurs at least `assoc` times as often as the parts would meet by chance (the WordPiece score count(ab) /
    (count(a) count(b)) where BPE counts count(ab)). The programs are concatenations of routines drawn independently, so two
    routines that merely often stand next to each other have lift ~1 and a routine that is a + b has lift >> 1."""
    counts: Counter = Counter()
    occ: Counter = Counter()            # every n-gram of 1..max_tokens tokens, counted at each position (for the lift)
    slots = 0
    for p in programs:
        seen = set()
        slots += len(p)
        if assoc > 0:
            for n in range(1, min(max_tokens, len(p)) + 1):
                for i in range(len(p) - n + 1):
                    occ[tuple(p[i:i + n])] += 1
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
        if assoc > 0 and any(occ[c] * slots < assoc * occ[c[:j]] * occ[c[j:]] for j in range(1, len(c))):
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


_NORMAL: dict = {}
_VERIFY: list = []


def _verification_inputs() -> list:
    """Inputs a rewrite must agree on before it is made: the table decides equivalence on its 30 probe lists, which is
    enough to find candidates and not to trust them (2 of 150 random programs came out computing something else)."""
    if not _VERIFY:
        rng = random.Random(11)
        _VERIFY.extend([[], [0], [1], [9], [3, 3, 3], [0, 9, 0, 9, 1], list(range(20)), list(range(12, 0, -1))])
        _VERIFY.extend([rng.randint(0, 9) for _ in range(rng.randint(5, 8))] for _ in range(48))      # the tasks' inputs
        _VERIFY.extend([rng.randint(0, 60) for _ in range(rng.randint(0, 11))] for _ in range(48))    # what a middle step sees
    return _VERIFY


def _same_function(a, b) -> bool:
    sa, sb = [parse_step(x) for x in a], [parse_step(x) for x in b]
    try:
        return all(run_fast(sa, list(x)) == run_fast(sb, list(x)) for x in _verification_inputs())
    except Exception:  # noqa: BLE001 - a window that fails on an input is not shown to be equal
        return False


def normalize_program(steps, table) -> tuple:
    """A program in the canonical form its behaviour allows, window by window.

    A certified program is whichever one the search met first, not the one the task was made from: `cumsum mul(3) cumsum
    mul(3)` and `cumsum mul(3) mul(3) cumsum` do the same thing (mul commutes with the linear cumsum), and the search
    returns either. Counting n-grams over such programs spreads one routine's support over its orderings (13 Dec: of 62
    certified programs none was textually the task's hidden program). Every window of at most `table.max_len` steps is
    replaced by the table's witness for its behaviour: the lexicographically least of the shortest programs with that
    behaviour (the table is built breadth first in lexicographic order, so the first program to reach a behaviour is
    that one). A replacement always lowers (length, lexicographic order), so this stops; the result computes the same
    function, is never longer, and is unchanged by a second pass."""
    p = tuple(str(s) for s in steps)
    if table is None or len(p) < 2:
        return p
    cache = _NORMAL.setdefault(id(table), {})

    def canon(w):
        c = cache.get(w)
        if c is None:
            c = table.witness.get(table.key([parse_step(x) for x in w]))
            c = w if c is None else tuple(str(x) for x in c)
            if c != w and not _same_function(w, c):
                c = w
            cache[w] = c
        return c

    changed = True
    while changed:
        changed = False
        for n in range(min(table.max_len, len(p)), 1, -1):
            for i in range(len(p) - n + 1):
                w = p[i:i + n]
                c = canon(w)
                if c != w:
                    p = p[:i] + c + p[i + n:]
                    changed = True
                    break
            if changed:
                break
    return p


def mine_compositions(orphans, parents, others, k: int = 8, min_hits: int = 2, max_steps: int = 32, known=()) -> tuple[list, int]:
    """Candidate macros made by composing two the library already has, tested on what it failed to solve.

    The world grows by composition (a routine is a + b of older ones), so a routine the system cannot write yet is very
    often a composition of two it can. For every parent a (a recently admitted macro) and every other macro b, the chunk
    a + b is tried on each orphan, a task the search failed on: the orphan's inputs are run through a and then through b
    one step at a time, and the orphan is a hit if the goal appears after any step of b (the prefix-closed reading: a
    task is cut at its depth, so most end part-way through a routine). Sharing a's state across the b's keeps it to one
    evaluation per (a, b, orphan) plus one per (a, orphan).

    orphans: example lists [(input, output), ...]. parents, others: [(name, body)] with body a tuple of step names.
    Returns (chunks, evaluations): up to k chunks (tuples of step names) with at least `min_hits` orphans, most hits
    first, none already `known`; and what the tests cost."""
    from .depth import run_bounded

    evals, hits = 0, {}
    known = {tuple(c) for c in known}
    steps_of = {}

    def steps(body):
        if body not in steps_of:
            steps_of[body] = [parse_step(x) for x in body]
        return steps_of[body]

    for ex in orphans:
        inputs = [list(x) for x, _ in ex]
        goal = tuple(tuple(y) for _, y in ex)
        for _, abody in parents:
            evals += 1
            try:
                mid = [run_bounded(steps(abody), xs) for xs in inputs]
            except Exception:  # noqa: BLE001 - a parent that fails on an input does not apply
                continue
            for _, bbody in others:
                evals += 1
                cur = [list(m) for m in mid]
                try:
                    for st in steps(bbody):
                        cur = [run_bounded((st,), xs) for xs in cur]
                        if tuple(tuple(x) for x in cur) == goal:
                            chunk = tuple(abody) + tuple(bbody)
                            hits[chunk] = hits.get(chunk, 0) + 1
                            break
                except Exception:  # noqa: BLE001
                    continue
    ranked = sorted(((n, c) for c, n in hits.items() if n >= min_hits and c not in known and len(c) <= max_steps),
                    key=lambda t: (-t[0], len(t[1]), t[1]))
    return [c for _, c in ranked[:k]], evals


def mine_anchored(programs, k: int = 8, min_len: int = 2, max_len: int = 32, min_count: int = 3, branch: float = 0.75,
                  known=(), table=None) -> list[tuple]:
    """Chunks that start where a program starts (or where a known macro ends) and stop where the continuations scatter.

    A task is a concatenation of routines from its start, cut at its depth. So the first routine starts at step 0, the next
    where the last one ends, and what follows a routine is another routine or a random primitive: the continuations after
    a routine's end SCATTER (successor variety, Harris 1955), while inside a routine the continuation is the same every
    time. `mine_chunks` scores every substring by n x (len - 1) - len and so proposes pieces of a routine, or chunks
    spanning two; this reads the boundary off the data instead.

    programs: sequences of primitive step names. Known macros (`known`, tuples of steps) are peeled off the front, longest
    first, so a routine that follows a known one is anchored too. Every anchored remainder goes into a trie; a node is a
    boundary if it has support >= min_count and either the dominant continuation holds < `branch` of the programs that
    continue past it (they scatter) or no continuation has support >= min_count (the deepest point the data reaches). A
    program that merely ENDS at a node (the task was cut there) is not a continuation. The chunk is the path from the
    anchor; it is scored like mine_chunks (n x (len - 1) - len, n = the programs through the node), reduced to its shortest
    equivalent by `table`, and chunks equal to a known one or longer than max_len are dropped."""
    macros = sorted({tuple(b) for b in known if len(b) >= 2}, key=len, reverse=True)
    root: dict = {"n": 0, "end": 0, "kids": {}}

    def add(seq):
        node = root
        node["n"] += 1
        for st in seq[:max_len]:
            node = node["kids"].setdefault(st, {"n": 0, "end": 0, "kids": {}})
            node["n"] += 1
        node["end"] += 1

    for p in programs:
        p, at = tuple(p), 0
        while at < len(p):
            add(p[at:])
            hit = next((m for m in macros if p[at:at + len(m)] == m), None)
            if hit is None:
                break
            at += len(hit)
    known_set = {tuple(b) for b in known}
    cands, stack = [], [((), root)]
    while stack:
        path, node = stack.pop()
        kids = node["kids"]
        for st, child in kids.items():
            stack.append((path + (st,), child))
        if len(path) < min_len or node["n"] < min_count:
            continue
        cont = node["n"] - node["end"]
        top = max((c["n"] for c in kids.values()), default=0)
        scattered = cont > 0 and top < branch * cont
        frontier = top < min_count
        if scattered or frontier:
            cands.append((node["n"] * (len(path) - 1) - len(path), len(path), path, node["n"]))
    out_scored = []
    for gain, _, c, n in cands:
        if table is not None and len(c) <= table.max_len:
            short = table.min_depth([parse_step(x) for x in c])
            if short is not None and short < len(c):
                if short < 2:
                    continue
                c = tuple(str(x) for x in table.witness[table.key([parse_step(x) for x in c])])
        gain = n * (len(c) - 1) - len(c)
        if gain > 0 and c not in known_set:
            out_scored.append((gain, len(c), c))
    out_scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out: list[tuple] = []
    for _, _, c in out_scored:
        if c not in out:
            out.append(c)
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------- routines with parameters (14 Dec)
# A template is a step chunk whose constants may vary: `add(?)` is a hole over add's parameter values. It is mined by
# anti-unification (the DreamCoder/Stitch idea in this DSL, where an abstraction's only arguments are constants): runs of
# steps with the same operations in several certified programs, with different constants, become one template whose holes
# are the positions where the constants differ. The search uses each filled-in version as a symbol, the policy sees the
# template as one unit, and naming the constants costs log(number of versions) (the description length of the arguments).
# The oracle that motivated it (research/UNBOUNDED.md section 20): in the 8-lineage ladder 20% of 8-step windows recur in
# another lineage with the same operations and different constants, against 0.3% exactly; in the growing world 94% recur
# exactly and 0.1% only up to constants.

HOLE = "(?)"


def is_template(pattern) -> bool:
    return any(str(s).endswith(HOLE) for s in pattern)


def n_instances(pattern) -> int:
    from .dsl import PRIMITIVES

    n = 1
    for s in pattern:
        if str(s).endswith(HOLE):
            n *= len(PRIMITIVES[str(s)[:-len(HOLE)]][0])
    return n


def template_instances(pattern) -> list[tuple]:
    """Every filled-in version of a template, holes varying fastest at the right."""
    import itertools

    from .dsl import PRIMITIVES

    holes = [i for i, s in enumerate(pattern) if str(s).endswith(HOLE)]
    values = [PRIMITIVES[str(pattern[i])[:-len(HOLE)]][0] for i in holes]
    out = []
    for combo in itertools.product(*values):
        c = list(pattern)
        for i, v in zip(holes, combo):
            c[i] = f"{str(pattern[i])[:-len(HOLE)]}({v})"
        out.append(tuple(c))
    return out


def mine_templates(programs, k: int = 4, min_len: int = 3, max_len: int = 12, max_inst: int = 15,
                   min_support: int = 3, known=()) -> list[tuple]:
    """Up to k templates that would shorten these programs the most, counting what naming their constants costs.

    programs: sequences of primitive step names. Windows of `min_len`..`max_len` steps are grouped by their operations; a
    group with at least two distinct windows in at least `min_support` programs is anti-unified into a template (a hole
    wherever the constants differ). gain = support x (len - 1 - log2(versions)) - len, where versions is the number of
    filled-in templates (at most `max_inst`, which bounds what one template adds to the search). A group with one variant
    is a flat macro's business and is skipped; so is a template inside a chosen one."""
    import math

    groups: dict = {}
    for pi, p in enumerate(programs):
        p = tuple(p)
        for n in range(min_len, min(max_len, len(p)) + 1):
            for i in range(len(p) - n + 1):
                w = p[i:i + n]
                ops = tuple(parse_step(x).op for x in w)
                groups.setdefault(ops, {}).setdefault(w, set()).add(pi)
    known = {tuple(x) for x in known}
    scored = []
    for ops, wins in groups.items():
        if len(wins) < 2:
            continue
        support = len(set().union(*wins.values()))
        if support < min_support:
            continue
        ws = list(wins)
        pattern = tuple(ws[0][j] if len({w[j] for w in ws}) == 1 else f"{ops[j]}{HOLE}" for j in range(len(ops)))
        if pattern in known or not is_template(pattern):
            continue
        versions = n_instances(pattern)
        if versions > max_inst:
            continue
        gain = support * (len(pattern) - 1 - math.log2(versions)) - len(pattern)
        if gain > 0:
            scored.append((gain, support, pattern))
    scored.sort(key=lambda t: (-t[0], -len(t[2]), t[2]))
    chosen: list[tuple] = []
    for _gain, _support, pattern in scored:
        if len(chosen) >= k:
            break
        if any(_contains(o, pattern) for o in chosen):
            continue
        chosen.append(pattern)
    return chosen


def template_name(pattern) -> str:
    ops = [re.sub(r"\W", "", str(s).replace("(?)", "K").replace("(", "")) for s in pattern[:3]]
    tag = zlib.crc32(" ".join(str(s) for s in pattern).encode()) % 0xFFFF
    return f"tpl_{'_'.join(ops)}_{len(pattern)}s_{tag:04x}"


def template_code(name: str, pattern) -> str:
    """A template as a helper with one argument per hole (the LLM can call it with its own constants)."""
    from .dsl import PRIMITIVES

    args, lines = [], []
    for s in pattern:
        st = str(s)
        if st.endswith(HOLE):
            op = st[:-len(HOLE)]
            arg = f"k{len(args)}"
            args.append(arg)
            lines.append("    xs = " + PRIMITIVES[op][1].replace("{k}", arg))
        else:
            lines.append(f"    xs = {parse_step(st).code()}")
    return f"def {name}(xs, {', '.join(args)}):\n" + "\n".join(lines) + "\n    return xs\n"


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
        cands = list(symbol) if isinstance(symbol, (list, tuple)) else [symbol]   # a template: all its versions
        solved, evals, progs = self._run(tasks, self.channel.symbols() + cands)
        # a prefix-closed search returns `macro~j` for a macro used only up to its j-th step: that is a use of the macro
        # (13 Dec: counting only the bare name made every candidate used only through its prefixes fail "used" and
        # be rejected, whatever it did for the validation tasks)
        from .search_channel import base_name
        uses = sum(1 for p in progs if any(x == name or base_name(x) == name for x in p))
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
