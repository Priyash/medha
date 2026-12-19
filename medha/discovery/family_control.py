"""The no-LLM STRUCTURED-SEARCH control for structured-family problems (medha/discovery/structured.py: 6.4bs, 6.4bh,
6.5s): every child is a family program assembled AT RANDOM from a fixed grammar of building blocks, in the same API
(family(params, n), init_params(rng), describe()) and under the same size limits as a model's answer, and it is fitted
by the same engine and graded the same way. It answers "does the LLM matter, or would any structured search do?": an
LLM arm has to beat this arm, not only the seed (--control) and constant jitter (--mutation-control).

    FamilyControlProposer(problem, mode="random" | "parent-mix", seed=0)

mode "random": each child is drawn from the grammar (the drawing is the whole proposer; nothing is tuned per problem):
    terms   a constant level, a linear tilt, a piecewise-linear profile on K knots (equally spaced, or at random fixed
            positions, uniform or clustered at the ends), a sum of J Gaussian bumps (fitted or fixed centres, log-widths),
            a sum of J smooth rectangles (fitted left edge, log-width, amplitude), a cosine or sine series (optionally
            scaled down with the frequency), power-law ends a u^-alpha (left, right, both, or both shared through
            edge()), exponential ends a exp(-u / L)
    form    a constant plus 1-3 terms, optionally times (1 + a small correction); each term on u or on its mirror 1 - u
            (asymmetric variants), or the whole family on |2u - 1| (the symmetric variant, 20%)
    parent  with probability PARENT_SHARE (when the loop supplies the parent, set_context), the parent's own family
            (renamed, unchanged) times (1 + a random correction) and/or plus one, the corrections starting near 0
    hybrid  for a problem with base_heights (6.4bh, 6.5h), base_heights(n) * (1 + M) + A with random corrections M, A
mode "parent-mix": each child recombines the families of two archive programs (renamed, unchanged): a weighted sum, a
    product A (1 + w B), or a crossover in u (A on the left, B on the right, through a sigmoid with a fitted split);
    with fewer than two usable archive programs it draws a "random" child.

Each child is checked with the problem's check_program before it is proposed (a draw that fails, e.g. a recombination
over the line limit, is redrawn, at last without the parent), so every proposal passes it. Deterministic per seed
(random.Random(seed)) given the same parents. No model is called; the answer's "model" is "family-control-<mode>".
"""

from __future__ import annotations

import ast
import random

from ..gateway.client import Proposal
from .structured import MAX_BLOCK_LINES

PARENT_SHARE = 0.3          # random mode: share of children built on the parent's family (when it is known)
SYM_SHARE = 0.2             # random mode: share of the symmetric variant (pure grammar only)
ENVELOPE_SHARE = 0.25       # random mode: share of pure-grammar families times (1 + a correction)
MAX_OWN_PARAMS = 48         # the grammar's parameters in a pure family (the engine allows MAX_PARAMS = 64)
MAX_CORRECTION_PARAMS = 16  # ... in the corrections of a parent or base family
TRIES = 12
MODES = ("random", "parent-mix")

TERMS = {"pwl": 3.0, "gauss": 2.0, "rect": 1.5, "cos": 2.0, "sin": 1.0, "power": 2.0, "exp": 1.5, "tilt": 0.5}
CORRECTION_TERMS = {"pwl": 3.0, "gauss": 2.0, "rect": 1.5, "cos": 2.0, "sin": 1.0, "exp": 1.0}


def g3(x: float) -> str:
    return f"{x:.3g}"


class Draw:
    """One family under construction: module-level constants, family-body lines, init_params pieces, a description."""

    def __init__(self, rng: random.Random):
        self.r, self.k, self.consts, self.body, self.init, self.desc = rng, 0, [], [], [], []
        self.coords, self.names = set(), 0

    def take(self, m: int) -> int:
        i, self.k = self.k, self.k + m
        return i

    def name(self, stem: str) -> str:
        self.names += 1
        return f"G_{stem}{self.names}"

    def coord(self, sym: bool) -> str:
        """The coordinate a term is written in: u, its mirror m = 1 - u, or s = |2u - 1| (symmetric)."""
        c = "s" if sym else self.r.choice(("u", "m"))
        self.coords.add(c)
        return c

    def mean_sd(self, zero: bool, lo: float = -0.5, hi: float = 1.0) -> tuple[float, float]:
        if zero:                                   # a correction: starts at (or near) 0
            return 0.0, self.r.choice((0.0, 0.01, 0.05))
        return self.r.uniform(lo, hi), self.r.uniform(0.05, 0.3)

    @staticmethod
    def scalar(mean: float, sd: float) -> str:
        return g3(mean) if sd == 0 else f"{g3(mean)} + {g3(sd)} * rng.standard_normal()"

    @staticmethod
    def vector(mean: float, sd: float, k: int) -> str:
        return f"[{g3(mean)}] * {k}" if sd == 0 else f"list({g3(mean)} + {g3(sd)} * rng.standard_normal({k}))"

    # -------------------------------------------------------------------- the terms: each returns an expression or None
    def t_const(self, room, sym, zero):
        mean, sd = self.mean_sd(False, 0.2, 1.0)
        i = self.take(1)
        self.init.append(f"[{self.scalar(mean, sd)}]")
        self.desc.append("constant")
        return f"params[{i}]"

    def t_tilt(self, room, sym, zero):
        if sym:
            return None
        mean, sd = self.mean_sd(zero, -0.5, 0.5)
        i = self.take(1)
        self.init.append(f"[{self.scalar(mean, sd)}]")
        self.desc.append("tilt")
        return f"params[{i}] * (u - 0.5)"

    def t_pwl(self, room, sym, zero):
        hi = min(room, 8 if zero else 32)
        if hi < 2:
            return None
        k = self.r.randint(2 if zero else min(4, hi), hi)
        x = self.coord(sym)
        mean, sd = self.mean_sd(zero, -0.2, 0.6)
        i = self.take(k)
        sl = f"params[{i}:{i + k}]"
        self.init.append(self.vector(mean, sd, k))
        place = self.r.choice(("equal", "uniform", "ends")) if k >= 3 else "equal"
        if place == "equal":
            self.desc.append(f"{k}-knot piecewise-linear({x})")
            return f"pw_linear({x}, {sl})"
        if place == "uniform":
            inner = sorted(self.r.random() for _ in range(k - 2))
        else:
            inner = sorted(self.r.betavariate(0.5, 0.5) for _ in range(k - 2))
        name = self.name("KNOTS")
        self.consts.append(f"{name} = ({', '.join(['0.0'] + [f'{v:.4f}' for v in inner] + ['1.0'])})")
        self.desc.append(f"{k}-knot piecewise-linear({x}) on {place} random knots")
        return f"np.interp({x}, {name}, {sl})"

    def t_gauss(self, room, sym, zero):
        fitted = self.r.random() < 0.5
        per = 3 if fitted else 2
        hi = min(room // per, 4 if zero else 8)
        if hi < 1:
            return None
        j = self.r.randint(1 if zero else min(2, hi), hi)
        x = self.coord(sym)
        mean, sd = self.mean_sd(zero)
        lw, cts = self.r.uniform(-4.0, -1.6), [self.r.random() for _ in range(j)]
        name = self.name("CENTRES")
        self.consts.append(f"{name} = ({', '.join(f'{c:.4f}' for c in cts)},)")
        i = self.take(per * j)
        sl = f"params[{i}:{i + per * j}].reshape({j}, {per})"
        amp, w = self.scalar(mean, sd), f"{g3(lw)} + 0.1 * rng.standard_normal()"
        if fitted:
            self.init.append(f"[v for c in {name} for v in ({amp}, c + 0.02 * rng.standard_normal(), {w})]")
            self.desc.append(f"{j} Gaussian bump{'s' * (j > 1)}({x}), fitted centres")
            return f"sum(a * bump({x}, c, np.exp(w)) for a, c, w in {sl})"
        self.init.append(f"[v for c in {name} for v in ({amp}, {w})]")
        self.desc.append(f"{j} Gaussian bump{'s' * (j > 1)}({x}), fixed centres")
        return f"sum(a * bump({x}, c, np.exp(w)) for (a, w), c in zip({sl}, {name}))"

    def t_rect(self, room, sym, zero):
        hi = min(room // 3, 3 if zero else 6)
        if hi < 1:
            return None
        j = self.r.randint(1, hi)
        x = self.coord(sym)
        mean, sd = self.mean_sd(zero)
        sharp, lw = self.r.choice((0.003, 0.01, 0.03)), self.r.uniform(-4.0, -1.2)
        lefts = [self.r.uniform(0.0, 0.9) for _ in range(j)]
        name, sh = self.name("LEFTS"), self.name("SHARP")
        self.consts += [f"{name} = ({', '.join(f'{v:.4f}' for v in lefts)},)", f"{sh} = {sharp}"]
        i = self.take(3 * j)
        sl = f"params[{i}:{i + 3 * j}].reshape({j}, 3)"
        self.init.append(f"[v for c in {name} for v in ({self.scalar(mean, sd)}, c + 0.02 * rng.standard_normal(), "
                         f"{g3(lw)} + 0.1 * rng.standard_normal())]")
        self.desc.append(f"{j} smooth rectangle{'s' * (j > 1)}({x})")
        return f"sum(a * (sigmoid(({x} - l) / {sh}) - sigmoid(({x} - l - np.exp(w)) / {sh})) for a, l, w in {sl})"

    def t_series(self, room, sym, zero, kind):
        hi = min(room, (6 if zero else 12) if kind == "cos" else (6 if zero else 8))
        if hi < 2:
            return None
        k = self.r.randint(2, hi)
        x = self.coord(sym)
        mean, sd = self.mean_sd(zero)
        decay = self.r.random() < 0.5
        i = self.take(k)
        small = self.r.uniform(0.02, 0.2) if not zero else sd
        self.init.append(f"[{self.scalar(mean, sd)}] + {self.vector(0.0, small, k - 1)}")
        sl = f"params[{i}:{i + k}]" + (f" / (1.0 + np.arange({k}))" if decay else "")
        self.desc.append(f"{k}-mode {kind} series({x})" + (", scaled 1/(k+1)" if decay else ""))
        return f"{kind}_series({x}, {sl})"

    def t_cos(self, room, sym, zero):
        return self.t_series(room, sym, zero, "cos")

    def t_sin(self, room, sym, zero):
        return self.t_series(room, sym, zero, "sin")

    def t_power(self, room, sym, zero):
        side = "shared" if sym else self.r.choice(("left", "right", "both", "shared"))
        m = 4 if side == "both" else 2
        if room < m:
            return None
        i = self.take(m)
        parts = []
        for j, x in enumerate({"left": ("u",), "right": ("m",), "both": ("u", "m"), "shared": ("e",)}[side]):
            mean, sd = self.mean_sd(zero, 0.2, 1.2)
            al = self.r.uniform(0.1, 0.5)
            self.init.append(f"[{self.scalar(mean, sd)}, {g3(al)} + 0.05 * rng.standard_normal()]")
            a, e = f"params[{i + 2 * j}]", f"np.clip(params[{i + 2 * j + 1}], -2.0, 0.95)"
            if x == "e":
                parts.append(f"{a} * edge(u, -{e})")
            else:
                self.coords.add(x)
                parts.append(f"{a} * {x} ** (-{e})")
        self.desc.append(f"power-law end ({side})")
        return " + ".join(parts)

    def t_exp(self, room, sym, zero):
        side = "both" if sym else self.r.choice(("left", "right"))
        if room < 2:
            return None
        x = {"left": "u", "right": "m", "both": "(1.0 - s)"}[side]
        self.coords.add("s" if sym else x)
        mean, sd = self.mean_sd(zero)
        ll = self.r.uniform(-4.6, -1.2)
        i = self.take(2)
        self.init.append(f"[{self.scalar(mean, sd)}, {g3(ll)} + 0.1 * rng.standard_normal()]")
        self.desc.append(f"exponential end ({side})")
        return f"params[{i}] * np.exp(-{x} / np.exp(np.clip(params[{i + 1}], -7.0, 1.0)))"

    def term(self, kind, room, sym, zero):
        return getattr(self, f"t_{kind}")(room, sym, zero)

    def terms(self, catalogue: dict, count: int, room: int, sym: bool, zero: bool) -> list[str]:
        """Up to `count` distinct terms drawn from the catalogue (by weight) within `room` parameters."""
        kinds, out = dict(catalogue), []
        while kinds and len(out) < count:
            kind = self.r.choices(list(kinds), weights=list(kinds.values()))[0]
            del kinds[kind]
            k0 = self.k
            expr = self.term(kind, room - (self.k - k0), sym, zero)
            if expr is not None:
                out.append(expr)
                room -= self.k - k0
        return out

    def correction(self, count_hi: int, room: int) -> tuple[str, int]:
        """A random correction (a sum of 1..count_hi terms starting near 0): (expression or "", parameters used)."""
        k0 = self.k
        ts = self.terms(CORRECTION_TERMS, self.r.randint(1, count_hi), room, False, True)
        return (" + ".join(ts), self.k - k0)

    def coord_lines(self) -> list[str]:
        lines = ["u = unit(n)"]
        if "m" in self.coords:
            lines.append("m = 1.0 - u")
        if "s" in self.coords:
            lines.append("s = np.abs(2.0 * u - 1.0)")
        return lines


# ------------------------------------------------------------------------------------- embedding an existing family
def renamed_family(code_view: str, prefix: str, problem) -> tuple[str, str, str] | None:
    """An archive program's family block with every top-level name it binds prefixed (family -> <prefix>family), its
    describe() dropped: (source, family name, init_params name), or None if it does not parse or lacks the hooks."""
    try:
        tree = ast.parse(code_view)
    except SyntaxError:
        return None
    tree.body = [s for s in tree.body if not (isinstance(s, ast.FunctionDef) and s.name == "describe")]
    top = set()
    for s in tree.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top.add(s.name)
        elif isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (s.targets if isinstance(s, ast.Assign) else [s.target]):
                top |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    if not {"family", "init_params"} <= top:
        return None
    top -= set(getattr(problem, "helpers", ())) | {"np", "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in top:
            node.id = prefix + node.id
        elif isinstance(node, ast.arg) and node.arg in top:
            node.arg = prefix + node.arg
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in top:
            node.name = prefix + node.name
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            node.names = [prefix + x if x in top else x for x in node.names]
    return ast.unparse(tree), prefix + "family", prefix + "init_params"


def n_params(p) -> int | None:
    """An archive program's fitted parameter count, when its evaluation recorded one."""
    d = getattr(p, "detail", None) or {}
    v = d.get("n_params")
    if v is None:
        cases = d.get("cases")
        if isinstance(cases, list) and cases and isinstance(cases[0], dict):
            v = (cases[0].get("detail") or {}).get("n_params", cases[0].get("n_params"))
    return int(v) if isinstance(v, (int, float)) else None


class FamilyControlProposer:
    """The random structured-search control (module docstring). propose(prompts) -> one family block per prompt; the
    loop's optional set_context(parents, archive) hook (medha/discovery/loop.py) gives it each child's parent Program
    and the valid archive, best first."""

    def __init__(self, problem, mode: str = "random", seed: int = 0, name: str | None = None):
        if mode not in MODES:
            raise ValueError(f"family-control mode must be one of {MODES}, not {mode!r}")
        if not hasattr(problem, "compose") or not hasattr(problem, "check_program"):
            raise ValueError("--family-control needs a structured-family problem (6.4bs, 6.4bh, 6.5s, 6.5h)")
        self.problem, self.mode, self.seed = problem, mode, seed
        self.rng, self.calls = random.Random(seed), 0
        self.name = name or f"family-control-{mode}"
        self.hybrid = "base_heights" in getattr(problem, "helpers", ())
        self.parents: list = []
        self.archive: list = []

    def set_context(self, parents: list, archive: list) -> None:
        self.parents, self.archive = list(parents), list(archive)

    def view(self, code: str) -> str:
        return self.problem.program_view(code)

    # ------------------------------------------------------------------------------------------- the random grammar
    def draw_random(self, parent=None) -> tuple[str, str]:
        """(block, description) of one random family; `parent`: a Program whose family it may build on."""
        r = self.rng
        d = Draw(r)
        own = None
        kp = n_params(parent) if parent is not None else None
        if kp is not None and kp <= 62 and r.random() < PARENT_SHARE:   # (an unknown count could break the limit, 64)
            own = renamed_family(self.view(parent.code), "P_", self.problem)
        if own is not None:
            src, fam, init = own
            room = min(MAX_CORRECTION_PARAMS, 64 - kp)
            form = r.choice(("mul", "add", "both"))
            mul = d.correction(2, room) if form in ("mul", "both") else ("", 0)
            add = d.correction(2, room - mul[1]) if form in ("add", "both") else ("", 0)
            ko = d.k
            expr = f"{fam}(params[{ko}:], n)" + (" * (1.0 + cm)" if mul[0] else "") + (" + ca" if add[0] else "")
            body = (([f"cm = {mul[0]}"] if mul[0] else []) + ([f"ca = {add[0]}"] if add[0] else []))
            init = " + ".join(d.init + [f"list({init}(rng))"])
            what = ("the parent's family" + (" x (1 + correction)" if mul[0] else "") + (" + correction" if add[0]
                    else "") + f"; correction: {', '.join(d.desc)}")
            return self.assemble(d, body, expr, init, what, src), what
        if self.hybrid:
            mul = d.correction(2, MAX_CORRECTION_PARAMS // 2) if r.random() < 0.75 else ("", 0)
            add = d.correction(2, MAX_CORRECTION_PARAMS - mul[1]) if (r.random() < 0.6 or not mul[0]) else ("", 0)
            body = (([f"cm = {mul[0]}"] if mul[0] else []) + ([f"ca = {add[0]}"] if add[0] else []))
            expr = "base_heights(n)" + (" * (1.0 + cm)" if mul[0] else "") + (" + ca" if add[0] else "")
            what = ("base" + (" x (1 + correction)" if mul[0] else "") + (" + correction" if add[0] else "")
                    + f"; correction: {', '.join(d.desc)}")
            return self.assemble(d, body, expr, " + ".join(d.init), what), what
        sym = r.random() < SYM_SHARE
        exprs = [d.t_const(1, sym, False)]
        exprs += d.terms(TERMS, r.choices((1, 2, 3), weights=(0.3, 0.4, 0.3))[0], MAX_OWN_PARAMS - d.k, sym, False)
        names = [f"t{j}" for j in range(len(exprs))]
        body = [f"{t} = {e}" for t, e in zip(names, exprs)]
        expr = " + ".join(names)
        if r.random() < ENVELOPE_SHARE and d.k + 2 <= MAX_OWN_PARAMS:
            n0 = len(d.desc)
            k0 = d.k
            env = d.terms({"pwl": 1.0, "cos": 1.0}, 1, min(8, MAX_OWN_PARAMS - k0), sym, True)
            if env:
                body.append(f"e = {env[0]}")
                expr = f"({expr}) * (1.0 + e)"
                d.desc[n0:] = [f"x (1 + {d.desc[n0]})"]
        what = ("symmetric: " if sym else "") + " + ".join(x for x in d.desc if not x.startswith("x (")) + \
            "".join(" " + x for x in d.desc if x.startswith("x ("))
        return self.assemble(d, body, expr, " + ".join(d.init), what), what

    def draw_mix(self) -> tuple[str, str] | None:
        """(block, description) recombining two archive families, or None when the archive cannot supply two."""
        r = self.rng
        pool = [p for p in self.archive[:8]
                if n_params(p) is not None and renamed_family(self.view(p.code), "A_", self.problem) is not None]
        uniq, seen = [], set()
        for p in pool:
            key = " ".join(self.view(p.code).split())
            if key not in seen:
                seen.add(key)
                uniq.append(p)
        if len(uniq) < 2:
            return None
        pa, pb = r.sample(uniq, 2)
        ka, kb = n_params(pa), n_params(pb)
        if ka is None or kb is None or ka + kb + 2 > 64:
            return None
        (sa, fa, ia), (sb, fb, ib) = (renamed_family(self.view(pa.code), "A_", self.problem),
                                      renamed_family(self.view(pb.code), "B_", self.problem))
        d = Draw(r)
        op = r.choice(("sum", "product", "split"))
        head = ["KA = len(A_init_params(np.random.default_rng(0)))"]
        if op == "sum":
            body, expr = [], f"{fa}(params[1:1 + KA], n) + params[0] * {fb}(params[1 + KA:], n)"
            init = f"[{g3(r.uniform(0.1, 1.0))} + 0.05 * rng.standard_normal()] + list({ia}(rng)) + list({ib}(rng))"
            what = "A + w B"
        elif op == "product":
            body, expr = [], f"{fa}(params[1:1 + KA], n) * (1.0 + params[0] * {fb}(params[1 + KA:], n))"
            init = f"[{g3(r.uniform(0.0, 0.1))} + 0.01 * rng.standard_normal()] + list({ia}(rng)) + list({ib}(rng))"
            what = "A x (1 + w B)"
        else:
            sharp = r.choice((0.01, 0.03, 0.1))
            body = [f"t = sigmoid((u - params[1]) / {sharp})"]
            expr = f"{fa}(params[2:2 + KA], n) * (1.0 - t) + params[0] * {fb}(params[2 + KA:], n) * t"
            init = (f"[{g3(r.uniform(0.3, 1.0))} + 0.05 * rng.standard_normal(), {g3(r.uniform(0.2, 0.8))} + 0.05 * "
                    f"rng.standard_normal()] + list({ia}(rng)) + list({ib}(rng))")
            what = f"crossover in u: A left, w B right (sigmoid split, sharpness {sharp})"
        what = f"parent-mix of programs {pa.id} (A) and {pb.id} (B): {what}"
        return self.assemble(d, body, expr, init, what, sa + "\n\n\n" + sb, head), what

    def assemble(self, d: Draw, body: list[str], expr: str, init: str, what: str, embedded: str = "",
                 head: list[str] = ()) -> str:
        consts = list(head) + d.consts
        lines = [f"# {self.name} child {self.calls} (seed {self.seed})"]
        if embedded:
            lines += [embedded.strip("\n"), "", ""]
        if consts:
            lines += consts + ["", ""]
        lines += ["def family(params, n):"] + [f"    {x}" for x in d.coord_lines() + body] + [f"    return {expr}"]
        lines += ["", "", "def init_params(rng):", f"    return {init or '[]'}", "", "",
                  "def describe():", f"    return {what[:180]!r}"]
        return "\n".join(lines) + "\n"

    def draw(self, parent) -> tuple[str, str]:
        """One child that passes check_program: redrawn on failure, at last a pure grammar family (always admissible)."""
        for t in range(TRIES):
            got = self.draw_mix() if self.mode == "parent-mix" and t < TRIES // 2 else None
            if got is None and (self.mode == "random" or t >= TRIES // 2):
                got = self.draw_random(parent if t < TRIES - 2 else None)
            if got is None:
                continue
            block, what = got
            if sum(1 for x in block.split("\n") if x.strip()) <= MAX_BLOCK_LINES and \
                    self.problem.check_program(self.problem.compose(block)) is None:
                return block, what
        raise RuntimeError("family-control: no admissible draw (a bug in the grammar)")

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for j, _ in enumerate(prompts):
            self.calls += 1
            parent = self.parents[j] if j < len(self.parents) else None
            block, what = self.draw(parent)
            out.append(Proposal(f"IDEA: {what}\n```python\n{block}```", self.name, 0, 0.0))
        self.parents = []
        return out


__all__ = ["FamilyControlProposer", "renamed_family", "MODES"]
