"""Problem 6.60 as a POLICY search: the model writes a short local-search policy that runs inside a fixed, exact engine.

The direction review of 18 Dec 2026 (research/DIRECTION_REVIEW.md) prescribes this setting for an attribution study: every
arm (LLM, seed policy only, random mutation of the seed policy) runs the identical engine and scorer, and only the policy
differs, so a gain is the policy's. The program evaluated is

    seeds/no_five_sphere_engine.py      the FIXED engine (exact incremental conflict bookkeeping, the driver, search())
    # EVOLVE-BLOCK-START ...
    <policy>                            propose_move(state, rng) [+ accept(move, delta, state, rng), init(state, rng)]
    # EVOLVE-BLOCK-END

Prompts show only the policy (program_view); answers (a whole policy, or SEARCH/REPLACE edits of it) are spliced back
into the engine (program_from_view); check_program rejects, before any evaluation, a program whose engine part differs
from the fixed engine, or whose policy redefines an engine name or touches the engine's private state. These are the
optional Problem hooks the loop and the prompt use when a problem defines them (problem.py).

The search returns {"construction": [[x, y, z], ...], "stats": {...}}: the engine's counters (moves, acceptance, when
the best was reached) become the score's detail and the evaluator feedback. evaluate() scores the points exactly
(NoFiveOnSphere660); certify() re-checks every 5-subset in pure Python integers, independently of numpy and of the
engine; save_if_record() writes data/constructions/6.60_medha_n<N>.json only for a certified set larger than the record.

Seed policies (seed_policy(variant)): "tabu", the default and the seed of every arm: conflict-driven tabu search one
point above the best valid set, with min-blocking growth (engine query block_gain) and ruin-and-regrow restarts when
stuck; it reaches 31-32 at n = 12 within 20 s. "plateau": the first seed (feasible-only plateau moves), which freezes at
its first maximal set; kept for reference only.

Budgets: a policy needs depth (a 10 s run is mostly construction), so 6.60p runs use full budgets of at least
DEFAULT_BUDGET_S = 60 s per program (run_discovery.py takes it as the --budget-s default for these problems).

Registered as 6.60p12 (record 33) and 6.60p11 (record 31).
"""

from __future__ import annotations

import ast
import itertools
import json
import re
from pathlib import Path

from ..problem import SEARCH_ENTRY, Score
from .no_five_sphere import NoFiveOnSphere660

SEEDS = Path(__file__).resolve().parent / "seeds"
ROOT = Path(__file__).resolve().parents[3]
START = "# EVOLVE-BLOCK-START: the policy (the only part a proposal may change)"
END = "# EVOLVE-BLOCK-END"
POLICY_ENTRY = "propose_move"
MAX_POLICY_LINES = 100               # the prompt asks for <= 80; longer is refused before evaluation
POLICY_PROMPT_LINES = 80
DEFAULT_BUDGET_S = 60.0              # full evaluation budget per policy program (seconds)
SEED_VARIANTS = {"tabu": "no_five_sphere_policy.py", "plateau": "no_five_sphere_policy_plateau.py"}
FORBIDDEN_NAMES = {"globals", "locals", "vars", "getattr", "setattr", "delattr", "exec", "eval", "compile",
                   "__import__", "open", "State", "search"}
STAT_KEYS = ("moves", "moves_per_s", "accept_share", "best_at_move", "best_at_s", "final_size", "final_violations",
             "bad_moves", "resets")

DIFF_INSTRUCTION = """Reply with one or more edits of the policy, each in exactly this form:
<<<<<<< SEARCH
(lines copied character for character from the policy, indentation included; keep each block short and unique)
=======
(the new lines)
>>>>>>> REPLACE
For a larger change you may instead reply with the complete policy in one ```python block."""


def points_of(construction):
    """The point list of a construction: the list itself, or the "construction" entry of the engine's result."""
    if isinstance(construction, dict):
        return construction.get("construction")
    return construction


def certify(construction) -> int:
    """The exact size of a valid set, or ValueError. Independent of numpy and of the engine: every 5-subset
    {a < b < c < d < p} is checked once, as the sign-free test K . lift(p) == K . lift(a) with K the integer cofactor
    vector of the 4-subset (a, b, c, d) in lifted coordinates (x, y, z, x^2+y^2+z^2), all in Python integers."""
    pts = points_of(construction)
    if not isinstance(pts, (list, tuple)) or not pts:
        raise ValueError("not a non-empty list of points")
    clean = []
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 3 or any(isinstance(v, bool) or not isinstance(v, int)
                                                                   for v in p):
            raise ValueError(f"not an integer point [x, y, z]: {p!r}")
        if min(p) < 0:
            raise ValueError(f"negative coordinate: {p!r}")
        clean.append(tuple(p))
    if len(set(clean)) != len(clean):
        raise ValueError("repeated points")
    W = [(x, y, z, x * x + y * y + z * z) for x, y, z in clean]
    m = len(W)
    for ia, ib, ic, id_ in itertools.combinations(range(m), 4):
        if id_ == m - 1:
            continue
        a = W[ia]
        b0, b1, b2, b3 = (W[ib][k] - a[k] for k in range(4))
        c0, c1, c2, c3 = (W[ic][k] - a[k] for k in range(4))
        d0, d1, d2, d3 = (W[id_][k] - a[k] for k in range(4))
        k0 = b1 * (c2 * d3 - c3 * d2) - b2 * (c1 * d3 - c3 * d1) + b3 * (c1 * d2 - c2 * d1)
        k1 = -(b0 * (c2 * d3 - c3 * d2) - b2 * (c0 * d3 - c3 * d0) + b3 * (c0 * d2 - c2 * d0))
        k2 = b0 * (c1 * d3 - c3 * d1) - b1 * (c0 * d3 - c3 * d0) + b3 * (c0 * d1 - c1 * d0)
        k3 = -(b0 * (c1 * d2 - c2 * d1) - b1 * (c0 * d2 - c2 * d0) + b2 * (c0 * d1 - c1 * d0))
        e = k0 * a[0] + k1 * a[1] + k2 * a[2] + k3 * a[3]
        for ip in range(id_ + 1, m):
            w = W[ip]
            if k0 * w[0] + k1 * w[1] + k2 * w[2] + k3 * w[3] == e:
                five = [list(clean[i]) for i in (ia, ib, ic, id_, ip)]
                raise ValueError(f"five points on a common sphere or plane: {five}")
    return m


def _policy_problems(tree: ast.Module, engine_names: set[str]) -> str | None:
    """Why a parsed policy may not run inside the engine (None: it may). The policy must define propose_move, must not
    rebind any engine name at module level (imports of numpy as np, time and itertools are allowed: same modules), must
    not declare engine names global, and must not touch private attributes or reflection builtins."""
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if POLICY_ENTRY not in defined:
        return f"the policy defines no top-level {POLICY_ENTRY}(state, rng)"
    same_module = {"np": "numpy", "time": "time", "itertools": "itertools"}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name in engine_names:
                return f"the policy redefines the engine's {stmt.name}"
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for al in stmt.names:
                bound = (al.asname or al.name).split(".")[0]
                module = al.name if isinstance(stmt, ast.Import) else None
                if bound in engine_names and same_module.get(bound) != module:
                    return f"the policy rebinds the engine's name {bound}"
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in engine_names:
                return f"the policy assigns the engine's name {node.id}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and set(node.names) & engine_names:
            return f"the policy declares the engine's names global: {sorted(set(node.names) & engine_names)}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"the policy uses a private attribute ({node.attr}); use the public state API"
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            return f"the policy uses {node.id}"
    return None


class NoFiveSpherePolicy660(NoFiveOnSphere660):
    """6.60 with a fixed engine: proposals change only the policy block."""

    direction = "max"
    editable_entry = POLICY_ENTRY
    default_budget_s = DEFAULT_BUDGET_S
    hints = (
        "AlphaEvolve's gain came from trying many different local-search methods (L3490-3492), and its runs started "
        "from scratch.",
        "The seed is conflict-driven tabu search at size best+1; other classic methods are beam search scored by the "
        "free cells left (block_gain), simulated annealing on violations, and large-neighbourhood ruin-and-recreate.",
        "state.blockers(c) lists the 4-point subsets whose sphere or plane passes through cell c; removing one point "
        "of each frees c.",
        "Four points of S on one circle or line make every fifth point degenerate, so they never coexist in a valid "
        "set of 5 or more.",
    )

    def __init__(self, n: int = 12):
        if not 3 <= n <= 24:
            raise ValueError("the engine supports 3 <= n <= 24")
        super().__init__(n)
        self.key = f"6.60p{n}"
        self.title = (f"no five points on a sphere or a plane in the {n} x {n} x {n} grid, by a local-search policy "
                      f"inside a fixed exact engine (lower bound on C_6.60({n}))")
        engine = (SEEDS / "no_five_sphere_engine.py").read_text()
        if "\n_N = 12\n" not in engine:
            raise RuntimeError("the engine file lost its _N = 12 line")
        self.engine = engine.replace("\n_N = 12\n", f"\n_N = {n}\n", 1).rstrip("\n") + "\n"
        self.prefix = self.engine + "\n\n" + START + "\n"
        tree = ast.parse(self.engine)
        names = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        self.engine_names = names

    # ------------------------------------------------------------------ the frame (Problem hooks)
    def seed_policy(self, variant: str = "tabu") -> str:
        return (SEEDS / SEED_VARIANTS[variant]).read_text()

    def seed_program(self, variant: str = "tabu") -> str:
        return self.compose(self.seed_policy(variant))

    def compose(self, policy: str) -> str:
        lines = [x for x in policy.strip("\n").split("\n") if x.strip() not in (START, END)
                 and not x.strip().startswith("# EVOLVE-BLOCK-")]
        return self.prefix + "\n".join(lines).strip("\n") + "\n" + END + "\n"

    def program_view(self, code: str) -> str:
        """The policy block of a program (what prompts show and novelty compares); the code itself without markers."""
        i, j = code.find(START), code.rfind(END)
        if i < 0 or j < i:
            return code
        return code[i + len(START):j].strip("\n") + "\n"

    def program_from_view(self, view: str, parent_code: str = "") -> str:
        """A whole program from an edited policy (a text that already holds the engine is returned as it is, for
        check_program to judge)."""
        return view if START in view or f"def {SEARCH_ENTRY}(" in view else self.compose(view)

    def check_program(self, code: str) -> str | None:
        """None if the program is the fixed engine plus an admissible policy, else why it is refused."""
        if code.count(START) != 1 or code.count(END) < 1:
            return "the program must be the fixed engine plus one policy block between the EVOLVE-BLOCK markers"
        i, j = code.find(START), code.rfind(END)
        if code[: i + len(START) + 1] != self.prefix:
            return "the engine part differs from the fixed engine (only the policy block may change)"
        tail = [x for x in code[j + len(END):].split("\n") if x.strip()]
        if any(not x.lstrip().startswith("#") for x in tail):
            return "code after the policy block (only the policy block may change)"
        policy = code[i + len(START):j]
        if sum(1 for x in policy.split("\n") if x.strip()) > MAX_POLICY_LINES:
            return f"the policy is longer than {MAX_POLICY_LINES} lines (keep it to about {POLICY_PROMPT_LINES})"
        try:
            tree = ast.parse(policy)
        except SyntaxError as e:
            return f"SyntaxError in the policy: {e.msg} (line {e.lineno})"
        return _policy_problems(tree, self.engine_names)

    def answer_instruction(self, budget_s: float, diff: bool) -> str:
        return ("Write an improved policy. Change how moves are chosen or accepted (the neighbourhood, move scoring, "
                "tabu, annealing, conflict-driven repair at a target size, restarts), not only its constants: an "
                f"unchanged copy is rejected. Return only the policy, at most {POLICY_PROMPT_LINES} lines: define "
                "propose_move (accept and "
                "init are optional); do not define search or State, and do not use names starting with an underscore. "
                + (DIFF_INSTRUCTION if diff else "Reply with the complete policy in one ```python block."))

    def prompt_block(self, hints: bool = False) -> str:
        n, rec = self.n, self.best_known
        advice = "".join(f"\nHint: {h}" for h in self.hints) if hints else ""
        return f"""Problem 6.60 (n = {n}): find a large set S of points of the grid {{0, ..., {n - 1}}}^3 with no five points on a \
common sphere or a common plane. The score is |S| for a valid set (checked exactly in integers). Records (AlphaEvolve): \
31 for n = 11 and 33 for n = 12; this run is n = {n}, so the target is {int(rec) + 1 if rec == rec else 'any'} or more.

You do not write the search. A fixed, exact local-search engine (identical in every run) holds S, starts from the best \
set found so far, calls your POLICY in a loop until its time is up, and returns the largest valid set it saw. You \
write only the policy: at most {POLICY_PROMPT_LINES} lines of Python (numpy is imported as np) defining
  propose_move(state, rng) -> move or None      (required; rng is a numpy Generator)
  accept(move, delta, state, rng) -> bool       (optional; default: accept when delta <= 0)
  init(state, rng)                              (optional; called once at the start)
A move is ("add", c), ("remove", p), ("swap", p, c) (remove p, then add c), ("reset",) (back to the best valid set \
found so far), or a list of add/remove/swap moves applied together with one accept decision on their total delta. \
Cells are integers c = (x*n + y)*n + z; p must be in S and c outside it; impossible moves are ignored and counted. \
delta is the change in state.violations, the number of 5-subsets of S on a common sphere or plane. S may hold \
violations for a while, but only valid sets (violations == 0) count.
The state (read-only, exact):
  state.points() (cells of S), state.size, state.violations, state.n, state.ncell
  state.free_cells(): cells outside S whose addition creates no violation
  state.block[c]: for c outside S, the violations adding c creates; for p in S, the violations containing p
  state.conflicts(): block of each point of state.points()
  state.swap_deltas(p): array over all cells, the delta of ("swap", p, c)
  state.swap_matrix(): (points(), D) with D[i, c] the delta of ("swap", points()[i], c), all points at once
  state.blocks_if_added(c) / state.block_gain(c): the free cells adding c would block / how many (cached until S changes)
  state.add_delta(c), state.remove_delta(p), state.swap_delta(p, c)
  state.blockers(c): the 4-point subsets of S (rows of 4 cells) whose sphere or plane passes through c
  state.coords[c] (x, y, z), state.cell(x, y, z), state.in_set[c], state.last_changed[c] (step of its last change)
  state.step, state.since_best, state.best_step, state.best_size, state.time_left(), state.memory (your own data)
Costs: applying an add or swap at 30+ points takes about 5 ms (it finds the spheres through the new point exactly), \
and so does a first block_gain(c); swap_matrix() and the other read-only helpers take well under 1 ms. So choose moves \
with the delta helpers before proposing them.{advice}"""

    # ------------------------------------------------------------------ scoring
    def evaluate(self, construction) -> Score:
        stats = construction.get("stats") if isinstance(construction, dict) else None
        s = super().evaluate(points_of(construction))
        if not s.valid or not isinstance(stats, dict):
            return s
        extra = {k: stats[k] for k in STAT_KEYS if isinstance(stats.get(k), (int, float))
                 and not isinstance(stats.get(k), bool)}
        return Score(True, s.value, s.reason, {**s.detail, **extra})

    def diagnostics(self, construction) -> str:
        st = construction.get("stats") if isinstance(construction, dict) else None
        pts = points_of(construction) or []
        if not isinstance(st, dict):
            return f"{len(pts)} points"
        return (f"{len(pts)} points; the policy made {st.get('moves')} proposals ({st.get('moves_per_s')}/s), "
                f"{100 * float(st.get('accept_share', 0)):.1f}% applied, {st.get('bad_moves')} impossible, "
                f"{st.get('resets')} resets; its best set was reached at proposal {st.get('best_at_move')} "
                f"({st.get('best_at_s')} s); at the end S had {st.get('final_size')} points and "
                f"{st.get('final_violations')} violations")

    # ------------------------------------------------------------------ records
    def save_if_record(self, construction, meta: dict | None = None, root: Path | str | None = None) -> Path | None:
        """Certify the set and, only if it beats the record (and any earlier medha file), write
        data/constructions/6.60_medha_n<N>.json. Returns the path written, or None."""
        pts = points_of(construction)
        s = NoFiveOnSphere660.evaluate(self, pts)
        if not s.valid:
            return None
        try:
            size = certify(pts)
        except ValueError:
            return None
        if not self.beats(float(size)):
            return None
        path = Path(root or ROOT / "data" / "constructions") / f"6.60_medha_n{self.n}.json"
        if path.exists():
            try:
                if json.loads(path.read_text()).get("size", 0) >= size:
                    return None
            except (OSError, ValueError):
                pass
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"problem": "6.60", "n": self.n, "size": size, "record_before": self.best_known,
               "method": "medha: fixed exact local-search engine + evolved policy (problem 6.60p)",
               "certified": f"pure-integer check of all C({size},5) five-point subsets (no_five_sphere_policy.certify) "
                            "and the int64 scorer (NoFiveOnSphere660.evaluate)",
               "construction": sorted([int(v) for v in p] for p in pts), **(meta or {})}
        path.write_text(json.dumps(rec, indent=1, default=str))
        return path


def policy_lines(code: str) -> int:
    """Non-blank lines of a program's policy block (a report metric)."""
    i, j = code.find(START), code.rfind(END)
    body = code[i + len(START):j] if 0 <= i < j else code
    return sum(1 for x in body.split("\n") if x.strip() and not re.match(r"\s*#", x))


__all__ = ["NoFiveSpherePolicy660", "certify", "points_of", "policy_lines", "START", "END", "POLICY_ENTRY"]
