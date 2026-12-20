"""Structured-family mode: the model writes a short PARAMETRISED CONSTRUCTION FAMILY; a fixed strong optimiser fits its
parameters; the problem's exact scorer certifies the result.

Why (measured 19 Dec 2026): open models are poor at tuning a local search, which classical optimisers do better, while
AlphaEvolve-style wins come from structure plus optimisation. So the model contributes only the structure (the shape
class: its basis, endpoint behaviour, symmetry, parametrisation, starting values) and the fitting is a fixed engine,
identical in every run, so a gain is the family's.

The program a run evaluates (the same "fixed part + editable block" frame as 6.60p, problems/no_five_sphere_policy.py,
so the loop needs no change: the optional Problem hooks compose / program_view / program_from_view / check_program /
editable_hooks / hook_for / answer_instruction):

    <objective part>      the problem's: DOMAIN, N_DEFAULT, EVALS_DEFAULT, project(h), objective(h), smooth(h, beta),
                          finalize(h) (problems/*_family.py)
    <engine>              seeds/structured_engine.py: helpers (grid, unit, pw_linear, cos_series, sin_series, bump, edge,
                          sigmoid, softplus), multi-start L-BFGS on a log-sum-exp smoothing with continuation (analytic
                          gradient in the heights x forward-difference Jacobian of the family), Nelder-Mead polish on the
                          exact score for <= 12 parameters, a budget in family calls (deterministic), search()
    # EVOLVE-BLOCK-START ...
    <family>              family(params, n) -> heights, init_params(rng) -> list [, describe() -> str, own helpers]
    # EVOLVE-BLOCK-END

search(best, budget_s, seed) returns {"construction": heights, "params": [...], "stats": {...}, "describe": str}; the
problem scores the heights with the base problem's exact scorer (evaluate) and records the fit's stats as detail and
feedback (diagnostics). `best` is ignored except as options: a start {"n": N, "evals": E, "starts": S} sets the
discretisation and the budget (graded cases and promotions use it); every run fits the family from init_params, so its
score is the FAMILY's, not the archive's best construction polished again.

Graded mode (grading.py's hooks, on the class): CASES fixed seeds at the target n with the default budget; grade = minus
the mean of the case scores (scores are minimised; an invalid case counts as the base problem's constant function).

Maximised problems (6.3s, 6.6s): the engine always MINIMISES objective(h), so their objective parts return minus the score
(smooth() likewise); the problem's evaluate() is still the base problem's exact score (higher is better), the grade is
plus the mean of the case scores, and the diagnostics show the engine's per-start values with the sign flipped back.

check_program refuses, before evaluation: a changed fixed part, a block without family and init_params, a block longer
than MAX_BLOCK_LINES lines or MAX_BLOCK_CHARS characters (no hard-coded constructions), a rebinding of a fixed-part name,
a use of a fixed-part name other than the documented helpers (the family must not call the scorer or the optimiser),
imports other than numpy and math, private attributes and reflection builtins, and calls of undefined functions.
"""

from __future__ import annotations

import ast
import builtins
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path
from typing import Callable

from .grading import Case
from .problem import SEARCH_ENTRY, Problem, Score

ENGINE_PATH = Path(__file__).resolve().parent / "seeds" / "structured_engine.py"
ROOT = Path(__file__).resolve().parents[2]
START = "# EVOLVE-BLOCK-START: the family (the only part a proposal may change)"
END = "# EVOLVE-BLOCK-END"
FAMILY_ENTRY = "family"
REQUIRED = ("family", "init_params")
MAX_BLOCK_LINES = 80
MAX_BLOCK_CHARS = 6000
HELPERS = frozenset({"grid", "unit", "pw_linear", "cos_series", "sin_series", "bump", "edge", "sigmoid", "softplus",
                     "DOMAIN", "MAX_PARAMS"})
MODULES = {"np": "numpy", "math": "math"}
FORBIDDEN_NAMES = {"globals", "locals", "vars", "getattr", "setattr", "delattr", "exec", "eval", "compile",
                   "__import__", "open", "input", SEARCH_ENTRY}
STAT_KEYS = ("evals", "eval_budget", "n", "n_params", "params_added", "starts", "best_start", "lbfgs_steps", "nm_evals",
             "family_failures", "polished", "time_capped", "seconds")
DEFAULT_BUDGET_S = 40.0            # the time cap per program (the budget that counts is the family-call budget)

DIFF_INSTRUCTION = """Reply with one or more edits of the family, each in exactly this form:
<<<<<<< SEARCH
(lines copied character for character from the family, indentation included; keep each block short and unique)
=======
(the new lines)
>>>>>>> REPLACE
For a larger change you may instead reply with the complete family in one ```python block."""

SUBSTANTIVE = ("Make ONE substantive change to the FAMILY, and name it first: start your answer with a line "
               "`IDEA: <one sentence>`. Good changes: a different basis for the shape, a new endpoint term, a symmetry "
               "imposed or broken, a new feature (a dip, a spike, an oscillation) with fitted parameters, a better "
               "conditioned parametrisation, or starting values that reach a better basin. The engine refits every "
               "family from init_params, so changing only a starting value or a constant rarely changes the result: an "
               "exact copy is rejected, and a change whose fitted scores come out bit for bit the same counts for "
               "nothing.")

TRIED_HEADER = ("Already tried from the family to improve (and lately in this run), with what came of it; do not repeat "
                "these (an exact copy is rejected; a change with bit-identical fitted scores counts for nothing):")

HOOKS = {"family": "family(params, n) -> heights", "init_params": "init_params(rng) -> list",
         "describe": "describe() -> str"}

SEARCH_DIRECTIONS = (
    ("basis of the shape", "family",
     "the functions the heights are built from: e.g. a cosine series (cos_series), a piecewise-linear profile on K "
     "knots (pw_linear), Gaussian bumps with fitted centres and widths (bump), or a sum of two of these"),
    ("endpoint behaviour", "family",
     "how f behaves near the ends of the domain: a fitted power law edge(u, alpha) (alpha < 0 a spike, alpha > 0 a soft "
     "zero), separate amplitudes for the outermost steps, or a jump of fitted size and width"),
    ("starting values", "init_params",
     "where the starts begin: a shape close to good ones, a per-parameter scale, and a random spread drawn from rng so "
     "that the starts explore different basins"),
    ("oscillation and fine structure", "family",
     "add a few higher-frequency modes with fitted amplitudes, or a periodic modulation with a fitted period and phase, "
     "on top of the smooth shape"),
    ("parameter conditioning", "family",
     "reparametrise so each parameter has a similar, well-scaled effect: log-widths, softplus amplitudes, knot "
     "positions as cumulative sums of positive steps, coefficients scaled down with their frequency"),
    ("degrees of freedom", "family",
     "the number of parameters: more where the fit is binding, fewer where it is not; each parameter costs one family "
     "call per gradient, so the engine fits a smaller family more thoroughly"),
)

WORKED_GUIDANCE = (
    "A smooth body plus endpoint terms: heights = cos_series(u, c) + a * edge(u, alpha) with c a few cosine "
    "coefficients and (a, alpha) fitted; init_params returns c near [1, 0, 0, ...], a near 0.5, alpha near -0.3, with a "
    "small rng spread.",
    "A piecewise-linear profile: heights = pw_linear(u, v) with v on 16 to 32 knots (one parameter each), started from a "
    "good smooth shape plus rng noise: the optimiser can then bend the shape locally where the score is binding.",
    "A sum of fitted bumps: heights = base + sum_j a_j * bump(u, c_j, w_j) with 4 to 8 bumps, the centres kept in "
    "order (cumulative sums of softplus steps) and the widths as exp(log-width), so the optimiser can move features.",
)


def fixed_names(src: str) -> set[str]:
    """The module-level names a source text binds (functions, classes, assignments, imports)."""
    names = set()
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return names


def block_problems(tree: ast.Module, fixed: set[str], helpers: frozenset = HELPERS,
                   required: tuple = REQUIRED, needs: str = "family(params, n) and init_params(rng)") -> str | None:
    """Why a parsed family block may not run inside the fixed part (None: it may); `helpers`: the fixed-part names a
    family may use (a hybrid problem adds base_heights); `required` / `needs`: the functions the block must define, and
    how the refusal names them (another framed problem, e.g. bin packing's priority(item, bins_remaining, params))."""
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in required:
        if name not in defined:
            return f"the family block defines no top-level {name}() (it needs {needs})"
    own = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name in fixed:
                return f"the family block redefines the fixed part's {stmt.name}"
            own.add(stmt.name)
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for al in stmt.names:
                module = al.name if isinstance(stmt, ast.Import) else None
                bound = (al.asname or al.name).split(".")[0]
                if module not in ("numpy", "math") or MODULES.get(bound, module) != module:
                    return "the family block may import only numpy (as np) and math"
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if node.id in fixed:
                    return f"the family block assigns the fixed part's name {node.id}"
                own.add(node.id)
    bound = set(dir(builtins)) | set(MODULES) | helpers | own
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.alias):
            bound.add((node.asname or node.name).split(".")[0])
    locals_ = set()                                    # names bound inside the block's functions (may shadow helpers)
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            locals_.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            locals_.add(node.id)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and set(node.names) & fixed:
            return f"the family block declares the fixed part's names global: {sorted(set(node.names) & fixed)}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"the family block uses a private attribute ({node.attr})"
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                return f"the family block uses {node.id}"
            if node.id in fixed and node.id not in helpers and node.id not in MODULES and node.id not in locals_:
                return (f"the family block uses the fixed part's {node.id}; a family may call only the helpers "
                        f"{', '.join(sorted(helpers - {'DOMAIN', 'MAX_PARAMS'}))} (and numpy, math)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in bound:
            return f"the family block calls {node.func.id}(), which it never defines (it would crash with NameError)"
    return None


def unwrap(construction):
    """The base problem's construction: the engine result's "construction" entry, else the construction itself (a list of
    heights, or a dict such as 6.6's {"steps_per_unit", "heights"})."""
    if isinstance(construction, dict) and "construction" in construction:
        return construction["construction"]
    return construction


class StructuredFamily(Problem):
    """A continuous step-function problem as a structured-family problem: proposals change only the family block.

    Subclasses (problems/*_family.py) set: base (the scored problem), key, title, objective_src (the objective part),
    seed_families {variant: block}, statement (the problem as the prompt states it), projection (what project() does to
    the family's heights, for the prompt), worst_value (a case's result when it fails), and optionally
    extra_directions, hints; a subclass may add fixed data and helpers after the engine (extra_fixed_src(), helpers)."""

    base: Problem
    objective_src: str
    seed_families: dict[str, str]
    statement: str = ""
    projection: str = ""
    worst_value: float = math.nan
    extra_directions: tuple = ()
    editable_entry = FAMILY_ENTRY
    default_budget_s = DEFAULT_BUDGET_S
    worked_guidance = WORKED_GUIDANCE
    substantive_instruction = SUBSTANTIVE     # prompt.py: worded for families, true in value and graded mode alike
    tried_header = TRIED_HEADER
    block_name = "family"             # what prompts call the editable block (prompt.py's hook instruction)
    helper_api = ""                    # the helpers are part of prompt_block (a family needs them to be written at all)
    helpers = HELPERS                  # the fixed-part names a family may use
    CASES = 3
    SEED_BASE = 4400
    grade_noise = 0.0
    grade_about = ("minus the mean of the case scores (the score is minimised, so a higher grade is a lower score); "
                   "every case fits the family from scratch with the same family-call budget")

    def __init__(self, n: int | None = None, evals: int | None = None):
        self.direction = self.base.direction
        self.prior_best, self.best_known = self.base.prior_best, self.base.best_known
        self.source = self.base.source
        self.engine = ENGINE_PATH.read_text()
        extra = self.extra_fixed_src().strip("\n")
        self.prefix = (self.objective_src.strip("\n") + "\n\n\n" + self.engine.strip("\n") + "\n\n\n"
                       + (extra + "\n\n\n" if extra else "") + START + "\n")
        ns: dict = {}
        exec(compile(self.objective_src, "<objective>", "exec"), ns)       # our own text: read its defaults
        self.n = int(n or ns["N_DEFAULT"])
        self.evals = int(evals or ns["EVALS_DEFAULT"])
        if n or evals:                                                     # a resized instance: its own defaults
            self.prefix = self.prefix.replace(f"N_DEFAULT = {ns['N_DEFAULT']}\n", f"N_DEFAULT = {self.n}\n", 1) \
                .replace(f"EVALS_DEFAULT = {ns['EVALS_DEFAULT']}\n", f"EVALS_DEFAULT = {self.evals}\n", 1)
        self.fixed = fixed_names(self.prefix)
        self.search_directions = tuple(self.extra_directions) + SEARCH_DIRECTIONS
        self.starts = 4

    def extra_fixed_src(self) -> str:
        """Fixed code placed after the engine, before the family block (e.g. a hybrid problem's base construction)."""
        return ""

    # ------------------------------------------------------------------ the base problem
    def describe(self) -> str:
        return self.base.describe()

    def baseline(self):
        return self.base.baseline()

    # ------------------------------------------------------------------ the frame (Problem hooks)
    def seed_family(self, variant: str = "simple") -> str:
        return self.seed_families[variant]

    def seed_program(self, variant: str = "simple") -> str:
        return self.compose(self.seed_family(variant))

    def compose(self, block: str) -> str:
        lines = [x for x in block.strip("\n").split("\n") if not x.strip().startswith("# EVOLVE-BLOCK-")]
        return self.prefix + "\n".join(lines).strip("\n") + "\n" + END + "\n"

    def program_view(self, code: str) -> str:
        i, j = code.find(START), code.rfind(END)
        if i < 0 or j < i:
            return code
        return code[i + len(START):j].strip("\n") + "\n"

    def program_from_view(self, view: str, parent_code: str = "") -> str:
        return view if START in view or f"def {SEARCH_ENTRY}(" in view else self.compose(view)

    def check_program(self, code: str) -> str | None:
        if code.count(START) != 1 or code.count(END) < 1:
            return "the program must be the fixed part plus one family block between the EVOLVE-BLOCK markers"
        i, j = code.find(START), code.rfind(END)
        if code[: i + len(START) + 1] != self.prefix:
            return "the fixed part differs (only the family block may change)"
        tail = [x for x in code[j + len(END):].split("\n") if x.strip()]
        if any(not x.lstrip().startswith("#") for x in tail):
            return "code after the family block (only the family block may change)"
        block = code[i + len(START):j]
        if sum(1 for x in block.split("\n") if x.strip()) > MAX_BLOCK_LINES:
            return f"the family block is longer than {MAX_BLOCK_LINES} lines"
        if len(block) > MAX_BLOCK_CHARS:
            return f"the family block is longer than {MAX_BLOCK_CHARS} characters (no hard-coded constructions)"
        try:
            tree = ast.parse(block)
        except SyntaxError as e:
            return f"SyntaxError in the family block: {e.msg} (line {e.lineno})"
        return block_problems(tree, self.fixed, self.helpers)

    def editable_hooks(self, code: str) -> dict[str, str]:
        hooks = dict(HOOKS)
        try:
            tree = ast.parse(self.program_view(code))
        except SyntaxError:
            return hooks
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name not in hooks:
                hooks[fn.name] = f"{fn.name}({ast.unparse(fn.args)})"
        return hooks

    def hook_for(self, wanted: str, code: str) -> str:
        return wanted if wanted in self.editable_hooks(code) else FAMILY_ENTRY

    def answer_instruction(self, budget_s: float, diff: bool) -> str:
        return ("Write an improved family. Change the SHAPE CLASS (the basis, the endpoint behaviour, symmetry, which "
                "parameters there are and how they enter), not only the starting values: an unchanged copy is "
                f"rejected. Return only the family block, at most {MAX_BLOCK_LINES} lines: define family(params, n) and "
                "init_params(rng) (describe() and helpers of your own are optional); do not define search, do not "
                "redefine the helpers, and do not use names starting with an underscore. "
                + (DIFF_INSTRUCTION if diff else "Reply with the complete family block in one ```python block."))

    def prompt_block(self, hints: bool = False) -> str:
        advice = "".join(f"\nHint: {h}" for h in self.hints) if hints else ""
        return f"""Problem {self.key}: {self.title}
{self.statement.strip()}

You do not write the optimiser. You write a PARAMETRISED FAMILY of step functions, at most {MAX_BLOCK_LINES} lines of \
Python (numpy is imported as np, and math), defining
  family(params, n) -> heights   (required) n numbers: the heights of f on n equal steps of the domain; params is a \
numpy array of floats
  init_params(rng) -> list       (required) the starting values; its length is the number of parameters K \
(1 <= K <= 64); rng is a numpy Generator: use it to spread the starts
  describe() -> str              (optional) one line naming the family
A fixed engine (identical in every run) fits the parameters: {self.starts} starts, each from init_params(rng), each \
L-BFGS on a log-sum-exp smoothing of the score whose sharpness rises in 5 stages; the gradient is exact in the heights \
and by forward differences in the parameters, so one step costs K + 1 family calls; then the best start is polished \
(Nelder-Mead on the exact score when K <= 12). The budget is {self.evals} family calls per run, at n = {self.n} steps. \
{self.projection.strip()} The program's score is the exact score of the best heights the fit reached. So what matters \
is the SHAPE CLASS: a family that contains better functions, with few well-scaled parameters the optimiser can fit.
Helpers you may call (all take u = unit(n), the step midpoints scaled to [0, 1], or any array):
  unit(n), grid(n) (the midpoints in the domain {self.domain_text()}), pw_linear(u, values) (linear through values on \
equally spaced knots of [0, 1]), cos_series(u, c) = sum c[k] cos(k pi u), sin_series(u, c) = sum c[k] sin((k+1) pi u), \
bump(u, center, width) (Gaussian), edge(u, alpha) = (4u(1-u))^alpha, sigmoid(z), softplus(z).{advice}"""

    def domain_text(self) -> str:
        ns: dict = {}
        exec(compile(self.objective_src, "<objective>", "exec"), ns)
        lo, hi = ns["DOMAIN"]
        return f"[{lo:g}, {hi:g}]"

    # ------------------------------------------------------------------ scoring
    def evaluate(self, construction) -> Score:
        s = self.base.evaluate(unwrap(construction))
        stats = construction.get("stats") if isinstance(construction, dict) else None
        if not s.valid or not isinstance(stats, dict):
            return s
        extra = {k: stats[k] for k in STAT_KEYS if isinstance(stats.get(k), (int, float))}
        extra = {k: (int(v) if isinstance(v, bool) else v) for k, v in extra.items()}
        if isinstance(construction.get("describe"), str) and construction["describe"]:
            extra["family"] = construction["describe"][:120]
        return Score(True, s.value, s.reason, {**s.detail, **extra})

    def diagnostics(self, construction) -> str:
        st = construction.get("stats") if isinstance(construction, dict) else None
        if not isinstance(st, dict):
            return ""
        flip = -1.0 if self.direction == "max" else 1.0          # the engine minimises minus a maximised score
        vals = ", ".join("failed" if v is None else f"{flip * v:.7g}" for v in st.get("start_values") or [])
        params = construction.get("params") or []
        shown = ", ".join(f"{p:.4g}" for p in params[:12]) + (", ..." if len(params) > 12 else "")
        desc = construction.get("describe") or ""
        return ((f"family: {desc}; " if desc else "")
                + f"{st.get('n_params')} parameters"
                + (f" ({st['params_added']:+d} against init_params: family read a different number)"
                   if st.get("params_added") else "")
                + f"; {st.get('evals')} of {st.get('eval_budget')} family calls, {st.get('lbfgs_steps')} L-BFGS steps; "
                + f"best value per start: {vals} (best start {st.get('best_start')}); "
                + ("polished; " if st.get("polished") else "")
                + (f"{st['family_failures']} family calls failed (nan or an exception); "
                   if st.get("family_failures") else "")
                + ("cut short by the time cap; " if st.get("time_capped") else "")
                + f"fitted params: [{shown}]")

    # ------------------------------------------------------------------ graded mode (grading.py hooks)
    def benchmark(self) -> list[Case]:
        return [Case(f"seed{k + 1}", {"n": self.n, "evals": self.evals}, self.default_budget_s, self.SEED_BASE + k,
                     f"the family fitted from init_params with seed {k + 1}, n = {self.n}, {self.evals} family calls")
                for k in range(self.CASES)]

    def grade(self, results: list[dict]) -> float:
        vals = [r["value"] if r["valid"] and math.isfinite(r["value"]) else self.worst_value for r in results]
        return statistics.fmean(vals) if self.direction == "max" else -statistics.fmean(vals)

    def promote_start(self, best):
        return {"n": self.n, "evals": 4 * self.evals}

    # ------------------------------------------------------------------ hybrid-aware promotion (loop refine_k > 0)
    refiner: Callable = None           # refiner(heights, n=, iters=, cycles=) -> dict (problems/signed_refine.refine)

    @property
    def can_refine(self) -> bool:
        return type(self).refiner is not None

    def refine(self, construction, n: int, iters: int, cycles: int) -> dict | None:
        """The classical refinement of a fitted family's heights (deterministic: budgeted in iterations), certified
        exactly. None when the problem has no refiner or the construction (or the refined one) is invalid. Otherwise the
        refiner's dict with "value" the EXACT refined score (as a float; "certified" the exact rational as a string),
        "value_float" the refiner's float score, and "from_value" the construction's own score."""
        if not self.can_refine:
            return None
        h = unwrap(construction)
        s = self.base.evaluate(h)
        if not s.valid:
            return None
        res = type(self).refiner(list(h), n=n, iters=iters, cycles=cycles)
        if not self.base.evaluate(res["heights"]).valid:
            return None
        try:
            exact = self.certify(res["heights"])
        except ValueError:
            return None
        return {**res, "value_float": res["value"], "value": float(exact), "certified": str(exact),
                "from_value": s.value}

    # ------------------------------------------------------------------ records
    certify_fn: Callable = None
    record_name: str = ""

    def certify(self, construction) -> Fraction:
        return type(self).certify_fn(unwrap(construction))

    def save_if_record(self, construction, meta: dict | None = None, root: Path | str | None = None) -> Path | None:
        """Certify the heights exactly and, only if they beat the record, write data/constructions/<record_name>.json."""
        h = unwrap(construction)
        if not self.base.evaluate(h).valid:
            return None
        try:
            exact = self.certify(h)
        except ValueError:
            return None
        if not self.beats(float(exact)):
            return None
        path = Path(root or ROOT / "data" / "constructions") / f"{self.record_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"problem": self.base.key, "certified_exact": str(exact), "value": float(exact),
               "record_before": self.best_known, "method": f"medha structured family (problem {self.key})",
               "params": construction.get("params") if isinstance(construction, dict) else None,
               **(dict(h) if isinstance(h, dict) else {"heights": list(h)}), **(meta or {})}
        path.write_text(json.dumps(rec, indent=1, default=str))
        return path


def block_lines(code: str) -> int:
    """Non-blank, non-comment lines of a program's family block (a report metric)."""
    i, j = code.find(START), code.rfind(END)
    body = code[i + len(START):j] if 0 <= i < j else code
    return sum(1 for x in body.split("\n") if x.strip() and not x.strip().startswith("#"))


__all__ = ["StructuredFamily", "block_problems", "fixed_names", "unwrap", "block_lines", "START", "END", "HELPERS",
           "FAMILY_ENTRY", "MAX_BLOCK_LINES", "SEARCH_DIRECTIONS", "WORKED_GUIDANCE"]
