"""Problem 6.4(b) as a SEARCH-PROGRAM problem (registered 6.4bp): the model writes the search strategy, a fixed engine
owns the objective, the optimiser and the budget, and the exact scorer certifies.

Why (measured 21 Dec 2026, docs/results.html §3.2.1): in the structured-family mode (6.4bs) the model's families were
clearly better than random ones (18 and 19 beat the seed in two seeds, against at most 1), but the in-loop refiner, which
frees every height, brings nearly any reasonable start to one of many different local optima near 1.4545. A random-family
control then reached the LLM arms' values, so the gain could not be credited to the model. What separates 1.4545 from
the Einstein Arena's 1.4523 (and the best known 1.4513, below) is the search between basins, not the starting point. So the model now writes that search.

The program evaluated (the "fixed part + editable block" frame of 6.60p and 6.4bs, so the loop needs no change):

    seeds/signed_search_engine.py   the FIXED engine: Engine (polish = L-BFGS with continuation on the log-sum-exp
                                    soft maximum, score, autoconv, resample, best), the units budget, search()
    # EVOLVE-BLOCK-START ...
    <strategy>                      strategy(eng, rng) [+ own helpers and NAME = number constants]
    # EVOLVE-BLOCK-END

The budget is counted in engine units (objective-and-gradient evaluations scaled by n), not seconds, so a grade does not
depend on the machine (Kaggle for the LLM arm, the Mac for the controls); the wall-clock budget is a safety cap only, and
a case that hit it says so (time_capped). A strategy's own numpy work is not charged, but it runs under the same cap.

Graded cases (benchmark()): CASES fixed starts, each a CONVERGED local optimum of R_b at n = 600 with a different shape
(data/benchmarks/6.4bp_cases.json, made by scripts/eval/make_cases_64bp.py from our constructions), each with the same
units budget and a fixed seed. Polishing alone cannot improve such a start, so a grade above the seed's means the
strategy escapes to better basins under the same compute. This is the diversity pressure: no separate novelty bonus.
grade = minus the mean of the cases' final R_b.

Record track: promote_start starts the promotion runs from the better of the run's best construction and our certified
record base (RECORD_BASE, n = 2400), with PROMOTE_UNITS units; save_if_record certifies exactly
(signed_autocorrelation.certify, variant b) and writes data/constructions/6.4b_medha_search.json only below best_known.

Controls (no model; same engine, cases, budget and grading): --control (the seed strategy, rerun), --mutation-control (the
seed with its NAME = number constants perturbed: the engine's constants are lowercase or MAX_*, so only the block's are
tunable), --family-control random (control_proposer: random strategies from a fixed grammar of moves, acceptance rules and
polish settings, problems/signed_search_control.py).

check_program refuses, before evaluation: a changed fixed part, a block without strategy(), a block over MAX_BLOCK_LINES
lines or MAX_BLOCK_CHARS characters, rebinding or using a fixed-part name (Engine, BudgetSpent, search, the internals),
private attributes (eng._anything), reflection builtins, imports other than numpy and math, calls of undefined
functions, and a bare `except:` or `except BaseException` (which would swallow the budget stop).
"""

from __future__ import annotations

import ast
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path

from ..grading import Case
from ..problem import SEARCH_ENTRY, Problem, Score
from ..structured import block_problems, fixed_names, unwrap
from .signed_autocorrelation import SignedAutocorrelation64, certify as certify64

ENGINE_PATH = Path(__file__).resolve().parents[1] / "seeds" / "signed_search_engine.py"
ROOT = Path(__file__).resolve().parents[3]
CASES_PATH = ROOT / "data" / "benchmarks" / "6.4bp_cases.json"
RECORD_BASE = ROOT / "data" / "constructions" / "6.4b_medha_llm32b_s11_n2400.json"
START = "# EVOLVE-BLOCK-START: the strategy (the only part a proposal may change)"
END = "# EVOLVE-BLOCK-END"
STRATEGY_ENTRY = "strategy"
MAX_BLOCK_LINES = 90
MAX_BLOCK_CHARS = 6000
HELPERS = frozenset({"MAX_N"})
CASE_UNITS = 120000            # units per graded case: ~22 s on the Mac (calibrate_64bp.py, 21 Dec 2026)
PROMOTE_UNITS = 400000         # a promotion from the n = 2400 record base (4 units per evaluation)
# wall-clock safety cap per case (the units budget is what counts). 120 s until 23 Dec 2026: the L canary on Kaggle
# (2.6-3.5x slower than the Mac) hit the 0.9 x 120 = 108 s cap in 7 of 12 child cases, so those strategies were graded on
# 82-89% of their units. No S/M/R case ever hit the cap on the Mac and strategies cannot read the clock, so raising it
# changes no control result (research/PREREG_64bp.md, amendment of 23 Dec, after the canary).
DEFAULT_BUDGET_S = 480.0
STAT_KEYS = ("units", "units_budget", "n_start", "n_out", "start_value", "gain", "time_capped", "seconds", "polishes",
             "scores", "autoconvs", "evals", "improvements")

SEED_KICK = '''KICK = 0.01
CBETA = 3000.0
STAGES = 9
ITERS = 400


def strategy(eng, rng):
    # the incumbent (scripts/eval/lbfgs_6_4.py's restart cycles): from the best heights, an additive Gaussian kick of
    # KICK times the RMS height, re-polished from sharpness CBETA up; keep only improvements
    x, v = eng.polish(eng.start)
    while True:
        y = x + KICK * math.sqrt(float(x @ x) / x.size) * rng.standard_normal(x.size)
        y, w = eng.polish(y, beta_min=CBETA, stages=STAGES, iters=ITERS)
        if w < v:
            x, v = y, w
'''

SEED_VARIANTS = {"kick": SEED_KICK}

DIFF_INSTRUCTION = """Reply with one or more edits of the strategy, each in exactly this form:
<<<<<<< SEARCH
(lines copied character for character from the strategy, indentation included; keep each block short and unique)
=======
(the new lines)
>>>>>>> REPLACE
For a larger change you may instead reply with the complete strategy in one ```python block."""

SUBSTANTIVE = ("Make ONE substantive change to the SEARCH STRATEGY, and name it first: start your answer with a line "
               "`IDEA: <one sentence>`. Good changes: a different kind of move (where and how the heights are perturbed), "
               "a different acceptance rule, a population or recombination of solutions, a multi-resolution schedule, "
               "moves aimed at where the autoconvolution touches its maximum, or a better split of the budget between "
               "exploring and polishing. Every case starts at a converged local optimum, so a strategy that only polishes "
               "gains nothing: an exact copy is rejected, and a change whose results are bit for bit the same counts for "
               "nothing.")
TRIED_HEADER = ("Already tried from the strategy to improve (and lately in this run), with what came of it; do not repeat "
                "these (an exact copy is rejected; a change with bit-identical results counts for nothing):")
HOOKS = {"strategy": "strategy(eng, rng)"}

SEARCH_DIRECTIONS = (
    ("move design", "strategy",
     "what a move does to the heights: an isotropic kick, a kick on one interval, smooth (low-frequency) noise, a "
     "multiplicative perturbation, resetting or reflecting a segment, or moving mass between regions"),
    ("targeted moves", "strategy",
     "use eng.autoconv(x) to see where r = 2n (x (*) x) / (sum x)^2 sits at its maximum (about half of t does, at a "
     "converged optimum) and perturb the heights that feed those lags, or the ones that do not"),
    ("acceptance and memory", "strategy",
     "which moves to keep: greedy, threshold or Metropolis acceptance on R_b, restarts from the best after a run of "
     "failures, or a small tabu memory of visited shapes"),
    ("population and recombination", "strategy",
     "keep several solutions and combine them: blend two, splice the left part of one with the right part of another, "
     "or pick the parent of each move by rank"),
    ("resolution schedule", "strategy",
     "explore at a coarse resolution (eng.resample to fewer steps: each step is cheaper) and polish at the full one, "
     "or refine to more steps at the end (the score usually drops a little with n, but each step costs more)"),
    ("budget split", "strategy",
     "how many units go to exploration and how many to polishing; how sharp (beta_min, stages) and how long (iters) a "
     "polish should be for a move to be judged fairly"),
)

WORKED_GUIDANCE = (
    "Basin hopping: keep (x, v); each round, y = x plus noise on a random interval of 5 to 20% of the steps, polished "
    "briefly (beta_min 3e3, iters 100); accept y if eng.score is lower, or with a small Metropolis probability; every "
    "few rounds polish the best fully.",
    "A population: polish 4 perturbed copies of the start briefly, keep the 2 best, make children by splicing the two "
    "at a random cut and polishing; return to the single best for a full polish when few units are left.",
    "Coarse to fine: resample the start to n / 2 steps, explore there with large moves (each polish costs half), then "
    "resample the best back to n steps and polish fully.",
)


class SignedSearch64b(Problem):
    """6.4(b), search-program mode: proposals change only the strategy block (see the module docstring)."""

    key = "6.4bp"
    title = ("signed autocorrelation inequality (b), upper bound on C'_6.4, by a search strategy driving a fixed "
             "budgeted optimiser")
    base = SignedAutocorrelation64("b")
    editable_entry = STRATEGY_ENTRY
    default_budget_s = DEFAULT_BUDGET_S
    search_directions = SEARCH_DIRECTIONS
    worked_guidance = WORKED_GUIDANCE
    substantive_instruction = SUBSTANTIVE
    tried_header = TRIED_HEADER
    block_name = "strategy"
    helper_api = ""
    record_name = "6.4b_medha_search"
    CASES = 3
    SEED_BASE = 6400
    grade_noise = 2e-6                        # ~5 sd of the seed's grade over seed bases (4.3e-7; calibrate_64bp.py)
    grade_about = ("minus the mean of the cases' final R_b; every case starts at a converged local optimum at n = 600 "
                   f"and gets {CASE_UNITS} engine units")

    def __init__(self, units: int | None = None, cases_path: str | Path | None = None):
        self.direction = self.base.direction
        self.prior_best, self.best_known = self.base.prior_best, self.base.best_known
        self.source = self.base.source
        self.units = int(units or CASE_UNITS)
        self.cases_path = Path(cases_path) if cases_path else CASES_PATH
        self.engine = ENGINE_PATH.read_text()
        self.prefix = self.engine.strip("\n") + "\n\n\n" + START + "\n"
        self.fixed = fixed_names(self.prefix)
        self._cases = None

    # ------------------------------------------------------------------ the base problem
    def describe(self) -> str:
        return self.base.describe()

    def baseline(self):
        return self.base.baseline()

    # ------------------------------------------------------------------ the frame (Problem hooks)
    def seed_family(self, variant: str = "kick") -> str:
        return SEED_VARIANTS[variant]

    def seed_program(self, variant: str = "kick") -> str:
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
            return "the program must be the fixed engine plus one strategy block between the EVOLVE-BLOCK markers"
        i, j = code.find(START), code.rfind(END)
        if code[: i + len(START) + 1] != self.prefix:
            return "the fixed part differs (only the strategy block may change)"
        tail = [x for x in code[j + len(END):].split("\n") if x.strip()]
        if any(not x.lstrip().startswith("#") for x in tail):
            return "code after the strategy block (only the strategy block may change)"
        block = code[i + len(START):j]
        if sum(1 for x in block.split("\n") if x.strip()) > MAX_BLOCK_LINES:
            return f"the strategy block is longer than {MAX_BLOCK_LINES} lines"
        if len(block) > MAX_BLOCK_CHARS:
            return f"the strategy block is longer than {MAX_BLOCK_CHARS} characters (no hard-coded constructions)"
        try:
            tree = ast.parse(block)
        except SyntaxError as e:
            return f"SyntaxError in the strategy block: {e.msg} (line {e.lineno})"
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)} if node.type else set()
                if node.type is None or names & {"BaseException", "BudgetSpent"}:
                    return ("the strategy block catches the budget stop (a bare except:, or except BaseException / "
                            "BudgetSpent); catch Exception instead")
        why = block_problems(tree, self.fixed, HELPERS, required=(STRATEGY_ENTRY,), needs="strategy(eng, rng)")
        if why:
            why = why.replace("the family block", "the strategy block").replace("a family may call", "a strategy may use")
        return why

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
        return wanted if wanted in self.editable_hooks(code) else STRATEGY_ENTRY

    def answer_instruction(self, budget_s: float, diff: bool) -> str:
        return ("Write an improved search strategy. Change HOW the search moves between solutions (the moves, the "
                "acceptance, the population, the resolution schedule, the budget split), not only a constant: an "
                f"unchanged copy is rejected. Return only the strategy block, at most {MAX_BLOCK_LINES} lines: define "
                "strategy(eng, rng) (helpers and NAME = number constants of your own are fine); call only the eng "
                "methods listed; do not define search, do not use names starting with an underscore, and do not catch "
                "BaseException (a bare except: would swallow the budget stop). "
                + (DIFF_INSTRUCTION if diff else "Reply with the complete strategy block in one ```python block."))

    def prompt_block(self, hints: bool = False) -> str:
        advice = "".join(f"\nHint: {h}" for h in self.hints) if hints else ""
        return f"""Problem {self.key}: {self.title}
Find a real step function f on (-1/4, 1/4) (negative values allowed) with n equal steps of heights a that makes \
R_b(a) = 2n * max(np.convolve(a, a)) / sum(a)^2 as small as possible (scale and sign do not matter; a constant scores \
2). AlphaEvolve reached 1.4557, the Einstein Arena paper 1.4523, and the best known value (the live Einstein Arena \
leaderboard) is 1.44881; good local optima sit near 1.4545, many of them, with \
different shapes.

You do not write the optimiser. You write the SEARCH STRATEGY that drives it: strategy(eng, rng), at most \
{MAX_BLOCK_LINES} lines of Python (numpy is imported as np, and math), where rng is a numpy Generator and eng is a fixed \
engine with exactly these methods:
  eng.start, eng.n                   the case's start heights (numpy array) and their number
  eng.polish(x, beta_min=30.0, beta_max=1e8, stages=16, iters=400) -> (heights, value)   L-BFGS on a log-sum-exp \
smoothing of R_b whose sharpness rises over `stages` stages from beta_min to beta_max, at most iters steps a stage; \
returns the best heights it met and their R_b
  eng.score(x) -> R_b                cheap
  eng.autoconv(x) -> r               r = 2n (x (*) x) / sum(x)^2, 2n - 1 values; max(r) = R_b
  eng.resample(x, m)                 the same step function on m steps (2 <= m <= {4800}); free
  eng.best() -> (heights, value)     the best heights any call has met (this is the program's result)
  eng.units_left()                   the budget left
The budget is in UNITS: one objective-and-gradient evaluation of m heights costs m / 600 units (a polish step costs one \
or more), a score or autoconv 0.05 m / 600. When the units run out, the current engine call stops the program and \
eng.best() is the result, so the strategy may loop forever. Every case starts at a CONVERGED local optimum at n = 600 \
(polishing it gains nothing) and gets {self.units} units; the grade is minus the mean final R_b over \
{self.CASES} such cases with different shapes. So what matters is escaping to better basins under a fixed budget.{advice}"""

    # ------------------------------------------------------------------ scoring
    def evaluate(self, construction) -> Score:
        s = self.base.evaluate(unwrap(construction))
        stats = construction.get("stats") if isinstance(construction, dict) else None
        if not s.valid or not isinstance(stats, dict):
            return s
        extra = {k: stats[k] for k in STAT_KEYS if isinstance(stats.get(k), (int, float))}
        extra = {k: (int(v) if isinstance(v, bool) else v) for k, v in extra.items()}
        if isinstance(stats.get("error"), str):
            extra["strategy_error"] = stats["error"][:200]
        return Score(True, s.value, s.reason, {**s.detail, **extra})

    def diagnostics(self, construction) -> str:
        st = construction.get("stats") if isinstance(construction, dict) else None
        if not isinstance(st, dict):
            return ""
        out = (f"from {st.get('start_value', float('nan')):.7f} to {st.get('value', float('nan')):.7f} "
               f"(gain {st.get('gain', 0.0):.2e}) in {st.get('units')} of {st.get('units_budget')} units; "
               f"{st.get('polishes')} polishes, {st.get('evals')} evaluations, {st.get('scores')} scores, "
               f"{st.get('autoconvs')} autoconvs, {st.get('improvements')} improvements of the best; "
               f"result on {st.get('n_out')} steps")
        if st.get("time_capped"):
            out += "; cut short by the time cap (the strategy's own work is slow)"
        if st.get("error"):
            out += f"; the strategy raised {st['error']} (the best so far stands)"
        return out

    # ------------------------------------------------------------------ graded mode (grading.py hooks)
    def cases(self) -> list[dict]:
        if self._cases is None:
            if not self.cases_path.exists():
                raise FileNotFoundError(f"{self.cases_path} is missing: run scripts/eval/make_cases_64bp.py")
            self._cases = json.loads(self.cases_path.read_text())["cases"]
        return self._cases

    def benchmark(self) -> list[Case]:
        out = []
        for k, c in enumerate(self.cases()[: self.CASES]):
            out.append(Case(c["name"], {"heights": c["heights"], "units": self.units}, self.default_budget_s,
                            self.SEED_BASE + k,
                            f"start {c['name']}: a converged local optimum at n = {len(c['heights'])} "
                            f"(R_b {c['value']:.7f}), {self.units} units"))
        return out

    def grade(self, results: list[dict]) -> float:
        starts = {c["name"]: c["value"] for c in self.cases()}
        vals = [r["value"] if r["valid"] and math.isfinite(r["value"]) else starts.get(r["case"], 2.0) for r in results]
        return -statistics.fmean(vals)

    def promote_start(self, best):
        h = unwrap(best)
        base = None
        if RECORD_BASE.exists():
            base = json.loads(RECORD_BASE.read_text())["heights"]
        if base is not None:
            sb, s = self.base.evaluate(base), self.base.evaluate(h) if isinstance(h, (list, tuple)) else None
            if s is None or not s.valid or (sb.valid and sb.value <= s.value):
                h = base
        return {"heights": list(h), "units": PROMOTE_UNITS}

    # ------------------------------------------------------------------ records
    def certify(self, construction) -> Fraction:
        return certify64(list(unwrap(construction)), "b")

    def save_if_record(self, construction, meta: dict | None = None, root: Path | str | None = None) -> Path | None:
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
               "record_before": self.best_known, "method": f"medha search strategy (problem {self.key})",
               "heights": list(h), **(meta or {})}
        path.write_text(json.dumps(rec, indent=1, default=str))
        return path

    # ------------------------------------------------------------------ the random control (--family-control random)
    def control_proposer(self, mode: str = "random", seed: int = 0):
        from .signed_search_control import StrategyControlProposer

        return StrategyControlProposer(self, mode, seed)


def run_inline(problem: SignedSearch64b, block: str, start, seed: int = 1, budget_s: float = 600.0):
    """search() of a composed strategy in this process (tests, calibration, record pushes): the engine's result dict."""
    ns = {"__name__": "candidate"}
    exec(compile(problem.compose(block), "<strategy>", "exec"), ns)
    return ns[SEARCH_ENTRY](start, budget_s, seed)


__all__ = ["SignedSearch64b", "run_inline", "SEED_VARIANTS", "START", "END", "CASE_UNITS", "PROMOTE_UNITS"]
