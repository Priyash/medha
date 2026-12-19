"""Online bin packing as a "sketch and fit" benchmark outside mathematics: the model writes a short PARAMETRISED PRIORITY
HEURISTIC, a fixed engine fits its parameters on training instances, and the problem scores the packing of held-out
instances exactly. This is the classic algorithm-design showcase of FunSearch (Romera-Paredes et al., Nature 2024,
online bin packing on Weibull instances), in the same "fixed part + editable block" frame as 6.60p
(no_five_sphere_policy.py) and the structured families (structured.py):

    seeds/bin_packing_engine.py   the FIXED part: deterministic instances, the online simulator pack(), the parameter
                                  fitter fit() (adaptive coordinate search on the TRAINING set, budget in evaluations),
                                  search(best, budget_s, seed)
    # EVOLVE-BLOCK-START ...
    priority(item, bins_remaining, params) -> scores    (numpy; higher = place the item there)
    init_params(rng) -> list                            (the fitter's starting point; <= 16 numbers)
    # EVOLVE-BLOCK-END

Instances: capacity 100; item sizes Weibull(k = 3, scale = 45) rounded and clipped to [1, 100] (FunSearch's Weibull
benchmark distribution), drawn with Python's random.Random from fixed seeds. Set s has a TRAINING part (5 instances of
1,000 items, seeds 1000 + 100 s + j, the only data the fitter sees) and an EVALUATION part (5 instances of 5,000 items,
seeds 2000 + 100 s + j, what is scored). SEED_TEST (3000 + 100 s + j) sets are never used by a run: test_start(s) gives
a start for a final held-out check of a chosen program.

Score (minimised): the mean over the evaluation instances of the excess of the bins used over the L1 lower bound
ceil(sum / capacity), in percent, computed exactly (fractions) from the bin of every item that the program returns. The
scorer re-generates the items and checks, independently of the engine, that every bin holds at most its capacity, that
bins are opened in order, and that a new bin was opened only when no open bin had room (the online any-fit rule).

Smoke runs (budget_s <= SMOKE_S): the Evaluator first runs every program for ~2 s; a run that short cannot fit, so the
engine packs the evaluation set with init_params unfitted and marks it "smoke": the scorer checks it fully but scores
it worst_value, so a smoke result never stands in for (or beats) a full run and grades stay deterministic.

Graded mode (grading.py's hooks on the class): CASES instance sets (set 0 and set 1, each fitted on its own training
part); grade = minus the mean of the cases' excess % (an invalid case counts worst_value). Deterministic: repeat
gradings are bit-identical, so the noise floor is instance-level.

Baselines (any_fit(): reference implementations here, independent of the engine), mean excess % over L1 (measured
19 Dec 2026; tests/test_bin_packing.py recomputes them):
                  set 0     set 1     test 0
    first fit     4.4474    4.5448    4.5279
    best fit      4.1282    4.1974    4.3390
    worst fit    13.0340   13.2181   12.9864
The seed (best fit with an exact-fit bonus and a small-gap penalty, both fitted from 0) grades -4.1628 (set 0 4.1282,
set 1 4.1974: its fit keeps plain best fit on both); about 3.7 s a case (100 fit evaluations, 0.033 s each).

Noise floor (19 Dec 2026, eval sets 0-9 as five case pairs): the ABSOLUTE grade varies with the instances by sd 0.05
(seed 0.051, best fit 0.041, first fit 0.037), but every program is graded on the same instances, so what matters is
the PAIRED difference of two programs: first fit minus best fit has sd 0.010 over the five pairs (mean 0.344), and the
seed minus best fit 0, 0.010, 0, 0.050, 0 (its fit overfits the 1,000-item training sets now and then). grade_noise =
0.02 (four bins over the ten instances of a grading); one bin on one instance moves the grade by about 0.005.

Controls: --control (the seed heuristic rerun) works as for every problem; --family-control random draws random
priority heuristics from a fixed grammar of features (HeuristicControlProposer, via the control_proposer hook), and
--family-control parent-mix recombines two archive heuristics.

Registered as "binpack".
"""

from __future__ import annotations

import ast
import math
import random
import statistics
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..grading import Case
from ..problem import SEARCH_ENTRY, Problem, Score
from ..structured import block_problems, fixed_names

ENGINE_PATH = Path(__file__).resolve().parent / "seeds" / "bin_packing_engine.py"
START = "# EVOLVE-BLOCK-START: the heuristic (the only part a proposal may change)"
END = "# EVOLVE-BLOCK-END"
ENTRY = "priority"
REQUIRED = ("priority", "init_params")
HELPERS = frozenset({"CAPACITY", "MAX_PARAMS"})
MAX_BLOCK_LINES = 60
MAX_BLOCK_CHARS = 4000
SEED_TEST = 3000
DEFAULT_BUDGET_S = 30.0            # a time cap; the budget that counts is the fit's evaluation budget (EVALS)
EVALS = 100                        # fit evaluations per case (each packs the 5 x 1000 training items: ~0.03 s for best fit)
WORST = 100.0                      # the excess % of an invalid or smoke-only case (twice the lower bound)
STAT_KEYS = ("evals", "eval_budget", "gains", "train_bins", "time_capped", "n_params", "seconds")

ENGINE_SRC = ENGINE_PATH.read_text()
_NS: dict = {}
exec(compile(ENGINE_SRC, str(ENGINE_PATH), "exec"), _NS)          # our own fixed text: its instances and constants
CAPACITY = _NS["CAPACITY"]
TRAIN_SHAPE, EVAL_SHAPE = _NS["TRAIN_SHAPE"], _NS["EVAL_SHAPE"]
SEED_TRAIN, SEED_EVAL = _NS["SEED_TRAIN"], _NS["SEED_EVAL"]
SMOKE_S = _NS["SMOKE_S"]           # a run with budget_s <= this only packs with init_params (module docstring)
EVAL_BASES = (SEED_EVAL, SEED_TEST)

SEED = '''def priority(item, bins_remaining, params):
    # best fit: prefer the open bin the item fills most tightly (the smallest leftover). params[0] adds a bonus for an
    # exact fit and params[1] a penalty for leaving a small gap (1-4 units) that later items rarely fill; both start at
    # 0, which is plain best fit.
    leftover = bins_remaining - item
    score = -leftover.astype(float)
    score += params[0] * (leftover == 0)
    score -= params[1] * ((leftover > 0) & (leftover <= 4))
    return score


def init_params(rng):
    return [0.0, 0.0]
'''

FIRST_FIT = '''def priority(item, bins_remaining, params):
    # first fit: every bin that fits scores the same, so the earliest one wins
    return np.zeros(len(bins_remaining))


def init_params(rng):
    return []
'''

WORST_FIT = '''def priority(item, bins_remaining, params):
    # worst fit: the bin with the most room left
    return bins_remaining.astype(float)


def init_params(rng):
    return []
'''

SEED_VARIANTS = {"bestfit": SEED, "firstfit": FIRST_FIT, "worstfit": WORST_FIT}

# measured 19 Dec 2026 with any_fit() below (tests/test_bin_packing.py recomputes them): mean excess % over L1 of the
# evaluation sets 0 and 1 (the grading cases) and of the held-out test set 0
BASELINES = {"first fit": {"set0": 4.4474, "set1": 4.5448, "test0": 4.5279},
             "best fit": {"set0": 4.1282, "set1": 4.1974, "test0": 4.3390},
             "worst fit": {"set0": 13.0340, "set1": 13.2181, "test0": 12.9864}}


DIFF_INSTRUCTION = """Reply with one or more edits of the heuristic, each in exactly this form:
<<<<<<< SEARCH
(lines copied character for character from the heuristic, indentation included; keep each block short and unique)
=======
(the new lines)
>>>>>>> REPLACE
For a larger change you may instead reply with the complete heuristic in one ```python block."""

SUBSTANTIVE = ("Make ONE substantive change to the HEURISTIC, and name it first: start your answer with a line "
               "`IDEA: <one sentence>`. Good changes: a new feature of the bin or the item in the score (a nonlinear "
               "function of the leftover, a ratio such as item / bins_remaining, a bonus for exact or near-exact fits, "
               "a penalty for gaps no later item will fill), a rule that depends on the item's size, or parameters the "
               "fitter can use better. The engine refits the parameters from init_params, so changing only a starting "
               "value or a constant rarely changes the result: an exact copy is rejected, and a change whose packings "
               "come out bit for bit the same counts for nothing.")

TRIED_HEADER = ("Already tried from the heuristic to improve (and lately in this run), with what came of it; do not "
                "repeat these (an exact copy is rejected; a change with bit-identical packings counts for nothing):")

HOOKS = {"priority": "priority(item, bins_remaining, params) -> scores", "init_params": "init_params(rng) -> list"}

SEARCH_DIRECTIONS = (
    ("leftover scoring", "priority",
     "how the leftover r = bins_remaining - item is scored: a nonlinear function of it (quadratic, exponential, a log, a "
     "power with a fitted exponent) instead of best fit's -r"),
    ("exact and near-exact fits", "priority",
     "bonuses for r == 0 or a very small r, and penalties for leaving gaps that later items rarely fill (Weibull(3, 45) "
     "items below ~10 are rare), with fitted sizes"),
    ("item-size dependence", "priority",
     "a rule that depends on the item: e.g. large items best fit, small items go where they leave room for a typical "
     "item (about 40), or the score scaled by the item"),
    ("ratio features", "priority",
     "ratios of the item and the bin, item / bins_remaining or (bins_remaining - item) / item, and their powers (the "
     "kind of terms FunSearch's evolved heuristic used)"),
    ("parameters and starting values", "init_params",
     "which parameters the fitter tunes and where it starts: every parameter about 1 in scale, the start a sensible "
     "rule (the fitter keeps only changes that lower the training bin count)"),
    ("bin-state features", "priority",
     "how full a bin already is (CAPACITY - bins_remaining), whether it could still take another item of this size "
     "(r >= item) or a typical item, preferring nearly closed bins"),
)

WORKED_GUIDANCE = (
    "A smooth exact-fit preference: score = -r + a * exp(-r / w) with r = bins_remaining - item, a and w fitted "
    "(w = exp(params[1]) keeps it positive), so near-exact fits get a fitted bonus.",
    "Avoid dead space: penalise a leftover r that lies between 0 and the smallest likely item (a fitted threshold t, "
    "smoothed as 1 / (1 + exp((r - t) / s))), because such space is wasted for good.",
    "Item-aware: for items above a fitted size use best fit; below it prefer bins whose leftover stays near a typical "
    "item size (|r - m| small, m fitted near 40), keeping room for the next item.",
)


# ------------------------------------------------------------------------------------------------ instances, baselines
@lru_cache(maxsize=32)
def eval_items(s: int, base: int = SEED_EVAL) -> tuple[tuple[int, ...], ...]:
    """The evaluation instances of set s (base SEED_EVAL; SEED_TEST for the held-out test sets)."""
    return tuple(tuple(x) for x in _NS["instance_set"](base, s, *EVAL_SHAPE))


def train_items(s: int) -> list[list[int]]:
    return _NS["instance_set"](SEED_TRAIN, s, *TRAIN_SHAPE)


def l1_bound(items) -> int:
    """ceil(sum / capacity): no packing uses fewer bins."""
    return -(-sum(int(x) for x in items) // CAPACITY)


def any_fit(items, rule: str) -> list[int]:
    """Reference online packings (independent of the engine): rule "first" (the earliest open bin that fits), "best"
    (the fitting bin with the least room left, earliest on ties) or "worst" (the most room, earliest on ties); a new bin
    only when no open bin fits."""
    rem = np.zeros(len(items), dtype=np.int64)
    nb, out = 0, []
    for item in items:
        open_ = rem[:nb]
        ok = open_ >= item
        if ok.any():
            if rule == "first":
                b = int(np.argmax(ok))
            elif rule == "best":
                b = int(np.argmin(np.where(ok, open_, CAPACITY + 1)))
            elif rule == "worst":
                b = int(np.argmax(np.where(ok, open_, -1)))
            else:
                raise ValueError(rule)
        else:
            b, nb = nb, nb + 1
            rem[b] = CAPACITY
        rem[b] -= item
        out.append(b)
    return out


def excess(items, assignment) -> Fraction:
    """100 (bins - L1) / L1 for a checked assignment."""
    lb = l1_bound(items)
    return Fraction(100 * (max(assignment) + 1 - lb), lb)


def check_packing(items, assignment) -> str:
    """'' if `assignment` is a valid ONLINE any-fit packing of items (capacity respected, bins opened in order, a new bin
    only when no open bin had room), else why not."""
    if not isinstance(assignment, (list, tuple)) or len(assignment) != len(items):
        return f"needs one bin per item ({len(items)} items)"
    rem: list[int] = []
    for t, (item, b) in enumerate(zip(items, assignment)):
        if isinstance(b, bool) or not isinstance(b, int) or b < 0 or b > len(rem):
            return f"item {t}: bin {b!r} is not an open bin or the next new one"
        if b == len(rem):
            if rem and max(rem) >= item:
                return f"item {t} (size {item}) opened a new bin although an open bin had room (online any-fit rule)"
            rem.append(CAPACITY)
        if rem[b] < item:
            return f"item {t} (size {item}) overflows bin {b}"
        rem[b] -= item
    return ""


def baselines(sets=((0, SEED_EVAL), (1, SEED_EVAL), (0, SEED_TEST))) -> dict:
    """First, best and worst fit: the mean excess % over L1 of each evaluation set (floats)."""
    out = {}
    for name, rule in (("first fit", "first"), ("best fit", "best"), ("worst fit", "worst")):
        out[name] = {f"{'test' if base == SEED_TEST else 'set'}{s}":
                     float(sum(excess(it, any_fit(it, rule)) for it in eval_items(s, base)) / EVAL_SHAPE[0])
                     for s, base in sets}
    return out


# ------------------------------------------------------------------------------------------------ the problem
class BinPacking(Problem):
    """Online bin packing heuristics (FunSearch's showcase): the model edits a priority function, the engine fits it."""

    key = "binpack"
    title = ("online bin packing (capacity 100, Weibull(3, 45) items): a priority heuristic whose parameters a fixed "
             "engine fits; mean excess % of bins over the L1 bound on held-out instances")
    direction = "min"
    source = ("FunSearch (Romera-Paredes et al., Nature 2024), Weibull 5k benchmark: best fit 3.98%, FunSearch 0.68% "
              "(their own instances; ours are drawn from the same distribution, so comparable only roughly)")
    prior_best = 4.128172564203818  # best fit on evaluation set 0, exactly 100 (bins - L1) / L1 averaged (BASELINES rounds)
    best_known = 0.68              # FunSearch's evolved heuristic, on its own Weibull 5k instances
    editable_entry = ENTRY
    default_budget_s = DEFAULT_BUDGET_S
    search_directions = SEARCH_DIRECTIONS
    worked_guidance = WORKED_GUIDANCE
    substantive_instruction = SUBSTANTIVE
    tried_header = TRIED_HEADER
    block_name = "heuristic"
    helper_api = ""
    helpers = HELPERS
    CASES = 2
    SEED_BASE = 5100
    worst_value = WORST
    grade_noise = 0.02             # module docstring, "Noise floor"
    grade_about = ("minus the mean, over the cases, of the excess % of bins over the L1 lower bound on the case's "
                   "held-out evaluation instances (5 x 5,000 items); every case fits the heuristic's parameters from "
                   "init_params on its own training instances (5 x 1,000 items) with the same evaluation budget")
    hints = (
        "FunSearch's best Weibull heuristic is a short nonlinear formula in bins_remaining and item (squares and ratios "
        "of the leftover and the item) that strongly prefers near-exact fits; it reached 0.68% excess against best "
        "fit's 3.98%.",
        "Weibull(3, 45) items average about 40 and are rarely below 10 or above 80: a bin left with a few units free is "
        "wasted space, while a bin left with about 40 free will likely be filled by a later item.",
    )

    def __init__(self, evals: int = EVALS):
        self.evals = int(evals)
        self.prefix = ENGINE_SRC.rstrip("\n") + "\n\n\n" + START + "\n"
        self.fixed = fixed_names(self.prefix)

    # ------------------------------------------------------------------ the problem
    def describe(self) -> str:
        return self.statement()

    def statement(self) -> str:
        b = BASELINES
        return (f"Online bin packing: items of integer size 1-100 arrive one at a time and must each be put at once into "
                f"a bin of capacity {CAPACITY}, never moved later; a new bin is opened only when no open bin has room. "
                f"Items are Weibull(k = 3, scale = 45) sizes (mean about 40). The score is the mean, over held-out "
                f"instances of 5,000 items, of the excess of the bins used over the lower bound ceil(sum / {CAPACITY}), "
                f"in percent (smaller is better). On this run's grading instances first fit scores "
                f"{b['first fit']['set0']:.3f}%, best fit {b['best fit']['set0']:.3f}%, worst fit "
                f"{b['worst fit']['set0']:.3f}% (set 0; set 1: {b['first fit']['set1']:.3f}%, {b['best fit']['set1']:.3f}%, "
                f"{b['worst fit']['set1']:.3f}%); FunSearch reported best fit 3.98% and its evolved heuristic "
                "0.68% on its own Weibull 5k instances.")

    def baseline(self):
        """First fit on evaluation set 0 (a valid construction every run may start from)."""
        return {"set": 0, "eval_base": SEED_EVAL, "assignments": [any_fit(it, "first") for it in eval_items(0)]}

    def evaluate(self, construction) -> Score:
        if not isinstance(construction, dict):
            return Score.invalid("not a packing result (a dict with set, eval_base, assignments)")
        s, base = construction.get("set", 0), construction.get("eval_base", SEED_EVAL)
        if isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 100 or base not in EVAL_BASES:
            return Score.invalid(f"unknown instance set {s!r} / base {base!r}")
        sets = eval_items(s, base)
        asg = construction.get("assignments")
        if not isinstance(asg, list) or len(asg) != len(sets):
            return Score.invalid(f"needs the bins of all {len(sets)} evaluation instances")
        per, bins, lbs = [], 0, 0
        for j, (items, a) in enumerate(zip(sets, asg)):
            why = check_packing(items, a)
            if why:
                return Score.invalid(f"instance {j}: {why}")
            per.append(excess(items, a))
            bins += max(a) + 1
            lbs += l1_bound(items)
        value = sum(per) / len(per)
        stats = construction.get("stats") if isinstance(construction.get("stats"), dict) else {}
        detail = {"bins": bins, "l1": lbs, "excess_exact": str(value),
                  **{f"excess_{j}": round(float(e), 4) for j, e in enumerate(per)}}
        detail.update({k: (int(v) if isinstance(v, bool) else v) for k, v in stats.items()
                       if k in STAT_KEYS and isinstance(v, (int, float))})
        if construction.get("smoke"):                      # a smoke run: checked, but never a result (module docstring)
            return Score(True, WORST, "", {**detail, "smoke_excess": float(value), "smoke": 1})
        return Score(True, float(value), "", detail)

    def diagnostics(self, construction) -> str:
        if not isinstance(construction, dict):
            return ""
        st = construction.get("stats") or {}
        params = construction.get("params") or []
        shown = ", ".join(f"{p:.4g}" for p in params[:12]) + (", ..." if len(params) > 12 else "")
        s = self.evaluate(construction)
        per = ", ".join(f"{s.detail[k]:.3f}" for k in sorted(s.detail) if k.startswith("excess_") and k[7:].isdigit()) \
            if s.valid else ""
        return (f"{st.get('n_params')} parameters; the fit used {st.get('evals')} of {st.get('eval_budget')} evaluations "
                f"({st.get('gains')} accepted steps), {st.get('train_bins')} bins on the training instances"
                + ("; cut short by the time cap" if st.get("time_capped") else "")
                + f"; fitted params: [{shown}]" + (f"; excess % per evaluation instance: {per}" if per else ""))

    # ------------------------------------------------------------------ the frame (Problem hooks)
    def seed_program(self, variant: str = "bestfit") -> str:
        return self.compose(SEED_VARIANTS[variant])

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
            return "the program must be the fixed engine plus one heuristic block between the EVOLVE-BLOCK markers"
        i, j = code.find(START), code.rfind(END)
        if code[: i + len(START) + 1] != self.prefix:
            return "the engine part differs from the fixed engine (only the heuristic block may change)"
        tail = [x for x in code[j + len(END):].split("\n") if x.strip()]
        if any(not x.lstrip().startswith("#") for x in tail):
            return "code after the heuristic block (only the heuristic block may change)"
        block = code[i + len(START):j]
        if sum(1 for x in block.split("\n") if x.strip()) > MAX_BLOCK_LINES:
            return f"the heuristic block is longer than {MAX_BLOCK_LINES} lines"
        if len(block) > MAX_BLOCK_CHARS:
            return f"the heuristic block is longer than {MAX_BLOCK_CHARS} characters"
        try:
            tree = ast.parse(block)
        except SyntaxError as e:
            return f"SyntaxError in the heuristic block: {e.msg} (line {e.lineno})"
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "random" and isinstance(node.value, ast.Name) \
                    and node.value.id == "np":
                return ("the heuristic block uses np.random: draw random numbers only from init_params' rng (packings "
                        "must be reproducible), and priority must be deterministic")
        why = block_problems(tree, self.fixed, self.helpers, REQUIRED,
                             "priority(item, bins_remaining, params) and init_params(rng)")
        return None if why is None else why.replace("family block", "heuristic block").replace("a family may",
                                                                                                "a heuristic may")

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
        return wanted if wanted in self.editable_hooks(code) else ENTRY

    def answer_instruction(self, budget_s: float, diff: bool) -> str:
        return ("Write an improved heuristic. Change HOW bins are scored (the features of the bin and the item, their "
                "form, which parameters there are), not only the starting values: an unchanged copy is rejected. "
                f"Return only the heuristic block, at most {MAX_BLOCK_LINES} lines: define priority(item, "
                "bins_remaining, params) and init_params(rng) (helpers of your own are optional); do not define search "
                "or pack, and do not use names starting with an underscore. "
                + (DIFF_INSTRUCTION if diff else "Reply with the complete heuristic block in one ```python block."))

    def prompt_block(self, hints: bool = False) -> str:
        advice = "".join(f"\nHint: {h}" for h in self.hints) if hints else ""
        return f"""Problem {self.key}: {self.title}
{self.statement()}

You do not write the packer or the optimiser. You write a PARAMETRISED PRIORITY HEURISTIC, at most {MAX_BLOCK_LINES} \
lines of Python (numpy is imported as np, and math), defining
  priority(item, bins_remaining, params) -> scores   (required) item: the arriving item's size (an int); \
bins_remaining: a numpy int array, the free capacity of every OPEN bin that can take the item (all >= item, at least \
one); params: a numpy float array. Return one score per bin (same length); the item goes to the bin with the highest \
score (ties: the earliest bin). It must be deterministic (no randomness) and fast (it is called once per item).
  init_params(rng) -> list   (required) the parameters' starting values, at most 16 (an empty list is allowed); rng is a \
numpy Generator
A fixed engine (identical in every run) packs items online with your priority (a new bin opens only when no open bin \
fits) and fits the parameters on TRAINING instances (5 x 1,000 items): adaptive coordinate search from init_params, \
each parameter tried at +step and -step (the step starts at max(|p|, 1), doubles when it helps, halves after a sweep \
without gain), keeping a change only if it lowers the total training bin count (ties: fuller bins); \
{self.evals} evaluations per run. Then it packs the HELD-OUT instances (5 x 5,000 items) with the fitted parameters, and \
that packing is scored. So scale each parameter to about 1 and give it a real effect. The constant CAPACITY ({CAPACITY}) \
is available.{advice}"""

    # ------------------------------------------------------------------ graded mode (grading.py hooks)
    def benchmark(self) -> list[Case]:
        return [Case(f"set{k}", {"set": k, "eval_base": SEED_EVAL, "evals": self.evals}, self.default_budget_s,
                     self.SEED_BASE + k, f"instance set {k}: fit on its 5 x 1,000 training items ({self.evals} "
                     "evaluations), scored on its 5 x 5,000 held-out items")
                for k in range(self.CASES)]

    def grade(self, results: list[dict]) -> float:
        vals = [r["value"] if r["valid"] and math.isfinite(r["value"]) else WORST for r in results]
        return -statistics.fmean(vals)

    def promote_start(self, best):
        return {"set": 0, "eval_base": SEED_EVAL, "evals": 4 * self.evals}

    def test_start(self, s: int = 0) -> dict:
        """A start for a final held-out check: fit on training set s, score on TEST set s (never used by a run)."""
        return {"set": s, "eval_base": SEED_TEST, "evals": self.evals}

    # ------------------------------------------------------------------ the no-LLM structured control
    def control_proposer(self, mode: str = "random", seed: int = 0):
        return HeuristicControlProposer(self, mode, seed)


# ------------------------------------------------------------------------------------------------ in-process runs
def run_inline(problem: BinPacking, block: str, start: dict | None = None, seed: int = 1, budget_s: float = 60.0):
    """search() of a composed heuristic in this process (tests, calibration): the engine's result dict."""
    ns = {"__name__": "candidate"}
    exec(compile(problem.compose(block), "<binpack>", "exec"), ns)
    return ns[SEARCH_ENTRY](start or {"set": 0}, budget_s, seed)


# ------------------------------------------------------------------------------------------------ the random control
FEATURES = {      # name: (weight, parameters used, expression template with {a} {b} as params, init means)
    "linear": (2.0, 1, "-{a} * r", ((0.5, 1.5),)),
    "quadratic": (1.5, 1, "-{a} * r * r / CAPACITY", ((0.0, 2.0),)),
    "exp_fit": (2.0, 2, "{a} * CAPACITY * np.exp(-r / np.exp({b}))", ((0.0, 0.3), (0.5, 2.5))),
    "exact": (1.0, 1, "{a} * CAPACITY * (r == 0)", ((0.0, 0.2),)),
    "small_gap": (1.5, 1, "-{a} * CAPACITY * ((r > 0) & (r < T))", ((0.0, 0.2),)),
    "ratio": (1.5, 1, "{a} * CAPACITY * item / b", ((0.0, 1.0),)),
    "fullness": (1.0, 1, "{a} * (CAPACITY - b)", ((-0.5, 0.5),)),
    "log_left": (1.0, 1, "-{a} * 10.0 * np.log1p(r)", ((0.0, 1.0),)),
    "room_again": (1.0, 1, "{a} * CAPACITY * (r >= item)", ((-0.2, 0.2),)),
    "power": (1.0, 2, "-{a} * CAPACITY * (r / CAPACITY) ** np.exp({b})", ((0.5, 1.5), (-1.0, 1.0))),
    "typical": (1.0, 2, "-{a} * np.abs(r - 40.0 * np.exp({b}))", ((0.0, 0.5), (-0.3, 0.3))),
}
PARENT_SHARE = 0.3
TRIES = 12


def renamed_block(view: str, prefix: str) -> tuple[str, str, str] | None:
    """A heuristic block with every top-level name it binds prefixed: (source, priority name, init_params name)."""
    try:
        tree = ast.parse(view)
    except SyntaxError:
        return None
    top = set()
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top.add(st.name)
        elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (st.targets if isinstance(st, ast.Assign) else [st.target]):
                top |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    if not set(REQUIRED) <= top:
        return None
    top -= set(HELPERS) | {"np", "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in top:
            node.id = prefix + node.id
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in top:
            node.name = prefix + node.name
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            node.names = [prefix + x if x in top else x for x in node.names]
    return ast.unparse(tree), prefix + "priority", prefix + "init_params"


class HeuristicControlProposer:
    """The no-LLM structured-search control for binpack: every child is a priority heuristic assembled AT RANDOM from a
    fixed grammar (FEATURES of the leftover r = bins_remaining - item, the bin b and the item, each with fitted weights),
    under the same API and limits as a model's answer, fitted by the same engine and graded the same way. mode "random":
    1-4 features (with probability PARENT_SHARE, when the loop supplies the parent: the parent's heuristic plus 1-2
    features whose weights start near 0); "parent-mix": a weighted sum of two archive heuristics (or a random child when
    the archive has fewer than two). Deterministic per seed given the same parents."""

    def __init__(self, problem: BinPacking, mode: str = "random", seed: int = 0, name: str | None = None):
        if mode not in ("random", "parent-mix"):
            raise ValueError(f"binpack control mode must be random or parent-mix, not {mode!r}")
        self.problem, self.mode, self.seed = problem, mode, seed
        self.rng, self.calls = random.Random(seed), 0
        self.name = name or f"heuristic-control-{mode}"
        self.parents: list = []
        self.archive: list = []

    def set_context(self, parents: list, archive: list) -> None:
        self.parents, self.archive = list(parents), list(archive)

    def features(self, count: int, k0: int, zero: bool) -> tuple[list[str], list[str], list[str], int]:
        """(expressions, init pieces, descriptions, parameters used) of `count` distinct random features."""
        r = self.rng
        kinds = dict(FEATURES)
        exprs, init, desc, k = [], [], [], k0
        while kinds and len(exprs) < count:
            kind = r.choices(list(kinds), weights=[v[0] for v in kinds.values()])[0]
            _, m, tmpl, means = kinds.pop(kind)
            names = {"a": f"params[{k}]", "b": f"params[{k + 1}]"}
            expr = tmpl.format(**names).replace("(r < T)", f"(r < {r.randint(2, 12)})")
            for j, (lo, hi) in enumerate(means):
                mean = 0.0 if zero and j == 0 else r.uniform(lo, hi)
                sd = r.choice((0.0, 0.05, 0.2))
                init.append(f"{mean:.3g}" if sd == 0 else f"{mean:.3g} + {sd} * rng.standard_normal()")
            exprs.append(expr)
            desc.append(kind)
            k += m
        return exprs, init, desc, k - k0

    def draw_random(self, parent=None) -> tuple[str, str]:
        r = self.rng
        own = renamed_block(self.problem.program_view(parent.code), "P_") if parent is not None and \
            r.random() < PARENT_SHARE else None
        if own is not None:
            src, pri, ini = own
            exprs, init, desc, k = self.features(r.randint(1, 2), 0, True)
            body = [f"    return {pri}(item, bins_remaining, params[{k}:]) + " + " + ".join(exprs)]
            what = f"the parent's heuristic + {', '.join(desc)} (weights from 0)"
            init_src = f"[{', '.join(init)}] + list({ini}(rng))"
            return self.assemble(body, init_src, what, src), what
        exprs, init, desc, _ = self.features(r.choices((1, 2, 3, 4), weights=(0.2, 0.35, 0.3, 0.15))[0], 0, False)
        what = " + ".join(desc)
        return self.assemble(["    return " + " + ".join(exprs)], f"[{', '.join(init)}]", what), what

    def draw_mix(self) -> tuple[str, str] | None:
        pool, seen = [], set()
        for p in self.archive[:8]:
            v = self.problem.program_view(p.code)
            key = " ".join(v.split())
            if key not in seen and renamed_block(v, "A_") is not None:
                seen.add(key)
                pool.append(p)
        if len(pool) < 2:
            return None
        pa, pb = self.rng.sample(pool, 2)
        (sa, fa, ia), (sb, fb, ib) = (renamed_block(self.problem.program_view(pa.code), "A_"),
                                      renamed_block(self.problem.program_view(pb.code), "B_"))
        body = ["    ka = len(A_init_params(np.random.default_rng(0)))",
                f"    return {fa}(item, bins_remaining, params[1:1 + ka]) + params[0] * "
                f"{fb}(item, bins_remaining, params[1 + ka:])"]
        init_src = f"[{self.rng.uniform(0.1, 1.0):.3g}] + list({ia}(rng)) + list({ib}(rng))"
        what = f"parent-mix of programs {pa.id} (A) and {pb.id} (B): A + w B"
        return self.assemble(body, init_src, what, sa + "\n\n\n" + sb), what

    def assemble(self, body: list[str], init_src: str, what: str, embedded: str = "") -> str:
        lines = [f"# {self.name} child {self.calls} (seed {self.seed}): {what[:150]}"]
        if embedded:
            lines += [embedded.strip("\n"), "", ""]
        lines += ["def priority(item, bins_remaining, params):", "    b = bins_remaining.astype(float)",
                  "    r = b - item"] + body
        lines += ["", "", "def init_params(rng):", f"    return {init_src}"]
        return "\n".join(lines) + "\n"

    def draw(self, parent) -> tuple[str, str]:
        for t in range(TRIES):
            got = self.draw_mix() if self.mode == "parent-mix" and t < TRIES // 2 else None
            if got is None:
                got = self.draw_random(parent if t < TRIES - 2 else None)
            block, what = got
            if self.problem.check_program(self.problem.compose(block)) is None:
                return block, what
        raise RuntimeError("binpack control: no admissible draw (a bug in the grammar)")

    def propose(self, prompts: list[str]):
        from ...gateway.client import Proposal

        out = []
        for j, _ in enumerate(prompts):
            self.calls += 1
            parent = self.parents[j] if j < len(self.parents) else None
            block, what = self.draw(parent)
            out.append(Proposal(f"IDEA: {what}\n```python\n{block}```", self.name, 0, 0.0))
        self.parents = []
        return out


__all__ = ["BinPacking", "HeuristicControlProposer", "any_fit", "check_packing", "l1_bound", "excess", "baselines",
           "eval_items", "train_items", "run_inline", "SEED_VARIANTS", "START", "END", "SEED_TEST", "SEED_EVAL"]
