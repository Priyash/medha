"""Scoring a proposed program: a cascade of cheaper checks before the expensive run (AlphaEvolve, L408-413).

    check   it parses and defines search()                                  (no process started)
    smoke   it returns a valid construction within a short budget          (seconds)
    full    it runs for the full budget from the best construction so far   (the score that counts)

The construction a program returns is scored by the Problem, in this process. The program never reports its own score.

Feedback for the next prompt (used only when the loop's proposal-quality options are on):
    feedback(problem, program)   what the evaluator saw when it ran the parent: the problem's diagnostics of the
                                 construction it returned (Problem.diagnostics, where defined), whether it improved on
                                 the construction it started from, its runtime against the budget, why it failed
    lineage_notes(state)         ShinkaEvolve's meta-scratchpad, rule-based: which edit kinds and which ideas (tagged
                                 from the lines a child added to its parent) beat their parent, the commonest failures
"""

from __future__ import annotations

import ast
import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass

from ..core.runner import ProgramRunner
from .problem import SEARCH_ENTRY, Problem, Score


@dataclass(frozen=True)
class Evaluation:
    score: Score
    construction: object
    stage: str            # the last stage reached: "check" | "smoke" | "full"
    seconds: float
    note: str = ""        # what else happened (the full run failed and the smoke result stands, ...): for feedback
    full_seconds: float = 0.0   # the full run's own time (seconds is smoke + full)


def defines_entry(code: str) -> str:
    """'' if the code parses and defines the entry function, else the reason it does not."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    if not any(isinstance(n, ast.FunctionDef) and n.name == SEARCH_ENTRY for n in tree.body):
        return f"no top-level {SEARCH_ENTRY}() defined"
    return ""


class Evaluator:
    def __init__(self, problem: Problem, runner: ProgramRunner | None = None, budget_s: float = 10.0,
                 smoke_s: float = 2.0):
        self.problem, self.runner = problem, runner or ProgramRunner()
        self.budget_s, self.smoke_s = budget_s, smoke_s

    def __call__(self, code: str, best, seed: int) -> Evaluation:
        why = defines_entry(code)
        if why:
            return Evaluation(Score.invalid(why), None, "check", 0.0)
        smoke = self.runner.call(code, SEARCH_ENTRY, [best, self.smoke_s, seed], budget_s=self.smoke_s)
        spent = smoke.seconds
        if not smoke.ok:
            return Evaluation(Score.invalid(smoke.reason), None, "smoke", spent)
        first = self.problem.evaluate(smoke.value)
        if not first.valid:
            return Evaluation(first, None, "smoke", spent)
        full = self.runner.call(code, SEARCH_ENTRY, [best, self.budget_s, seed], budget_s=self.budget_s)
        spent += full.seconds
        if not full.ok:                       # the smoke result stands: the program works, just not for the full budget
            return Evaluation(first, smoke.value, "smoke", spent, f"the full run failed ({full.reason[:120]}); "
                              f"the score is its {self.smoke_s:g} s smoke run's", full.seconds)
        score = self.problem.evaluate(full.value)
        if not score.valid or self.problem.fitness(first) > self.problem.fitness(score):
            why = f"returned an invalid construction ({score.reason[:100]})" if not score.valid else "scored worse"
            return Evaluation(first, smoke.value, "full", spent,      # a longer run must not be scored worse than a short one
                              f"the full run {why} than its smoke run; the smoke result stands", full.seconds)
        return Evaluation(score, full.value, "full", spent, "", full.seconds)


# ---------------------------------------------------------------------------------------------------- prompt feedback
FEEDBACK_CHARS = 600


def diagnose(problem: Problem, construction) -> str:
    """The problem's own diagnostics of a construction ('' if it has none or they fail)."""
    fn = getattr(problem, "diagnostics", None)
    if fn is None or construction is None:
        return ""
    try:
        return str(fn(construction))[:400]
    except Exception as e:                         # diagnostics are advice: they must never break a run
        return f"(diagnostics failed: {type(e).__name__})"


def feedback(problem: Problem, program, *, budget_s: float, smoke_s: float, limit: int = FEEDBACK_CHARS) -> str:
    """At most `limit` characters about how `program` ran (from what the loop recorded in program.detail)."""
    d = program.detail or {}
    out = []
    if d.get("diagnostics"):
        out.append(d["diagnostics"])
    elif d:
        plain = {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                 and k not in ("start_value", "full_seconds", "prompt_tokens")}
        if plain:
            out.append("construction: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                    for k, v in list(plain.items())[:6]))
    start = d.get("start_value")
    if program.valid and isinstance(start, (int, float)) and math.isfinite(start):
        if abs(program.value - start) <= 1e-12 * max(1.0, abs(start)):
            out.append(f"It returned a construction scoring exactly its starting score {start:.10g}: its search found "
                       "no gain in the budget, so the method (not only its constants) needs to change.")
        else:
            verb = "improved" if problem.better(program.value, start) else "did not improve"
            out.append(f"It {verb} the construction it started from: {start:.10g} -> {program.value:.10g}.")
    if program.stage:
        full = d.get("full_seconds")
        run = (f"its full run took {full:.1f} s of its {budget_s:g} s budget" if isinstance(full, (int, float)) and full
               else f"evaluation took {program.eval_seconds:.1f} s (smoke {smoke_s:g} s + full {budget_s:g} s budgets)")
        out.append(f"Runtime: {run}; last stage reached: {program.stage}.")
    if d.get("note"):
        out.append(f"Note: {d['note']}.")
    if program.reason:
        out.append(f"Failure: {program.reason[:200]}.")
    text = " ".join(out)
    return text if len(text) <= limit else text[: limit - 4] + " ..."


IDEAS = (                                          # (tag, regex over the lines a child added): what kind of change it made
    ("continuation in resolution", r"np\.repeat|upsampl|refine|continuation|np\.kron|interp\("),
    ("line search", r"line.?search|backtrack|armijo|wolfe|golden"),
    ("quasi-Newton / L-BFGS", r"bfgs|newton|hessian|scipy\.optimize"),
    ("gradient steps", r"grad"),
    ("annealing", r"anneal|temperature|metropolis"),
    ("random perturbation / restarts", r"restart|kick|perturb|standard_normal|\.normal\(|\.uniform\(|shuffle"),
    ("smoothed max/min", r"logsumexp|softmax|soft.?min|soft.?max|beta"),
    ("targeting the binding lags", r"argmax|argmin|argsort|active|binding"),
    ("FFT", r"\bfft\b|rfft|irfft"),
    ("time management", r"budget_s|time\.time|monotonic|deadline"),
)


def ideas(parent_code: str, child_code: str) -> list[str]:
    """Tags for what a child changed, from the lines it added to its parent ("constants only": same normalised tokens)."""
    from .novelty import tokens

    if tokens(parent_code) == tokens(child_code):
        return ["constants only"]
    added = "\n".join(line[1:] for line in difflib.unified_diff(parent_code.splitlines(), child_code.splitlines(),
                                                                 lineterm="", n=0)
                      if line.startswith("+") and not line.startswith("+++")).lower()
    tags = [t for t, rx in IDEAS if re.search(rx, added)]
    return tags or ["other"]


def lineage_notes(state, *, max_lines: int = 5, limit: int = 600) -> list[str]:
    """Rule-based notes from the lineage: every LLM child (patch full or diff) against its parent."""
    kids = [p for p in state.programs if p.patch in ("full", "diff") and p.parent is not None]
    if not kids:
        return []
    by_kind = {"diff": [0, 0, 0], "full": [0, 0, 0]}            # tried, valid, beat the parent
    good, flat, fails, dup, best = Counter(), Counter(), Counter(), 0, None
    asked_diff_full = 0
    for p in kids:
        par = state.by_id(p.parent)
        row = by_kind[p.patch]
        row[0] += 1
        if p.detail.get("asked_diff") and p.patch == "full":
            asked_diff_full += 1
        if p.reason.startswith("near-duplicate"):
            dup += 1
        if not p.valid:
            fails[(p.reason.split(":")[0] or "unknown")[:50]] += 1
            continue
        row[1] += 1
        tags = ideas(par.code, p.code) if p.code else []
        gain = p.fitness - par.fitness if par.valid else math.nan
        if gain == gain and gain > 1e-12 * max(1.0, abs(par.fitness)):
            row[2] += 1
            good.update(tags)
            if best is None or gain > best[0]:
                best = (gain, p.patch, tags)
        else:
            flat.update(tags)
    n = len(kids)
    valid = by_kind["diff"][1] + by_kind["full"][1]
    won = by_kind["diff"][2] + by_kind["full"][2]
    lines = [f"{n} proposals so far: {valid} valid, {won} beat their parent (diff edits {by_kind['diff'][2]}/"
             f"{by_kind['diff'][0]}, full rewrites {by_kind['full'][2]}/{by_kind['full'][0]})"
             + (f"; {asked_diff_full} edit requests came back as full programs." if asked_diff_full else ".")]
    if best is not None:
        lines.append(f"Largest gain over a parent: {best[0]:+.3g} ({'a diff edit' if best[1] == 'diff' else 'a rewrite'}"
                     f": {', '.join(best[2])}). Ideas that gained: "
                     + ", ".join(f"{t} ({c})" for t, c in good.most_common(3)) + ".")
    if flat:
        lines.append("Ideas tried without gain: " + ", ".join(f"{t} ({c})" for t, c in flat.most_common(3)) + ".")
    if fails:
        lines.append("Commonest failures: " + ", ".join(f"{t} ({c})" for t, c in fails.most_common(3)) + ".")
    advice = []
    if by_kind["diff"][2] and not by_kind["full"][2] and by_kind["full"][0] >= 3:
        advice.append("small SEARCH/REPLACE edits have paid off, full rewrites have not")
    if fails.get("timed out", 0) * 4 >= max(1, n - valid) and fails.get("timed out", 0) >= 2:
        advice.append("programs often run out of time: check time against budget_s inside every loop")
    if dup * 5 >= n and dup >= 2:
        advice.append("many proposals were near copies: change the method's structure, not its constants")
    if flat.get("constants only", 0) >= 3 and not good.get("constants only"):
        advice.append("changing constants alone has not helped")
    if advice:
        lines.append("So: " + "; ".join(advice) + ".")
    out, size = [], 0
    for line in lines[:max_lines]:
        if size + len(line) > limit:
            break
        out.append(line)
        size += len(line)
    return out


__all__ = ["Evaluator", "Evaluation", "defines_entry", "diagnose", "feedback", "ideas", "lineage_notes"]
