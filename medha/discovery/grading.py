"""Program grading (FunSearch-style): a child PROGRAM is scored as a search method on a fixed small benchmark, not by the
one construction it returns from the best construction so far.

Why: in value mode every child starts from the best construction and must return one no worse, so near an optimum almost
every child ties the best value; selection then gets no signal and a better method is indistinguishable from a useless
one. In graded mode (LoopConfig(fitness="graded")) each program runs on every case of its problem's benchmark (fixed
starts, fixed budgets, fixed per-case seeds: every program sees the same cases), in the existing sandboxed Evaluator, and
its archive fitness is the aggregate grade. An invalid, crashing or timed-out case gets that case's worst result.

Problem hooks (optional; a problem without them cannot run in graded mode):

    benchmark() -> list[Case]          the fixed cases (a start construction or instance, a budget, a seed)
    grade(case_results) -> float       the aggregate grade, higher is better; each result is a dict
                                       {"case", "valid", "value", "reason", "stage", "seconds", "budget_s", "detail"}
    grade_noise: float                 (optional) the noise floor: gradings of equally good programs differ by about this
    grade_about: str                   (optional) one line saying what the grade is, for prompts
    promote_start(best) -> start       (optional) where a promotion run on the target instance starts (default: best)

6.6 and 6.2 define them on their classes. Problem 6.60p (no_five_sphere_policy.py, owned elsewhere) gets them from the
adapter PolicyBenchmark660 below, which instantiates other grid sizes through the class's own constructor.

The record track stays separate: a case whose instance is the target problem (Case.instance None) can still raise the run's
best construction, and the promotion stage runs the top graded programs on the target instance.

Behavioural duplicates (19 Dec 2026): in graded mode the loop does not reject children by text similarity (the novelty
filter discarded all five correct one-line fixes of the 6.60p seed, results/failure_decomp/); it rejects exact repeats
only, grades the rest, and labels a child whose grade equals its parent's bit for bit detail["behaviour"] = IDENTICAL.
Such a child is archived but never counts as beating its parent (beat_parent), and the statistics count it
("identical_to_parent").
"""

from __future__ import annotations

import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from .evaluate import Evaluation, Evaluator
from .problem import Problem, Score

FITNESSES = ("value", "graded")


@dataclass(frozen=True)
class Case:
    name: str
    start: object                          # the construction the program starts from
    budget_s: float
    seed: int                              # fixed: every program sees the same case
    about: str = ""                        # one line for prompts
    instance: Problem | None = None        # the problem instance that scores this case (None: the target problem)
    adapt: Callable[[str], str] | None = field(default=None, compare=False)   # the program as it runs on `instance`


@dataclass(frozen=True)
class GradedEvaluation:
    """One program's grading. Same fields as evaluate.Evaluation (score.value is the grade), plus the per-case results
    and the best construction it produced for the TARGET instance (for the record track)."""
    score: Score
    construction: object                   # the best target-instance construction among the cases (None if none)
    stage: str
    seconds: float
    cases: list = field(default_factory=list)
    target_value: float = math.nan         # its score on the target problem
    note: str = ""
    full_seconds: float = 0.0


# ---------------------------------------------------------------------------------------------------- the benchmark
class Benchmark:
    """A problem's graded-mode hooks, resolved (the problem's own, or an adapter's), with an optional budget override."""

    def __init__(self, problem: Problem, budget_s: float = 0.0):
        hooks = hooks_for(problem)
        if hooks is None:
            raise ValueError(f"problem {problem.key} has no benchmark()/grade() hooks: it cannot run with fitness='graded'")
        self.problem, self.hooks = problem, hooks
        cases = list(hooks.benchmark())
        if budget_s:
            cases = [Case(c.name, c.start, float(budget_s), c.seed, c.about, c.instance, c.adapt) for c in cases]
        if not cases or len({c.name for c in cases}) != len(cases):
            raise ValueError("a benchmark needs at least one case and distinct case names")
        self.cases = cases
        self.noise = float(getattr(hooks, "grade_noise", 0.0) or 0.0)
        self.about = str(getattr(hooks, "grade_about", "") or "")

    def grade(self, results: list[dict]) -> float:
        return float(self.hooks.grade(results))

    def promote_start(self, best):
        fn = getattr(self.hooks, "promote_start", None)
        return best if fn is None else fn(best)


def hooks_for(problem: Problem):
    """The object carrying benchmark()/grade() for `problem`: the problem itself, a registered adapter, or None."""
    if callable(getattr(problem, "benchmark", None)) and callable(getattr(problem, "grade", None)):
        return problem
    for applies, make in ADAPTERS:
        if applies(problem):
            return make(problem)
    return None


def supports_grading(problem: Problem) -> bool:
    return hooks_for(problem) is not None


# ---------------------------------------------------------------------------------------------------- running it
def case_result(case: Case, ev: Evaluation) -> dict:
    s = ev.score
    detail = {k: v for k, v in (s.detail or {}).items() if isinstance(v, (int, float, str, bool))}
    return {"case": case.name, "valid": bool(s.valid), "value": float(s.value) if s.valid else math.nan,
            "reason": "" if s.valid else str(s.reason)[:160], "stage": ev.stage, "seconds": round(ev.seconds, 3),
            "budget_s": case.budget_s, "detail": detail}


class Grader:
    """Runs programs on every case of a benchmark, one sandboxed Evaluator per case (its instance and its budget)."""

    def __init__(self, problem: Problem, bench: Benchmark, runner=None, smoke_s: float = 2.0):
        self.problem, self.bench = problem, bench
        self.evaluators = [Evaluator(c.instance or problem, runner=runner, budget_s=c.budget_s,
                                     smoke_s=max(0.2, min(smoke_s, c.budget_s / 4))) for c in bench.cases]

    def run_case(self, code: str, j: int) -> Evaluation:
        case = self.bench.cases[j]
        src = case.adapt(code) if case.adapt is not None else code
        return self.evaluators[j](src, case.start, case.seed)

    def grade_all(self, codes: list[str], workers: int = 1) -> list[GradedEvaluation]:
        """Every program on every case, all (program, case) runs in one pool of `workers` threads (each run is its own
        sandboxed process)."""
        k = len(self.bench.cases)
        jobs = [(i, j) for i in range(len(codes)) for j in range(k)]
        if not jobs:
            return []
        with ThreadPoolExecutor(max(1, min(workers, len(jobs)))) as ex:
            evs = list(ex.map(lambda ij: self.run_case(codes[ij[0]], ij[1]), jobs))
        return [self.assemble(evs[i * k:(i + 1) * k]) for i in range(len(codes))]

    def __call__(self, code: str, workers: int = 1) -> GradedEvaluation:
        return self.grade_all([code], workers)[0]

    def assemble(self, evs: list[Evaluation]) -> GradedEvaluation:
        cases = self.bench.cases
        rows = [case_result(c, ev) for c, ev in zip(cases, evs)]
        seconds = sum(ev.seconds for ev in evs)
        full_s = sum(ev.full_seconds for ev in evs)
        order = ("check", "smoke", "full")
        stage = max((ev.stage for ev in evs), key=order.index)
        target, tvalue = None, math.nan                  # the record track: target-instance cases only
        for c, ev in zip(cases, evs):
            if c.instance is None and ev.score.valid and self.problem.better(ev.score.value, tvalue):
                target, tvalue = ev.construction, ev.score.value
        failed = [r for r in rows if not r["valid"]]
        if len(failed) == len(rows):
            return GradedEvaluation(Score.invalid(failed[0]["reason"] or "invalid on every case"), None, stage, seconds,
                                    rows, math.nan, "", full_s)
        grade = self.bench.grade(rows)
        detail = {"grade": grade, "cases": rows, "cases_valid": len(rows) - len(failed)}
        if tvalue == tvalue:
            detail["target_value"] = tvalue
        note = summary(rows) + (f"; failed: {', '.join(r['case'] for r in failed)}" if failed else "")
        return GradedEvaluation(Score(True, grade, "", detail), target, stage, seconds, rows, tvalue, note, full_s)


def summary(rows: list[dict]) -> str:
    """'m100 0.39571, perturbed 0.3712, ...' (a program's per-case results, for notes and prompts)."""
    return ", ".join(f"{r['case']} {r['value']:.6g}" if r["valid"] else f"{r['case']} invalid ({r['reason'][:60]})"
                     for r in rows)


# ---------------------------------------------------------------------------------------------------- prompts
def objective(bench: Benchmark, parent, *, seed_grade: float, best_grade: float) -> str:
    """The graded-mode objective, stated plainly for the prompt: the cases, what the grade is, the parent's grade and
    per-case results, and what counts as success."""
    lines = [f"How programs are judged in this run (graded mode): a program is NOT scored by one run from the best "
             f"construction. It is run as a search method on a fixed benchmark of {len(bench.cases)} cases, each from its "
             "own start construction, for its own budget, with a fixed seed (the same cases for every program); "
             "`best` in search(best, budget_s, seed) is the case's start and `budget_s` its budget:"]
    for c in bench.cases:
        lines.append(f"  - {c.name}: {c.about or 'a fixed start'} ({c.budget_s:g} s)")
    lines.append(f"Its grade: {bench.about or 'the aggregate of its results over the cases'} (higher is better). A case "
                 "where the program crashes, runs out of time or returns an invalid construction gets the worst result. "
                 "The scores shown for programs in this prompt are grades.")
    d = parent.detail or {}
    if parent.valid:
        gain = parent.fitness - seed_grade if seed_grade == seed_grade else math.nan
        lines.append(f"The program to improve has grade {parent.fitness:.8g}"
                     + (f" ({gain:+.3g} against the seed program's {seed_grade:.8g})" if gain == gain else "")
                     + (f"; per case: {summary(d['cases'])}" if d.get("cases") else "") + ".")
    if best_grade == best_grade:
        lines.append(f"The best grade so far is {best_grade:.8g}.")
    noise = f" by more than the noise floor {bench.noise:.3g} (equally good programs differ by about that much)" \
        if bench.noise else ""
    lines.append(f"Success means a grade higher than the program to improve{noise}: a better search METHOD across all the "
                 "cases, not a better result on one of them.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- reporting
IDENTICAL = "behaviourally identical to its parent"   # detail["behaviour"] of a child graded bit-identically to its parent


REFINED_KEY = "unrefined_fitness"     # detail key of a refined copy (loop refine_k): its child's fitness (grade units)


def comparable_fitness(p) -> float:
    """The fitness a CHILD is compared with when p is its parent: p's own, except for a refined copy (hybrid-aware
    promotion, loop.py's refine_k), whose fitness is its family's refined score but whose children are graded like
    every other child; for it, the fitness of the child it copies (detail[REFINED_KEY]). Without refinement, p.fitness."""
    v = (p.detail or {}).get(REFINED_KEY)
    return p.fitness if not isinstance(v, (int, float)) or isinstance(v, bool) else float(v)


def identical_to_parent(p) -> bool:
    """A child the loop labelled behaviourally identical to its parent (its grade equals the parent's bit for bit)."""
    return (p.detail or {}).get("behaviour") == IDENTICAL


def beat_parent(st, p, noise: float) -> bool:
    """A valid child whose grade clears its valid parent's by more than the noise floor; a behaviourally identical
    child never counts."""
    return p.valid and p.parent is not None and st.by_id(p.parent).valid and not identical_to_parent(p) \
        and p.fitness > comparable_fitness(st.by_id(p.parent)) + noise


def generation_stats(st, made: list, noise: float) -> dict:
    """Grade statistics of one generation's children (patch full/diff), for its history row."""
    valid = [p for p in made if p.valid]
    grades = [p.fitness for p in valid]
    beat = sum(beat_parent(st, p, noise) for p in valid)
    gains = [p.detail["gain_over_seed"] for p in valid if isinstance(p.detail.get("gain_over_seed"), (int, float))]
    row = {"children": len(made), "valid": len(valid), "beat_parent": beat,
           "beat_parent_share": beat / len(made) if made else 0.0,
           "identical_to_parent": sum(map(identical_to_parent, valid))}
    if grades:
        row.update(mean=statistics.fmean(grades), max=max(grades), min=min(grades),
                   spread=statistics.pstdev(grades) if len(grades) > 1 else 0.0)
    if gains:
        row.update(mean_gain_over_seed=statistics.fmean(gains), max_gain_over_seed=max(gains),
                   beat_seed=sum(g > noise for g in gains))
    return row


def report(st, bench: Benchmark) -> dict:
    """report.json's "graded" block: the benchmark, the seed's grade, per-generation grade statistics, totals."""
    kids = [p for p in st.programs if p.patch in ("full", "diff")]
    valid = [p for p in kids if p.valid]
    gains = [p.detail.get("gain_over_seed") for p in valid if isinstance(p.detail.get("gain_over_seed"), (int, float))]
    beat = sum(beat_parent(st, p, bench.noise) for p in valid)
    best = max(valid, key=lambda p: p.fitness, default=None)
    return {"cases": [{"name": c.name, "budget_s": c.budget_s, "seed": c.seed, "about": c.about,
                       "target_instance": c.instance is None} for c in bench.cases],
            "grade_about": bench.about, "noise": bench.noise, "seed_grade": st.seed_grade,
            "children": len(kids), "valid": len(valid),
            "mean_grade": statistics.fmean(p.fitness for p in valid) if valid else None,
            "max_grade": best.fitness if best else None, "best_graded_program": best.id if best else None,
            "best_gain_over_seed": max(gains) if gains else None,
            "beat_seed": sum(g > bench.noise for g in gains), "beat_parent": beat,
            "beat_parent_share": beat / len(kids) if kids else 0.0,
            "identical_to_parent": sum(map(identical_to_parent, valid)),
            "per_generation": [dict(generation=h["generation"], **h["grade"]) for h in st.history if "grade" in h]}


# ---------------------------------------------------------------------------------------------------- 6.60p adapter
class PolicyBenchmark660:
    """Graded-mode hooks for problem 6.60p (NoFiveSpherePolicy660), from outside its module: from scratch at n = 10, 11,
    12, REPEATS fixed seeds each, each case running the program's POLICY inside the fixed engine composed for that n (the
    class's own constructor and compose()). grade = sum of the sizes + a tie-break below one point of size in total: per
    case, the share of the STEP budget left when its best set was reached (stats best_at_move / max_steps; the share of
    the time budget, best_at_s, for a result without a step budget); if the engine ever reports
    "min_violations_above_best" (the fewest violations it saw at size best + 1), that is used instead, as 1 / (1 + v).

    Deterministic (18 Dec 2026): every case runs a fixed number of policy steps, MAX_STEPS (the start is
    {"construction": [], "max_steps": MAX_STEPS}; the engine stops after that many policy calls and its clocks run on
    steps), so a program's grade on given seeds no longer depends on the machine's load. Before, cases ran for 6 s: a 14B
    child graded +1.95 over the seed inside a busy run and +0.04 on the same seeds on a quieter machine. BUDGET_S is now
    only a safety cap (about 3x the slowest seed case on an idle core); a policy that hits it (stats time_capped) is cut
    short by wall time and loses the guarantee.

    Calibration (in-process, tabu seed, one core with three other CPU jobs running): 800 steps take 3.1 / 4.5 / 5.8 s at
    n = 10 / 11 / 12 (the old 6 s cases ran ~5.4 s), and the tabu seed's best comes within ~200 steps (once at 713).
    Grades over five seed sets (the official SEED_BASE = 6600 and 7600, 8600, 9600, 10600): tabu 260.70 (official),
    260.64, 261.69, 263.43, 262.71 (mean 261.83, sd 1.23; per-case variances give 1.22; sizes 26-27 / 29 / 31-32 against
    records 28 / 31 / 33); plateau 253.60 (official), 253.50, 250.57, 248.56, 252.54 (mean 251.75): ten points below.
    Repeat gradings of one program on the same seeds are identical, so the noise floor is purely seed-driven:
    grade_noise = 1.2, the seed-to-seed sd of the tabu seed's grade.

    19 Dec 2026: the tabu seed's ruin trigger STUCK was 800 >= MAX_STEPS, so its ruin never fired; the numbers above are
    that seed (now variant "tabu_stuck800"). The default tabu seed has STUCK = 120, the best of a paired check (official /
    SEED_BASE 11600: STUCK 60 259.70 / 261.63, 120 262.53 / 262.65, 200 260.72 / 261.62, 800 260.70 / 261.67; 90 and 150
    260.68 / 260.71 on 11600 only, so 120's lead is partly seed luck): 262.53 (official), 259.73, 262.59, 261.56,
    261.76 on the five sets above (mean 261.63, sd 1.16; paired against the old seed +1.83, -0.91, +0.90, -1.87, -0.95,
    and +0.98 on 11600: the trigger now fires, but the mean is unchanged within noise). grade_noise stays 1.2."""

    SIZES = (10, 11, 12)
    REPEATS = 3
    MAX_STEPS = 800              # policy steps per case: the budget that counts
    BUDGET_S = 20.0              # wall-clock safety cap per case
    SEED_BASE = 6600             # case seeds SEED_BASE + 100 k + n
    grade_noise = 1.2
    grade_about = ("the sum over the cases of the size of the valid set found, plus a tie-break worth less than one point "
                   "in total that rewards reaching it in fewer policy steps (each case runs a fixed number of steps)")

    def __init__(self, problem):
        self.problem = problem
        self.instances = {n: (None if n == problem.n else type(problem)(n)) for n in self.SIZES}

    def _adapt(self, n):
        inst = self.instances[n]
        if inst is None:
            return None
        view = self.problem.program_view
        return lambda code: inst.compose(view(code))

    def benchmark(self) -> list[Case]:
        return [Case(f"n{n}s{k + 1}", {"construction": [], "max_steps": self.MAX_STEPS}, self.BUDGET_S,
                     self.SEED_BASE + 100 * k + n, f"from scratch (empty set) in the {n}^3 grid, seed {k + 1}, "
                     f"{self.MAX_STEPS} policy steps (record "
                     f"{self.instances[n].best_known if self.instances[n] else self.problem.best_known:g})",
                     self.instances[n], self._adapt(n)) for n in self.SIZES for k in range(self.REPEATS)]

    def grade(self, results: list[dict]) -> float:
        sizes, ties = 0.0, 0.0
        for r in results:
            if not r["valid"]:
                continue
            sizes += r["value"]
            d = r.get("detail") or {}
            v = d.get("min_violations_above_best")
            if isinstance(v, (int, float)) and v >= 0:
                ties += 1.0 / (1.0 + v)
            elif isinstance(d.get("best_at_move"), (int, float)) and isinstance(d.get("max_steps"), (int, float)) \
                    and d["max_steps"] > 0:                   # a step budget: the step clock (machine-independent)
                ties += min(1.0, max(0.0, 1.0 - d["best_at_move"] / d["max_steps"]))
            elif isinstance(d.get("best_at_s"), (int, float)) and r.get("budget_s"):
                ties += min(1.0, max(0.0, 1.0 - d["best_at_s"] / r["budget_s"]))
        return sizes + 0.999 * ties / (len(results) + 1)      # < 1 in total: never outweighs one point of size

    def promote_start(self, best):
        return []                                             # promotion on the target instance runs from scratch


def _is_policy660(problem) -> bool:
    return type(problem).__name__ == "NoFiveSpherePolicy660" and hasattr(problem, "compose") \
        and hasattr(problem, "program_view")


ADAPTERS: list[tuple[Callable, Callable]] = [(_is_policy660, PolicyBenchmark660)]


__all__ = ["Case", "Benchmark", "Grader", "GradedEvaluation", "FITNESSES", "PolicyBenchmark660", "hooks_for",
           "IDENTICAL", "identical_to_parent", "beat_parent", "comparable_fitness", "REFINED_KEY",
           "supports_grading", "objective", "generation_stats", "report", "summary", "case_result"]
