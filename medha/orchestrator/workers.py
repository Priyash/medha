"""The role workers: plain functions the supervisor calls. A worker gets what it needs as arguments and returns its role's
output dataclass; none of them can reach the supervisor, so only the supervisor spawns workers (no recursion).

    evolve      k evolver agents run one generation together through the Loop's nodes: each selects its parents and
                builds its prompts, then all their prompts go to the model in one batch (the server answers them
                concurrently, which is what the team size budgets for), then check, evaluate and archive as usual
    analyse     the analyst's notes, from the archive (by the LLM when one is wired, else a rules digest)
    review      re-score, certify exactly, and mark the claim (the reviewer only: Marks.mark checks the allowlist)
    offer_skills / save_skills   the librarian, over skills.Library
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field

from ..discovery.loop import Loop
from ..discovery.problem import Problem
from ..discovery.state import RunState
from ..gateway.client import FAILED
from .roles import ROLES, AnalystReport, EvolverReport, LibrarianReport, ReviewReport, Role
from .skills import Library

NOTE_PREFIX = "analyst: "


# ---------------------------------------------------------------------------------------------------- marks
@dataclass
class Marks:
    """The run's record claims. Only a role whose allowlist has "mark_record" (the reviewer) can add one."""
    rows: list[dict] = field(default_factory=list)

    def mark(self, role: Role, claim: dict) -> None:
        role.require("mark_record")
        self.rows.append({"by": role.name, **claim})


# ---------------------------------------------------------------------------------------------------- evolver
@dataclass
class Round:
    reports: list[EvolverReport]
    calls: int
    tokens: int
    wall_s: float                 # the batched LLM call's wall time


def evolve(loop: Loop, st: RunState, k: int, max_calls: int | None = None) -> Round:
    """One generation by k evolvers. max_calls trims the batch (budget): the last agents' children go first."""
    ROLES["evolver"].require("loop_nodes")
    owner, kids = [], []
    for agent in range(k):
        mine = loop.node_prompt(st, loop.node_select(st))
        for c in mine:
            c.group += agent * max(1, len(mine))         # groups stay one agent's (an RL group shares parent and prompt)
        kids += mine
        owner += [agent] * len(mine)
    if max_calls is not None:
        kids, owner = kids[:max(0, max_calls)], owner[:max(0, max_calls)]
    calls0, tokens0, t0 = st.ledger.llm_calls, st.ledger.tokens, time.monotonic()
    kids = loop.node_propose(st, kids)
    wall = time.monotonic() - t0
    calls, tokens = st.ledger.llm_calls - calls0, st.ledger.tokens - tokens0
    if not kids:
        return Round([], 0, 0, 0.0)
    start = len(st.programs)
    st = loop.node_archive(st, loop.node_evaluate(st, loop.node_check(st, kids)))
    promote = getattr(loop, "node_promote", None)            # the loop's own order after archive: promote, reflect, reset
    if promote is not None:
        st = promote(st)
    loop.node_reset(loop.node_reflect(st))
    reports = [EvolverReport(a, 0, 0, 0, math.nan) for a in range(k)]
    for a, p in zip(owner, st.programs[start:]):             # the children, in batch order (promotions come after them)
        r = reports[a]
        r.children += 1
        if p.valid:
            r.valid += 1
            r.improved += p.parent is not None and p.fitness > st.by_id(p.parent).fitness
            if loop.problem.better(p.value, r.best_value):
                r.best_value = p.value
    return Round(reports, calls, tokens, wall)


# ---------------------------------------------------------------------------------------------------- analyst
def digest(problem: Problem, st: RunState) -> list[str]:
    """What the archive says, in a few lines of numbers (the rules analyst's notes, and the LLM analyst's input)."""
    ROLES["analyst"].require("read_archive")
    kids = [p for p in st.programs if p.patch in ("full", "diff")]
    if not kids:
        return []
    last = [p for p in kids if p.generation == st.generation - 1]
    better = [p for p in kids if p.valid and p.parent is not None and p.fitness > st.by_id(p.parent).fitness]
    stuck = 0
    for h in reversed(st.history[:-1]):
        if h["best"] != st.best_value:
            break
        stuck += 1
    lines = [f"best {st.best_value:.6g} after {st.generation} generations; unchanged for the last {stuck}"]
    if last:
        lines.append(f"last generation: {sum(p.valid for p in last)} of {len(last)} children valid, "
                     f"{sum(p in better for p in last)} beat their parent")
    by_patch = {kind: sum(p.patch == kind for p in better) for kind in ("full", "diff")}
    if better:
        lines.append(f"improvements so far: {by_patch['full']} from full rewrites, {by_patch['diff']} from diff edits")
    fails = sorted(st.ledger.failures.items(), key=lambda kv: -kv[1])[:2]
    if fails:
        lines.append("most common failures: " + "; ".join(f"{why} ({n})" for why, n in fails))
    if stuck >= 3:
        lines.append("the search has stalled: change the method, not its constants")
    return lines


def analyse(problem: Problem, st: RunState, complete=None, calls_left: int = 0, tokens_left: float = 0,
            keep: int = 5) -> AnalystReport:
    """Notes into st.scratchpad (the last `keep` lines are kept). complete(role, prompts) is the gateway's; without it,
    or without budget, the notes are the digest itself, at no LLM cost."""
    role = ROLES["analyst"]
    role.require("write_scratchpad")
    facts = digest(problem, st)
    if not facts:
        return AnalystReport([], "rules")
    notes, source, calls, tokens = facts, "rules", 0, 0
    if complete is not None and calls_left > 0 and tokens_left > 0:
        prompt = role.prompt.format(problem=problem.prompt_block(), digest="\n".join(facts))
        ans = complete(role.gateway_role, [prompt])[0]
        calls, tokens = 1, ans.tokens
        if not ans.text.startswith(FAILED):
            lines = [ln.strip(" -*\t") for ln in ans.text.splitlines() if ln.strip(" -*\t")]
            if lines:
                notes, source = [ln[:200] for ln in lines[:3]], "llm"
    st.scratchpad = (st.scratchpad + [NOTE_PREFIX + n for n in notes])[-keep:]
    return AnalystReport(notes, source, calls, tokens)


# ---------------------------------------------------------------------------------------------------- reviewer
def certifier(problem: Problem):
    """The problem module's exact certify(construction), if it has one (as scripts/run/run_discovery.py finds it)."""
    return getattr(sys.modules[type(problem).__module__], "certify", None)


def review(problem: Problem, st: RunState, marks: Marks) -> ReviewReport:
    """Re-score the stored best construction, certify it exactly, and mark the claim. The certificate, when there is one,
    is what the record checks use; the float score only when the problem has no exact certifier."""
    role = ROLES["reviewer"]
    role.require("score")
    rescored = problem.evaluate(st.best_construction) if st.best_construction is not None else None
    value = rescored.value if rescored is not None and rescored.valid else math.nan
    consistent = not math.isnan(value) and abs(value - st.best_value) <= 1e-9 * max(1.0, abs(value))
    rep = ReviewReport(st.best_value, value, consistent)
    role.require("certify")
    cert = certifier(problem)
    if cert is None:
        rep.certified = {"skipped": "the problem has no exact certifier"}
    elif consistent:
        try:
            exact = cert(st.best_construction)
            rep.certified = {"exact": str(exact), "value": float(exact)}
        except ValueError as e:
            rep.certified = {"skipped": str(e)}
    else:
        rep.certified = {"skipped": "the stored construction does not re-score to the claimed best"}
    judged = rep.certified.get("value", value if consistent else math.nan)
    rep.beats_prior = problem.beats(judged, problem.prior_best)
    rep.beats_record = problem.beats(judged)
    if consistent:
        marks.mark(role, {"program": st.best_program, "value": judged, "exact": "value" in rep.certified,
                          "beats_prior": rep.beats_prior, "beats_record": rep.beats_record})
    return rep


# ---------------------------------------------------------------------------------------------------- librarian
def offer_skills(library: Library, problem: Problem, k: int):
    """(skills, report): the best k skills, for the supervisor to seed the run with."""
    ROLES["librarian"].require("skills_read")
    skills = library.offer(problem, k)
    return skills, LibrarianReport(offered=[s.name for s in skills])


def save_skills(library: Library, problem: Problem, st: RunState, report: LibrarianReport, source: str = "",
                keep: int = 8) -> LibrarianReport:
    ROLES["librarian"].require("skills_write")
    report.saved = [s.name for s in library.save(problem, st, source=source, keep=keep)]
    return report


__all__ = ["Marks", "Round", "evolve", "digest", "analyse", "certifier", "review", "offer_skills", "save_skills",
           "NOTE_PREFIX"]
