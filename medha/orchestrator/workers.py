"""The role workers: plain functions the supervisor calls. A worker gets what it needs as arguments and returns its role's
output dataclass; none of them can reach the supervisor, so only the supervisor spawns workers (no recursion).

    build       one generation by the round's coders (and the debugger, if staffed) through the Loop's nodes. Parents:
                under PUCT one call to select.puct_parents for all k coders, split between them (distinct parents, no
                two from one lineage while the archive allows); under weighted selection each coder draws its own. Each
                coder's prompts carry its assigned direction. The debugger's children are fix requests for failed
                programs (parent: the failed program). All prompts go to the model in one batch (the server answers them
                concurrently, which is what the team size budgets for), then check, evaluate, archive, promote, reflect
                and reset, in the loop's own order
    analyse     the analyst's notes (the LLM's when one is wired and the budget allows, else a rules digest)
    research    the researcher's cited notes from the offline digests and the problem's hints
    strategise  the strategist's 2-5 directions (JSON from the LLM, validated; else rules from the notes and the archive)
    review      re-score, certify exactly, and mark the claim (the reviewer only: Marks.mark checks the allowlist)
    offer_skills / save_skills   the librarian, over skills.Library
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field

from ..discovery import select
from ..discovery.loop import Child, Loop
from ..discovery.problem import Problem
from ..discovery.state import RunState
from ..gateway.client import FAILED
from . import research as lib
from .dispatch import fixable, parse_json
from .roles import (DIRECTION_HEADER, ROLES, AnalystReport, CoderReport, DebuggerReport, Direction, LibrarianReport,
                    Note, ResearcherReport, ReviewReport, Role, StrategistReport)
from .skills import Library

NOTE_PREFIX = "analyst: "
RESEARCH_PREFIX = "researcher: "
SCRATCH_KEEP = 8                 # scratchpad lines kept (the analyst, the researcher and the librarian all write there)

GENERIC_DIRECTIONS = (
    ("restart from a randomly perturbed copy of the best construction and keep whichever ends better",
     "the search keeps returning to one basin", "the start of search()"),
    ("change the move set: move blocks or segments of the construction together, not single entries",
     "single-entry moves stall in a local optimum", "the move / proposal step"),
    ("replace random moves with a gradient-based local optimiser (L-BFGS or projected gradient) on a smooth surrogate "
     "of the score", "a smooth surrogate gives a direction where random moves only sample", "the inner optimisation loop"),
    ("accept worse moves with a temperature that decays over budget_s (simulated annealing)",
     "greedy acceptance cannot leave a local optimum", "the acceptance rule"),
    ("change the resolution: refine the construction (more, finer pieces) and optimise again (continuation)",
     "a finer construction can improve where the coarse one is stuck", "the representation"),
)


# ---------------------------------------------------------------------------------------------------- marks
@dataclass
class Marks:
    """The run's record claims. Only a role whose allowlist has "mark_record" (the reviewer) can add one."""
    rows: list[dict] = field(default_factory=list)

    def mark(self, role: Role, claim: dict) -> None:
        role.require("mark_record")
        self.rows.append({"by": role.name, **claim})


# ---------------------------------------------------------------------------------------------------- coders + debugger
@dataclass
class Round:
    coders: list[CoderReport]
    debugger: DebuggerReport | None
    coder_calls: int = 0
    coder_tokens: int = 0
    debug_calls: int = 0
    debug_tokens: int = 0
    wall_s: float = 0.0          # the batched LLM call's wall time


def coder_children(loop: Loop, st: RunState, k: int) -> list[list[Child]]:
    """Each coder's children, selected and prompted. Under PUCT the k coders' parents come from ONE puct_parents call
    (k x per-coder parents), split in order, so no two coders share a parent while the archive has enough lineages."""
    cfg, g = loop.cfg, loop.cfg.group_size
    if cfg.selection == "puct":
        per = st.islands * cfg.children_per_island // g
        heads = select.puct_parents(st, k * per)
        teams = [[Child(h.island, h.id, group=a * per + j) for j, h in enumerate(heads[a * per:(a + 1) * per])
                  for _ in range(g)] for a in range(k)]
        flat = loop.node_prompt(st, [c for t in teams for c in t])
        return [[c for c in flat if c.group // max(1, per) == a] for a in range(k)]
    teams = []
    for a in range(k):
        mine = loop.node_prompt(st, loop.node_select(st))
        for c in mine:
            c.group += a * max(1, len(mine))             # groups stay one coder's (an RL group shares parent and prompt)
        teams.append(mine)
    return teams


def with_direction(prompt: str, d: Direction | None) -> str:
    if d is None:
        return prompt
    return f"{prompt}\n\n{DIRECTION_HEADER} {d.idea} (why: {d.why}; change: {d.part})"


def debug_children(loop: Loop, st: RunState, debugged: set, most: int, group0: int) -> list[Child]:
    ROLES["debugger"].require("read_archive")
    block = loop.problem.prompt_block(hints=loop.cfg.hints)
    out = []
    for n, p in enumerate(fixable(st, debugged)[:max(0, most)]):
        out.append(Child(p.island, p.id, prompt=ROLES["debugger"].prompt.format(problem=block, reason=p.reason,
                                                                               code=p.code.strip()), group=group0 + n))
        debugged.add(p.id)
    return out


def build(loop: Loop, st: RunState, k: int, directions: list[Direction] = (), debug: int = 0, debugged=None,
          max_calls: int | None = None) -> Round:
    """One generation by k coders (+ up to `debug` fix requests). max_calls trims the batch (budget): the last coders'
    children go first; the debugger's few fix requests lead the batch, since the dispatcher staffed it for a reason."""
    ROLES["coder"].require("loop_nodes")
    debugged = set() if debugged is None else debugged
    teams = coder_children(loop, st, k)
    kids, owner = [], []
    for a, mine in enumerate(teams):
        d = directions[a % len(directions)] if directions else None
        for c in mine:
            c.prompt = with_direction(c.prompt, d)
        kids += mine
        owner += [("coder", a)] * len(mine)
    fixes = debug_children(loop, st, debugged, debug, 1 + max((c.group for c in kids), default=0)) if debug else []
    kids, owner = fixes + kids, [("debugger", 0)] * len(fixes) + owner
    if max_calls is not None:
        kids, owner = kids[:max(0, max_calls)], owner[:max(0, max_calls)]
    t0 = time.monotonic()
    kids = loop.node_propose(st, kids)
    wall = time.monotonic() - t0
    owner = owner[:len(kids)]
    rnd = Round([CoderReport(a, directions[a % len(directions)].idea if directions else "", 0, 0, 0, math.nan)
                 for a in range(k)], DebuggerReport() if debug else None, wall_s=wall)
    for (who, _), c in zip(owner, kids):
        if who == "coder":
            rnd.coder_calls, rnd.coder_tokens = rnd.coder_calls + 1, rnd.coder_tokens + c.tokens
        else:
            rnd.debug_calls, rnd.debug_tokens = rnd.debug_calls + 1, rnd.debug_tokens + c.tokens
    if not kids:
        return rnd
    start = len(st.programs)
    st = loop.node_archive(st, loop.node_evaluate(st, loop.node_check(st, kids)))
    promote = getattr(loop, "node_promote", None)            # the loop's own order after archive: promote, reflect, reset
    if promote is not None:
        st = promote(st)
    loop.node_reset(loop.node_reflect(st))
    for (who, a), c, p in zip(owner, kids, st.programs[start:]):   # the children, in batch order (promotions after)
        if who == "debugger":
            rnd.debugger.attempted.append(c.parent)
            rnd.debugger.fixed += p.valid
            continue
        r = rnd.coders[a]
        r.children += 1
        if p.valid:
            r.valid += 1
            r.improved += p.parent is not None and p.fitness > st.by_id(p.parent).fitness
            if loop.problem.better(p.value, r.best_value):
                r.best_value = p.value
    return rnd


# ---------------------------------------------------------------------------------------------------- analyst
def digest(problem: Problem, st: RunState) -> list[str]:
    """What the archive says, in a few lines of numbers (the rules analyst's notes, and every LLM role's input)."""
    ROLES["analyst"].require("read_archive")
    kids = [p for p in st.programs if p.patch in ("full", "diff")]
    if not kids:
        return []
    last = [p for p in kids if p.generation == st.generation - 1]
    better = [p for p in kids if p.valid and p.parent is not None and st.by_id(p.parent).valid
              and p.fitness > st.by_id(p.parent).fitness]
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


def _ask(complete, role: Role, prompt: str, calls_left: float, tokens_left: float):
    """(answer text or None, calls, tokens): one call of the role's gateway role, if there is a gateway and budget."""
    if complete is None or calls_left < 1 or tokens_left <= 0:
        return None, 0, 0
    ans = complete(role.gateway_role, [prompt])[0]
    return (None if ans.text.startswith(FAILED) else ans.text), 1, ans.tokens


def _note(st: RunState, lines: list[str]) -> None:
    st.scratchpad = (st.scratchpad + lines)[-SCRATCH_KEEP:]


def analyse(problem: Problem, st: RunState, complete=None, calls_left: float = 0, tokens_left: float = 0
            ) -> AnalystReport:
    role = ROLES["analyst"]
    role.require("write_scratchpad")
    facts = digest(problem, st)
    if not facts:
        return AnalystReport([], "rules")
    text, calls, tokens = _ask(complete, role, role.prompt.format(problem=problem.prompt_block(),
                                                                  digest="\n".join(facts)), calls_left, tokens_left)
    lines = [ln.strip(" -*\t") for ln in (text or "").splitlines() if ln.strip(" -*\t")]
    notes, source = ([ln[:200] for ln in lines[:3]], "llm") if lines else (facts, "rules")
    _note(st, [NOTE_PREFIX + n for n in notes])
    return AnalystReport(notes, source, calls, tokens)


# ---------------------------------------------------------------------------------------------------- researcher
def research(problem: Problem, st: RunState, complete=None, calls_left: float = 0, tokens_left: float = 0,
             digests_dir=lib.DIGESTS, k: int = 3, hints: bool = True) -> ResearcherReport:
    """Cited notes. Without an LLM the notes are the retrieved passages themselves; with one, its notes are kept only if
    each ends with one of the given citations (an uncited or invented citation is dropped)."""
    role = ROLES["researcher"]
    role.require("read_digests")
    found = lib.search(problem, lib.query(problem, digest(problem, st)), k, digests_dir, hints)
    if not found:
        return ResearcherReport([], "retrieval")
    shown = "\n".join(f"[{p.source}] {p.text[:400]}" for p in found)
    text, calls, tokens = _ask(complete, role, role.prompt.format(problem=problem.prompt_block(), passages=shown,
                                                                  digest="; ".join(digest(problem, st))),
                               calls_left, tokens_left)
    notes = []
    for ln in (text or "").splitlines():
        src = next((p.source for p in found if f"[{p.source}]" in ln), None)
        body = ln.split("[")[0].strip(" -*\t") if src else ""
        if src and body:
            notes.append(Note(body[:220], src))
    source = "llm" if notes else "retrieval"
    notes = notes[:3] or [Note(p.text[:220], p.source) for p in found]
    role.require("write_scratchpad")
    _note(st, [f"{RESEARCH_PREFIX}{n.text} [{n.source}]" for n in notes])
    return ResearcherReport(notes, source, calls, tokens)


# ---------------------------------------------------------------------------------------------------- strategist
def rule_directions(problem: Problem, st: RunState, notes: list[Note], n: int) -> list[Direction]:
    """Directions without an LLM: the researcher's top technique, a fix for the dominant failure, then generic moves. (A
    retrieved passage is a fact, not a plan, so only one is used; the LLM strategist is the one that turns notes into
    plans.)"""
    out = [Direction(nt.text.split(": ", 1)[-1][:160], f"researcher [{nt.source}]", "the search method")
           for nt in notes[:1]]
    fails = sorted(st.ledger.failures.items(), key=lambda kv: -kv[1])
    if fails and "time" in fails[0][0].lower():
        out.append(Direction("check the clock inside every loop and return the best so far before budget_s",
                             f"most failures are {fails[0][0]} ({fails[0][1]})", "the loop termination"))
    out += [Direction(*g) for g in GENERIC_DIRECTIONS]
    return out[:n]


def strategise(problem: Problem, st: RunState, notes: list[Note], n: int, complete=None, calls_left: float = 0,
               tokens_left: float = 0) -> StrategistReport:
    role = ROLES["strategist"]
    role.require("write_directions")
    n = min(5, max(2, n))
    best = st.by_id(st.best_program).code if st.best_program is not None else ""
    text, calls, tokens = _ask(complete, role, role.prompt.format(
        problem=problem.prompt_block(), digest="\n".join(digest(problem, st)), n=n, best=best[:6000],
        notes="\n".join(st.scratchpad) or "(none)"), calls_left, tokens_left)
    dirs = []
    if text:
        try:
            obj = parse_json(text)
            for d in obj if isinstance(obj, list) else []:
                if isinstance(d, dict) and all(isinstance(d.get(key), str) and d[key].strip()
                                               for key in ("idea", "why", "part")):
                    dirs.append(Direction(d["idea"].strip()[:240], d["why"].strip()[:200], d["part"].strip()[:120]))
        except ValueError:
            dirs = []
    if len(dirs) >= 2:
        return StrategistReport(dirs[:n], "llm", calls, tokens)
    return StrategistReport(rule_directions(problem, st, notes, n), "rules", calls, tokens)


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
        marks.mark(role, {"program": st.best_program, "generation": st.generation, "value": judged,
                          "exact": "value" in rep.certified, "beats_prior": rep.beats_prior,
                          "beats_record": rep.beats_record})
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


__all__ = ["Marks", "Round", "build", "coder_children", "debug_children", "with_direction", "digest", "analyse",
           "research", "strategise", "rule_directions", "certifier", "review", "offer_skills", "save_skills",
           "NOTE_PREFIX", "RESEARCH_PREFIX", "GENERIC_DIRECTIONS"]
