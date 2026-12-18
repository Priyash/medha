"""The supervisor: a request (a problem and a budget) in, a team of role sub-agents run, a typed result out. The team is
not fixed: each round the dispatcher (dispatch.py) staffs the roles the task's state calls for, and logs why.

LangGraph graph over one Job (a plain driver runs the same nodes where LangGraph is not installed):

    plan -> dispatch -> think -> build -> review -> (stop? finish -> END : dispatch)

    plan       the switches (which roles may run), the librarian's offer (seed programs and notes), the RunState
    dispatch   the coders' count from team.size_team (KV memory, tokens, throughput, cap: logged with its inputs), then the
               other roles by the rules (or a validated LLM plan); the decision and every reason are logged
    think      analyst, then researcher, then strategist (who reads both), as staffed
    build      the coders (each on its assigned direction) and the debugger, one generation through the Loop's nodes
    review     the reviewer, when the best improved since its last review
    finish     a last review of the final best (unless it was just reviewed), then the librarian saves skills

Every LLM role is charged to the same budget: the request's token and call caps are totals over all roles, and each
non-coder role may spend at most its catalog share, so an ablation compares arms at equal LLM calls and tokens. The
supervisor is the only caller of workers, and workers get no handle back to it.

Ablations: Switches(orchestrator=False) is one coder and the reviewer only (no dispatcher, no other role); any role can be
disabled by name. Result.switches records what was on, and every round row records its team.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, TypedDict

from ..discovery.loop import IDENTITY, Loop, LoopConfig
from ..discovery.problem import Problem
from ..discovery.problems import get
from ..discovery.state import RunState
from . import research as lib
from .dispatch import ROUND_ROLES, DispatchConfig, TeamPlan, llm_plan, rules, signals
from .roles import ROLES, Direction, LibrarianReport, ReviewReport, canonical
from .skills import Library
from .team import PRIOR_TOKENS_PER_CALL, Meter, size_team
from .workers import Marks, analyse, build, offer_skills, research, review, save_skills, strategise

THINKERS = ("analyst", "researcher", "strategist")          # charged outside the loop's ledger


@dataclass(frozen=True)
class Budget:
    """0 means no cap. gpu_seconds is the LLM calls' wall time x the serving GPUs; cpu_seconds is sandbox time."""
    tokens: int = 0
    llm_calls: int = 0
    gpu_seconds: float = 0.0
    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0


@dataclass(frozen=True)
class Switches:
    orchestrator: bool = True    # off: one coder and the reviewer, nothing else
    analyst: bool = True         # the v1 switches, kept
    librarian: bool = True
    disabled: tuple = ()         # any other roles switched off, by name (aliases allowed)

    def disabled_roles(self) -> set:
        off = {canonical(r) for r in self.disabled}
        off |= {r for r, on in (("analyst", self.analyst), ("librarian", self.librarian)) if not on}
        if not self.orchestrator:
            off |= set(ROLES) - {"coder", "reviewer"}
        if "coder" in off:
            raise ValueError("the coder cannot be switched off: a run without coders writes no program")
        return off

    def effective(self) -> dict:
        off = self.disabled_roles()
        return {"orchestrator": self.orchestrator, "adaptive_team": self.orchestrator,
                **{r: r not in off for r in ROLES}, "disabled": sorted(off)}


@dataclass(frozen=True)
class TeamConfig:
    max_agents: int = 4                  # the cap on concurrent coders
    kv_tokens: float | None = None       # KV-cache tokens the server holds (team.kv_capacity; None: unknown)
    max_answer_tokens: int = 2048
    prior_tokens_per_call: float = PRIOR_TOKENS_PER_CALL
    target_gen_s: float = 0.0            # 0: throughput does not limit the team
    gpus: int = 1                        # serving GPUs (for the gpu_seconds budget)
    debug_fixes: int = 0                 # fix requests a debugger sends a round (0: one coder's worth of calls)
    offer_skills: int = 2
    keep_skills: int = 8
    digests_dir: str = str(lib.DIGESTS)


@dataclass(frozen=True)
class Request:
    problem: str
    budget: Budget = Budget()
    loop: LoopConfig = LoopConfig()      # each coder's generation; loop.generations caps the rounds
    switches: Switches = Switches()
    team: TeamConfig = TeamConfig()
    skills_dir: str = ""                 # the librarian's directory ("": no librarian whatever the switch says)
    run_id: str = ""
    dispatch: DispatchConfig = DispatchConfig()


@dataclass
class Result:
    problem: str
    switches: dict
    best_value: float
    review: ReviewReport | None
    marks: list[dict]
    team: list[dict]                     # one row a round: the coders' sizing (n, binding limit, limits, inputs)
    rounds: list[dict]                   # one row a round: the team, its reasons, every worker's report, the spend
    ledger: dict                         # per role and total: LLM calls, tokens, seconds
    stop_reason: str
    librarian: LibrarianReport
    seconds: float
    state: RunState = field(repr=False, default=None)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("state")
        return d


# ---------------------------------------------------------------------------------------------------- the job
@dataclass
class Job:
    """Everything one request's run holds; the graph's nodes read and update it in place."""
    req: Request
    proposer: Any
    log: Any = print
    save_to: Any = None
    problem: Problem = None
    loop: Loop = None
    st: RunState = None
    on: dict = field(default_factory=dict)
    off: set = field(default_factory=set)
    meter: Meter = field(default_factory=Meter)
    marks: Marks = field(default_factory=Marks)
    library: Library | None = None
    librarian: LibrarianReport = field(default_factory=LibrarianReport)
    spend: dict = field(default_factory=lambda: {r: {"calls": 0, "tokens": 0}
                                                 for r in ("coder", "debugger", *THINKERS, "dispatcher")})
    plan: TeamPlan | None = None
    k: int = 1
    directions: list = field(default_factory=list)
    notes: list = field(default_factory=list)            # the researcher's latest notes (the strategist reads them)
    debugged: set = field(default_factory=set)
    reviewed_value: float = math.nan
    team_log: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    stop_reason: str = ""
    review: ReviewReport | None = None
    t0: float = field(default_factory=time.time)

    # ------------------------------------------------------------------ spend
    def calls(self) -> int:
        return self.st.ledger.llm_calls + sum(self.spend[r]["calls"] for r in (*THINKERS, "dispatcher"))

    def tokens(self) -> int:
        return self.st.ledger.tokens + sum(self.spend[r]["tokens"] for r in (*THINKERS, "dispatcher"))

    def left(self, cap: float, used: float) -> float:
        return math.inf if not cap else max(0.0, cap - used)

    def room(self, name: str) -> tuple[float, float]:
        """(calls, tokens) the role may still spend: the whole budget's room, capped by its catalog share."""
        b, share, mine = self.req.budget, ROLES[name].budget_share if name in ROLES else 0.05, self.spend[name]

        def one(cap, used, own):
            return math.inf if not cap else max(0, min(cap - used, int(cap * share) - own))
        return one(b.llm_calls, self.calls(), mine["calls"]), one(b.tokens, self.tokens(), mine["tokens"])

    def charge(self, name: str, calls: int, tokens: int) -> None:
        self.spend[name]["calls"] += calls
        self.spend[name]["tokens"] += tokens

    def stop(self) -> str:
        b, st = self.req.budget, self.st
        checks = [
            (self.loop.done(st), "loop: generations, deadline or patience"),
            (b.llm_calls and self.calls() >= b.llm_calls, "budget: LLM calls"),
            (b.tokens and self.tokens() >= b.tokens, "budget: tokens"),
            (b.gpu_seconds and self.meter.llm_wall_s * self.req.team.gpus >= b.gpu_seconds, "budget: GPU seconds"),
            (b.cpu_seconds and st.ledger.eval_seconds >= b.cpu_seconds, "budget: CPU seconds"),
            (b.wall_seconds and time.time() - self.t0 >= b.wall_seconds, "budget: wall clock"),
            (self.rounds and self.rounds[-1]["calls"] == 0, "budget: no call fits"),
        ]
        return next((why for hit, why in checks if hit), "")


# ---------------------------------------------------------------------------------------------------- nodes
def node_plan(job: Job) -> Job:
    req = job.req
    job.problem = get(req.problem)
    job.off = req.switches.disabled_roles()
    if "librarian" not in job.off and not req.skills_dir:
        job.off.add("librarian")                                       # nowhere to keep skills: recorded as off
    job.on = {**req.switches.effective(), **{r: r not in job.off for r in ROLES}, "disabled": sorted(job.off),
              "llm_plan": req.dispatch.llm_plan and req.switches.orchestrator}
    cfg, notes = req.loop, []
    if job.on["librarian"]:
        job.library = Library(req.skills_dir)
        skills, job.librarian = offer_skills(job.library, job.problem, req.team.offer_skills)
        if skills:
            cfg = dataclasses.replace(cfg, seed_programs=tuple(cfg.seed_programs or (IDENTITY,)) +
                                      tuple(s.program for s in skills))
            notes = [f"skill {s.name} from an earlier run: {s.note}" for s in skills]
    job.loop = Loop(job.problem, job.proposer, cfg)
    job.st = job.loop.init()
    job.st.scratchpad = (job.st.scratchpad + notes)[-8:]
    job.log(f"[orchestrator] problem {job.problem.key}: catalog {', '.join(ROLES)}; disabled "
            f"{sorted(job.off) or 'none'}; skills offered: {job.librarian.offered or 'none'}")
    return job


def _size(job: Job) -> int:
    req, cfg = job.req, job.loop.cfg
    cap = req.team.max_agents if job.on["adaptive_team"] else 1
    x = job.meter.inputs(cap, cfg.islands * cfg.children_per_island, job.left(req.budget.tokens, job.tokens()),
                         req.team.kv_tokens, req.team.max_answer_tokens, req.team.target_gen_s,
                         req.team.prior_tokens_per_call)
    size = size_team(x)
    row = {"round": len(job.rounds) + 1, **size.row()}
    if not job.on["adaptive_team"]:
        row["binding"] = "orchestrator off"
    job.team_log.append(row)
    lim = lambda v: "-" if v is None else v                            # noqa: E731
    job.log(f"[orchestrator] round {row['round']}: {size.n} coder(s), bound by {row['binding']} (memory "
            f"{lim(row['memory_slots'])}, tokens {lim(row['token_slots'])}, throughput {lim(row['throughput_slots'])}, "
            f"cap {row['cap']}; {x.tokens_per_agent_gen:.0f} tokens a coder a generation "
            f"({'measured' if x.measured else 'prior'}), {lim(x.tokens_per_s and round(x.tokens_per_s))} tokens/s)")
    return size.n


def node_dispatch(job: Job) -> Job:
    coders = _size(job)
    sig = signals(job.st, len(job.rounds) + 1, job.reviewed_value, job.debugged)
    plan = rules(sig, coders, job.req.dispatch, job.off)
    if job.on["llm_plan"]:
        complete = getattr(job.proposer, "complete", None)
        calls, tokens = job.room("dispatcher")
        if complete is None:
            plan.source = "rules (llm plan asked for, but no gateway is wired)"
        elif calls < 1 or tokens <= 0:
            plan.source = "rules (llm plan asked for, but its budget share is spent)"
        else:
            plan, c, t = llm_plan(complete, job.problem.key, sig, plan, coders, job.off,
                                  job.left(job.req.budget.llm_calls, job.calls() + 1))
            job.charge("dispatcher", c, t)
    job.plan, job.k = plan, plan.counts["coder"]
    staffed = {r: n for r, n in plan.counts.items() if n}
    job.log(f"[orchestrator] round {sig.round} team {staffed} ({plan.source}): " +
            "; ".join(f"{r}: {plan.reasons[r]}" for r in ROUND_ROLES))
    job.rounds.append({"round": sig.round, "team": dict(plan.counts), "reasons": dict(plan.reasons),
                       "plan_source": plan.source, "signals": plan.signals})
    return job


def node_think(job: Job) -> Job:
    row, complete = job.rounds[-1], getattr(job.proposer, "complete", None)
    if job.plan.counts.get("analyst"):
        rep = analyse(job.problem, job.st, complete, *job.room("analyst"))
        job.charge("analyst", rep.llm_calls, rep.tokens)
        row["analyst"] = asdict(rep)
    if job.plan.counts.get("researcher"):
        rep = research(job.problem, job.st, complete, *job.room("researcher"), digests_dir=job.req.team.digests_dir,
                       hints=job.loop.cfg.hints)
        job.charge("researcher", rep.llm_calls, rep.tokens)
        job.notes = rep.notes
        row["researcher"] = asdict(rep)
    if job.plan.counts.get("strategist"):
        rep = strategise(job.problem, job.st, job.notes, job.k, complete, *job.room("strategist"))
        job.charge("strategist", rep.llm_calls, rep.tokens)
        job.directions = rep.directions
        row["strategist"] = asdict(rep)
    return job


def node_build(job: Job) -> Job:
    b, team, cfg = job.req.budget, job.req.team, job.loop.cfg
    room = job.left(b.llm_calls, job.calls())
    per_call = job.meter.tokens_per_call() or team.prior_tokens_per_call
    tokens_room = job.left(b.tokens, job.tokens())
    if tokens_room != math.inf:
        room = min(room, max(1, tokens_room // per_call))             # at most one call past the token cap
    fixes = (team.debug_fixes or cfg.islands * cfg.children_per_island) if job.plan.counts.get("debugger") else 0
    directions: list[Direction] = job.directions if job.on["strategist"] else []
    rnd = build(job.loop, job.st, job.k, directions, fixes, job.debugged, None if room == math.inf else int(room))
    job.meter.add_round(job.k, rnd.coder_calls, rnd.coder_tokens, rnd.wall_s)
    job.charge("coder", rnd.coder_calls, rnd.coder_tokens)
    job.charge("debugger", rnd.debug_calls, rnd.debug_tokens)
    job.rounds[-1].update({"agents": job.k, "calls": rnd.coder_calls + rnd.debug_calls,
                           "tokens": rnd.coder_tokens + rnd.debug_tokens, "llm_wall_s": round(rnd.wall_s, 3),
                           "best": job.st.best_value, "coders": [asdict(r) for r in rnd.coders],
                           **({"debugger": asdict(rnd.debugger)} if rnd.debugger else {})})
    if job.save_to:
        job.st.save(job.save_to)
    return job


def _review(job: Job) -> None:
    job.review = review(job.problem, job.st, job.marks)
    job.reviewed_value = job.st.best_value
    job.log(f"[orchestrator] reviewer: best {job.review.best_value:.6g}, re-scored {job.review.rescored:.6g}, "
            f"certified {job.review.certified}")


def node_review(job: Job) -> Job:
    """The reviewer rule, checked after the build (when a new best appears): the best improved since the last review."""
    row, st = job.rounds[-1], job.st
    new = st.best_program is not None and st.best_value != job.reviewed_value
    if new and job.on["reviewer"]:
        row["team"]["reviewer"], row["reasons"]["reviewer"] = 1, "new best this round"
        _review(job)
        row["review"] = asdict(job.review)
    elif new:
        row["team"]["reviewer"], row["reasons"]["reviewer"] = 0, "disabled (would have run: new best this round)"
    return job


def node_finish(job: Job) -> Job:
    if job.on["reviewer"] and (job.review is None or job.reviewed_value != job.st.best_value):
        _review(job)
    if job.on["librarian"]:
        save_skills(job.library, job.problem, job.st, job.librarian, source=job.req.run_id,
                    keep=job.req.team.keep_skills)
        job.log(f"[orchestrator] librarian saved {job.librarian.saved or 'no new skill'}")
    return job


def route(job: Job) -> str:
    job.stop_reason = job.stop()
    return "finish" if job.stop_reason else "dispatch"


NODES = {"plan": node_plan, "dispatch": node_dispatch, "think": node_think, "build": node_build,
         "review": node_review, "finish": node_finish}


class GraphState(TypedDict):
    job: Any


def build_graph():
    """The compiled LangGraph app; invoke({"job": job})."""
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(GraphState)
    for name, fn in NODES.items():
        g.add_node(name, lambda s, fn=fn: {"job": fn(s["job"])})
    g.add_edge(START, "plan")
    for a, b in (("plan", "dispatch"), ("dispatch", "think"), ("think", "build"), ("build", "review")):
        g.add_edge(a, b)
    g.add_conditional_edges("review", lambda s: route(s["job"]), {"finish": "finish", "dispatch": "dispatch"})
    g.add_edge("finish", END)
    return g.compile()


def _plain(job: Job) -> Job:
    job = node_plan(job)
    while True:
        job = node_review(node_build(node_think(node_dispatch(job))))
        if route(job) == "finish":
            return node_finish(job)


def run(req: Request, proposer, log=print, save_to=None, driver: str = "graph") -> Result:
    """Run one request to its result. driver: "graph" (LangGraph, falling back to "plain" if it is not installed)."""
    job = Job(req, proposer, log, save_to)
    used = "plain"
    if driver == "graph":
        try:
            app = build_graph()
            limit = 5 * (req.loop.generations + 2) + 10
            job = app.invoke({"job": job}, config={"recursion_limit": limit})["job"]
            used = "langgraph"
        except ImportError:
            log("[orchestrator] langgraph is not installed: the plain driver runs the same nodes")
            job = _plain(job)
    else:
        job = _plain(job)
    st = job.st
    ledger = {**{r: dict(v) for r, v in job.spend.items()}, "reviewer": {"calls": 0, "tokens": 0},
              "librarian": {"calls": 0, "tokens": 0},
              "total": {"calls": job.calls(), "tokens": job.tokens(),
                        "llm_wall_s": round(job.meter.llm_wall_s, 2),
                        "gpu_seconds": round(job.meter.llm_wall_s * req.team.gpus, 2),
                        "cpu_seconds": round(st.ledger.eval_seconds, 2), "evaluations": st.ledger.evaluations},
              "driver": used}
    return Result(job.problem.key, job.on, st.best_value, job.review, job.marks.rows, job.team_log, job.rounds, ledger,
                  job.stop_reason, job.librarian, round(time.time() - job.t0, 2), st)


__all__ = ["Budget", "Switches", "TeamConfig", "Request", "Result", "Job", "run", "build_graph", "NODES", "DispatchConfig"]
