"""The supervisor: a request (a problem and a budget) in, a team of role workers run, a typed result out.

LangGraph graph over one Job (plain driver fallback, the same nodes, where LangGraph is not installed):

    plan -> size -> evolve -> analyse -> (stop? review -> librarian -> END : size)

    plan       which roles this run staffs (the switches), the librarian's offer (seed programs and notes), the RunState
    size       how many evolvers this round (team.size_team from the ledger), logged with its inputs
    evolve     k evolvers, one generation (workers.evolve)
    analyse    the analyst's notes, every `analyst_every` rounds
    review     the reviewer re-scores, certifies and marks the best construction
    librarian  saves the run's improving programs as skills

Rules first: the plan is rules over the switches; there is no LLM dispatcher yet. The supervisor is the only caller of
workers, and workers get no handle back to it.

Ablations, for claims at equal LLM calls and tokens (the request's budget caps the total over every role, so an analyst's
calls come out of the evolvers' share):
    orchestrator off   one evolver, no analyst, no librarian (the reviewer still certifies: it costs no LLM call)
    analyst off / librarian off
Result.switches records what was on.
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
from .roles import ROLES, AnalystReport, LibrarianReport, ReviewReport
from .skills import Library
from .team import PRIOR_TOKENS_PER_CALL, Meter, size_team
from .workers import Marks, analyse, evolve, offer_skills, review, save_skills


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
    orchestrator: bool = True    # off: one evolver, no analyst, no librarian
    analyst: bool = True
    librarian: bool = True

    def effective(self) -> dict:
        on = self.orchestrator
        return {"orchestrator": on, "analyst": on and self.analyst, "librarian": on and self.librarian,
                "adaptive_team": on, "reviewer": True}


@dataclass(frozen=True)
class TeamConfig:
    max_agents: int = 4                  # the cap on concurrent evolvers
    kv_tokens: float | None = None       # KV-cache tokens the server holds (team.kv_capacity; None: unknown)
    max_answer_tokens: int = 2048
    prior_tokens_per_call: float = PRIOR_TOKENS_PER_CALL
    target_gen_s: float = 0.0            # 0: throughput does not limit the team
    gpus: int = 1                        # serving GPUs (for the gpu_seconds budget)
    analyst_every: int = 1
    offer_skills: int = 2
    keep_skills: int = 8


@dataclass(frozen=True)
class Request:
    problem: str
    budget: Budget = Budget()
    loop: LoopConfig = LoopConfig()      # each evolver's generation; loop.generations caps the rounds
    switches: Switches = Switches()
    team: TeamConfig = TeamConfig()
    skills_dir: str = ""                 # the librarian's directory ("": no librarian whatever the switch says)
    run_id: str = ""


@dataclass
class Result:
    problem: str
    switches: dict
    best_value: float
    review: ReviewReport
    marks: list[dict]
    team: list[dict]                     # one row a round: n, the binding limit, every limit, their inputs
    rounds: list[dict]                   # one row a round: the evolvers' reports, the analyst's notes, the spend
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
    meter: Meter = field(default_factory=Meter)
    marks: Marks = field(default_factory=Marks)
    library: Library | None = None
    librarian: LibrarianReport = field(default_factory=LibrarianReport)
    analyst_calls: int = 0
    analyst_tokens: int = 0
    k: int = 1
    team_log: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    stop_reason: str = ""
    review: ReviewReport | None = None
    t0: float = field(default_factory=time.time)

    # ------------------------------------------------------------------ spend
    def calls(self) -> int:
        return self.st.ledger.llm_calls + self.analyst_calls

    def tokens(self) -> int:
        return self.st.ledger.tokens + self.analyst_tokens

    def left(self, cap: float, used: float) -> float:
        return math.inf if not cap else max(0.0, cap - used)

    def stop(self) -> str:
        b, st = self.req.budget, self.st
        checks = [
            (self.loop.done(st), "loop: generations, deadline or patience"),
            (b.llm_calls and self.calls() >= b.llm_calls, "budget: LLM calls"),
            (b.tokens and self.tokens() >= b.tokens, "budget: tokens"),
            (b.gpu_seconds and self.meter.llm_wall_s * self.req.team.gpus >= b.gpu_seconds, "budget: GPU seconds"),
            (b.cpu_seconds and st.ledger.eval_seconds >= b.cpu_seconds, "budget: CPU seconds"),
            (b.wall_seconds and time.time() - self.t0 >= b.wall_seconds, "budget: wall clock"),
            (self.rounds and self.rounds[-1]["calls"] == 0 and self.k > 0, "budget: no call fits"),
        ]
        return next((why for hit, why in checks if hit), "")


# ---------------------------------------------------------------------------------------------------- nodes
def node_plan(job: Job) -> Job:
    req = job.req
    job.problem = get(req.problem)
    job.on = req.switches.effective()
    if job.on["librarian"] and not req.skills_dir:
        job.on["librarian"] = False                                    # nowhere to keep skills: recorded as off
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
    job.st.scratchpad = (job.st.scratchpad + notes)[-5:]
    roles = ["evolver"] + [r for r in ("analyst", "librarian") if job.on[r]] + ["reviewer"]
    job.log(f"[orchestrator] problem {job.problem.key}: roles {', '.join(roles)}; switches {job.on}; "
            f"skills offered: {job.librarian.offered or 'none'}")
    return job


def node_size(job: Job) -> Job:
    req, cfg = job.req, job.loop.cfg
    per_agent_calls = cfg.islands * cfg.children_per_island
    cap = req.team.max_agents if job.on["adaptive_team"] else 1
    x = job.meter.inputs(cap, per_agent_calls, job.left(req.budget.tokens, job.tokens()), req.team.kv_tokens,
                         req.team.max_answer_tokens, req.team.target_gen_s, req.team.prior_tokens_per_call)
    size = size_team(x)
    row = {"round": len(job.rounds) + 1, **size.row()}
    if not job.on["adaptive_team"]:
        row["binding"] = "orchestrator off"
    job.k = size.n
    job.team_log.append(row)
    lim = lambda v: "-" if v is None else v                            # noqa: E731
    job.log(f"[orchestrator] round {row['round']}: {job.k} evolver(s), bound by {row['binding']} (memory "
            f"{lim(row['memory_slots'])}, tokens {lim(row['token_slots'])}, throughput {lim(row['throughput_slots'])}, "
            f"cap {row['cap']}; {x.tokens_per_agent_gen:.0f} tokens an agent a generation "
            f"({'measured' if x.measured else 'prior'}), {lim(x.tokens_per_s and round(x.tokens_per_s))} tokens/s)")
    return job


def node_evolve(job: Job) -> Job:
    b, team = job.req.budget, job.req.team
    room = job.left(b.llm_calls, job.calls())
    per_call = job.meter.tokens_per_call() or team.prior_tokens_per_call
    tokens_room = job.left(b.tokens, job.tokens())
    if tokens_room != math.inf:
        room = min(room, max(1, tokens_room // per_call))             # at most one call past the token cap
    rnd = evolve(job.loop, job.st, job.k, None if room == math.inf else int(room))
    job.meter.add_round(job.k, rnd.calls, rnd.tokens, rnd.wall_s)
    job.rounds.append({"round": len(job.rounds) + 1, "agents": job.k, "calls": rnd.calls, "tokens": rnd.tokens,
                       "llm_wall_s": round(rnd.wall_s, 3), "best": job.st.best_value,
                       "evolvers": [asdict(r) for r in rnd.reports]})
    if job.save_to:
        job.st.save(job.save_to)
    return job


def node_analyse(job: Job) -> Job:
    if not job.on["analyst"] or len(job.rounds) % max(1, job.req.team.analyst_every):
        return job
    b, share = job.req.budget, ROLES["analyst"].budget_share

    def room(cap, used, mine):                                         # the whole budget's room, and the analyst's share
        return math.inf if not cap else max(0, min(cap - used, int(cap * share) - mine))

    rep: AnalystReport = analyse(job.problem, job.st, getattr(job.proposer, "complete", None),
                                 calls_left=room(b.llm_calls, job.calls(), job.analyst_calls),
                                 tokens_left=room(b.tokens, job.tokens(), job.analyst_tokens))
    job.analyst_calls += rep.llm_calls
    job.analyst_tokens += rep.tokens
    job.rounds[-1]["analyst"] = asdict(rep)
    return job


def node_review(job: Job) -> Job:
    job.review = review(job.problem, job.st, job.marks)
    job.log(f"[orchestrator] reviewer: best {job.review.best_value:.6g}, re-scored {job.review.rescored:.6g}, "
            f"certified {job.review.certified}")
    return job


def node_librarian(job: Job) -> Job:
    if job.on["librarian"]:
        save_skills(job.library, job.problem, job.st, job.librarian, source=job.req.run_id,
                    keep=job.req.team.keep_skills)
        job.log(f"[orchestrator] librarian saved {job.librarian.saved or 'no new skill'}")
    return job


def route(job: Job) -> str:
    job.stop_reason = job.stop()
    return "review" if job.stop_reason else "size"


NODES = {"plan": node_plan, "size": node_size, "evolve": node_evolve, "analyse": node_analyse, "review": node_review,
         "librarian": node_librarian}


class GraphState(TypedDict):
    job: Any


def build():
    """The compiled LangGraph app; invoke({"job": job})."""
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(GraphState)
    for name, fn in NODES.items():
        g.add_node(name, lambda s, fn=fn: {"job": fn(s["job"])})
    g.add_edge(START, "plan")
    for a, b in (("plan", "size"), ("size", "evolve"), ("evolve", "analyse"), ("review", "librarian")):
        g.add_edge(a, b)
    g.add_conditional_edges("analyse", lambda s: route(s["job"]), {"review": "review", "size": "size"})
    g.add_edge("librarian", END)
    return g.compile()


def _plain(job: Job) -> Job:
    job = node_size(node_plan(job))
    while True:
        job = node_analyse(node_evolve(job))
        if route(job) == "review":
            return node_librarian(node_review(job))
        job = node_size(job)


def run(req: Request, proposer, log=print, save_to=None, driver: str = "graph") -> Result:
    """Run one request to its result. driver: "graph" (LangGraph, falling back to "plain" if it is not installed)."""
    job = Job(req, proposer, log, save_to)
    used = "plain"
    if driver == "graph":
        try:
            app = build()
            limit = 4 * (req.loop.generations + 2) + 10
            job = app.invoke({"job": job}, config={"recursion_limit": limit})["job"]
            used = "langgraph"
        except ImportError:
            log("[orchestrator] langgraph is not installed: the plain driver runs the same nodes")
            job = _plain(job)
    else:
        job = _plain(job)
    st = job.st
    ledger = {"evolver": {"calls": st.ledger.llm_calls, "tokens": st.ledger.tokens,
                          "llm_wall_s": round(job.meter.llm_wall_s, 2)},
              "analyst": {"calls": job.analyst_calls, "tokens": job.analyst_tokens},
              "reviewer": {"calls": 0, "tokens": 0}, "librarian": {"calls": 0, "tokens": 0},
              "total": {"calls": job.calls(), "tokens": job.tokens(),
                        "gpu_seconds": round(job.meter.llm_wall_s * req.team.gpus, 2),
                        "cpu_seconds": round(st.ledger.eval_seconds, 2), "evaluations": st.ledger.evaluations},
              "driver": used}
    return Result(job.problem.key, job.on, st.best_value, job.review, job.marks.rows, job.team_log, job.rounds, ledger,
                  job.stop_reason, job.librarian, round(time.time() - job.t0, 2), st)


__all__ = ["Budget", "Switches", "TeamConfig", "Request", "Result", "Job", "run", "build", "NODES"]
