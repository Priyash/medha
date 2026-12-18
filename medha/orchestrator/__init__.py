"""The agent orchestrator v1 (docs/ARCHITECTURE.md): a LangGraph supervisor that turns a request (a problem and a budget)
into a team of role workers over the discovery loop, and returns a typed result.

    roles.py       the role catalog as data: coder (alias evolver), debugger, strategist, researcher, analyst, reviewer,
                   librarian; each a prompt, gateway role and tier, tool allowlist, budget share, count and output schema
    dispatch.py    which roles a round staffs, from the run's measurable state (rules; optionally a validated LLM plan)
    team.py        how many coders run at once, computed every round from KV memory, the token budget and throughput
    workers.py     the workers (the coders and the debugger run through the Loop's nodes); the reviewer alone marks records
    research.py    the researcher's offline search over research/digests/*.md and the problem's hints
    skills.py      the librarian's cross-run memory: small JSON skills in a directory
    supervisor.py  Request -> plan -> rounds (dispatch, think, build, review) -> finish -> Result, with ablation switches

Why a supervisor over the loop and not inside it: the loop (medha/discovery) stays one tested search that other work
changes freely; the orchestrator only calls its public nodes, so every orchestrator claim is an ablation against the same
loop with the orchestrator switched off.
"""

from .dispatch import DispatchConfig
from .roles import ROLES, Role
from .supervisor import Budget, Request, Result, Switches, TeamConfig, run
from .team import Meter, TeamInputs, TeamSize, kv_capacity, size_team

__all__ = ["DispatchConfig", "ROLES", "Role", "Budget", "Request", "Result", "Switches", "TeamConfig", "run", "Meter", "TeamInputs",
           "TeamSize", "kv_capacity", "size_team"]
