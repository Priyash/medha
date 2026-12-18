"""The agent orchestrator v1 (docs/ARCHITECTURE.md): a LangGraph supervisor that turns a request (a problem and a budget)
into a team of role workers over the discovery loop, and returns a typed result.

    roles.py       the roles as data: prompt, gateway role and tier, tool allowlist, budget share, output schema
    team.py        how many evolvers run at once, computed every round from KV memory, the token budget and throughput
    workers.py     the workers: evolver (the Loop's nodes), analyst, reviewer (the only one that marks a record)
    skills.py      the librarian's cross-run memory: small JSON skills in a directory
    supervisor.py  Request -> plan -> rounds (size, evolve, analyse) -> review -> librarian -> Result, with ablation switches

Why a supervisor over the loop and not inside it: the loop (medha/discovery) stays one tested search that other work
changes freely; the orchestrator only calls its public nodes, so every orchestrator claim is an ablation against the same
loop with the orchestrator switched off.
"""

from .roles import ROLES, Role
from .supervisor import Budget, Request, Result, Switches, TeamConfig, run
from .team import Meter, TeamInputs, TeamSize, kv_capacity, size_team

__all__ = ["ROLES", "Role", "Budget", "Request", "Result", "Switches", "TeamConfig", "run", "Meter", "TeamInputs",
           "TeamSize", "kv_capacity", "size_team"]
