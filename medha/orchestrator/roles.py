"""The roles a supervisor can staff, LocalMesh's roles.yaml as data: each role is a prompt, a gateway role and tier, a
tool allowlist, a budget share and an output schema.

    evolver    runs discovery generations through the Loop's nodes (medha/discovery/loop.py); its prompt is the loop's own
               (medha/discovery/prompt.py), so the evolver adds no prompt text of its own
    analyst    reads the archive and writes scratchpad notes that every later evolver prompt shows
    reviewer   no LLM: re-scores the best construction, certifies it exactly with the problem's certify(), and is the only
               role whose allowlist has "mark_record"
    librarian  no LLM: keeps the cross-run skills (which programs worked), offers them at the start and saves them at the end

A tool is a name in the allowlist; a worker calls Role.require(tool) before it acts, so a role outside its list fails
loudly instead of quietly doing another role's job. The output dataclasses below are what each worker returns, and what
the run report records.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TOOLS = ("loop_nodes", "read_archive", "write_scratchpad", "score", "certify", "mark_record", "skills_read",
         "skills_write")

ANALYST_PROMPT = """You are the analyst of an evolutionary program search on this problem:

{problem}

What the archive shows so far:
{digest}

Write at most three short notes (one line each, no code) that tell the next search programs what to try or to avoid.
Base every note on the numbers above."""


@dataclass(frozen=True)
class Role:
    name: str
    prompt: str
    gateway_role: str            # what the gateway routes on ("propose": fast tier, "reflect": heavy tier); "" no LLM
    tier: str                    # the tier the router's rules give this gateway role ("" for no LLM)
    tools: frozenset
    budget_share: float          # share of the request's LLM calls and tokens the role may spend
    output: str                  # the name of the dataclass its worker returns

    def allows(self, tool: str) -> bool:
        return tool in self.tools

    def require(self, tool: str) -> None:
        if tool not in self.tools:
            raise PermissionError(f"the {self.name} role may not use {tool!r} (allowed: {sorted(self.tools)})")


ROLES: dict[str, Role] = {r.name: r for r in (
    Role("evolver", "medha.discovery.prompt.build: the problem, a parent, inspirations, the scratchpad", "propose",
         "fast", frozenset({"loop_nodes", "read_archive"}), 1.0, "EvolverReport"),
    Role("analyst", ANALYST_PROMPT, "reflect", "heavy", frozenset({"read_archive", "write_scratchpad"}), 0.1,
         "AnalystReport"),
    Role("reviewer", "", "", "", frozenset({"read_archive", "score", "certify", "mark_record"}), 0.0, "ReviewReport"),
    Role("librarian", "", "", "", frozenset({"read_archive", "skills_read", "skills_write"}), 0.0, "LibrarianReport"),
)}


# ---------------------------------------------------------------------------------------------------- output schemas
@dataclass
class EvolverReport:
    agent: int
    children: int                # children proposed this round
    valid: int
    improved: int                # children that beat their parent
    best_value: float            # the best value among its valid children (nan: none)


@dataclass
class AnalystReport:
    notes: list[str]
    source: str                  # "llm" | "rules" (the rules digest when no LLM is wired, or its budget is spent)
    llm_calls: int = 0
    tokens: int = 0


@dataclass
class ReviewReport:
    best_value: float            # the run's claimed best
    rescored: float              # the problem's scorer, run again on the stored construction
    consistent: bool             # the two agree
    certified: dict = field(default_factory=dict)   # {"exact": "p/q", "value": float} | {"skipped": why}
    beats_prior: bool = False
    beats_record: bool = False


@dataclass
class LibrarianReport:
    offered: list[str] = field(default_factory=list)   # skill names given to this run
    saved: list[str] = field(default_factory=list)     # skill names written at its end


__all__ = ["Role", "ROLES", "TOOLS", "ANALYST_PROMPT", "EvolverReport", "AnalystReport", "ReviewReport",
           "LibrarianReport"]
