"""The role catalog: every kind of sub-agent the supervisor can staff, as data (LocalMesh's roles.yaml). Each role is a
prompt, a gateway role and tier, a tool allowlist, a budget share, how many may run at once, and an output schema.

    coder       writes or edits a search program for one assigned direction (the loop's proposal step; "evolver" is an
                alias, so v1 configs still work). Count: sized every round by team.size_team
    debugger    takes children that failed (exception, timeout, invalid construction: the reason is in the program record)
                and asks for the smallest fix of that program; it raises the valid-program rate
    strategist  reads the problem, the archive summary and the analyst / researcher notes, and writes 2-5 concrete search
                directions (idea, why, which program part to change) that the coders are assigned to
    researcher  offline only: searches research/digests/*.md and the problem's own statement and hints for techniques and
                bounds relevant to the stall, and writes notes that cite their source line
    analyst     reads the archive and writes scratchpad notes every later prompt shows
    reviewer    no LLM: re-scores and certifies the best construction exactly; the ONLY role whose allowlist has
                "mark_record"
    librarian   no LLM: cross-run skills (which programs worked), offered at the start and saved at the end

Gateway roles are what medha.gateway's router reads: RulesPolicy sends "plan" and "reflect" to the heavy tier when one is
served (else the fast one) and "propose" to the fast tier (the coder alias, when a registry serves one, is a fast-tier
alias). A worker calls Role.require(tool) before it acts, so a role outside its allowlist fails loudly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TOOLS = ("loop_nodes", "read_archive", "write_scratchpad", "read_digests", "write_directions", "score", "certify",
         "mark_record", "skills_read", "skills_write")

ANALYST_PROMPT = """You are the analyst of an evolutionary program search on this problem:

{problem}

What the archive shows so far:
{digest}

Write at most three short notes (one line each, no code) that tell the next search programs what to try or to avoid.
Base every note on the numbers above."""

STRATEGIST_PROMPT = """You are the strategist of an evolutionary program search on this problem:

{problem}

The archive so far:
{digest}

Notes from the analyst and the researcher:
{notes}

The best program so far:
```python
{best}
```

Propose {n} different, concrete search directions for the next programs. Reply with JSON only: a list of objects with
keys "idea" (what to do), "why" (which fact above supports it) and "part" (which part of the program to change)."""

RESEARCHER_PROMPT = """You are the researcher of an evolutionary program search on this problem:

{problem}

The search: {digest}

Passages from our offline paper digests and the problem's source, each with its citation:
{passages}

Write at most three notes (one line each) on techniques or bounds from these passages that could help the search now.
End every note with the citation of the passage it uses, in square brackets, exactly as given."""

DEBUGGER_PROMPT = """{problem}

This search program failed. The evaluation said: {reason}

```python
{code}
```

Make the smallest change that fixes this failure and keep the method as it is. Reply with the complete fixed program in
one ```python block."""

DIRECTION_HEADER = "Your assigned direction (follow it):"


@dataclass(frozen=True)
class Role:
    name: str
    prompt: str
    gateway_role: str            # what the gateway routes on ("propose": fast / coder, "plan" and "reflect": heavy); ""
    tier: str                    # the tier the router's rules give that gateway role ("" for no LLM)
    tools: frozenset
    budget_share: float          # share of the request's LLM calls and tokens the role may spend (coders: the rest)
    max_count: int               # how many at once (0: sized by team.size_team)
    output: str                  # the dataclass its worker returns

    def allows(self, tool: str) -> bool:
        return tool in self.tools

    def require(self, tool: str) -> None:
        if tool not in self.tools:
            raise PermissionError(f"the {self.name} role may not use {tool!r} (allowed: {sorted(self.tools)})")


ROLES: dict[str, Role] = {r.name: r for r in (
    Role("coder", "medha.discovery.prompt.build (the problem, a parent, inspirations, the scratchpad) + one direction",
         "propose", "fast", frozenset({"loop_nodes", "read_archive"}), 1.0, 0, "CoderReport"),
    Role("debugger", DEBUGGER_PROMPT, "propose", "fast", frozenset({"loop_nodes", "read_archive"}), 0.2, 1,
         "DebuggerReport"),
    Role("strategist", STRATEGIST_PROMPT, "plan", "heavy", frozenset({"read_archive", "write_directions"}), 0.05, 1,
         "StrategistReport"),
    Role("researcher", RESEARCHER_PROMPT, "reflect", "heavy",
         frozenset({"read_archive", "read_digests", "write_scratchpad"}), 0.05, 1, "ResearcherReport"),
    Role("analyst", ANALYST_PROMPT, "reflect", "heavy", frozenset({"read_archive", "write_scratchpad"}), 0.05, 1,
         "AnalystReport"),
    Role("reviewer", "", "", "", frozenset({"read_archive", "score", "certify", "mark_record"}), 0.0, 1, "ReviewReport"),
    Role("librarian", "", "", "", frozenset({"read_archive", "skills_read", "skills_write"}), 0.0, 1, "LibrarianReport"),
)}
ALIASES = {"evolver": "coder"}
LLM_ROLES = tuple(r for r, role in ROLES.items() if role.gateway_role)


def canonical(name: str) -> str:
    """The catalog name for a role name or alias; KeyError for an unknown one."""
    name = ALIASES.get(name, name)
    if name not in ROLES:
        raise KeyError(f"no role {name!r}; the catalog has {sorted(ROLES)} (aliases {ALIASES})")
    return name


def role(name: str) -> Role:
    return ROLES[canonical(name)]


# ---------------------------------------------------------------------------------------------------- output schemas
@dataclass
class Direction:
    idea: str
    why: str
    part: str                    # which part of the program to change


@dataclass
class Note:
    text: str
    source: str                  # "research/digests/x.md:L12", "problem statement" or "problem hints"


@dataclass
class CoderReport:
    agent: int
    direction: str               # the idea it was assigned ("" when the run has no directions yet)
    children: int
    valid: int
    improved: int                # children that beat their parent
    best_value: float            # nan: no valid child


@dataclass
class DebuggerReport:
    attempted: list[int] = field(default_factory=list)   # the failed programs it asked fixes for
    fixed: int = 0               # fixes that came back valid


@dataclass
class StrategistReport:
    directions: list[Direction]
    source: str                  # "llm" | "rules"
    llm_calls: int = 0
    tokens: int = 0


@dataclass
class ResearcherReport:
    notes: list[Note]
    source: str                  # "llm" | "retrieval"
    llm_calls: int = 0
    tokens: int = 0


@dataclass
class AnalystReport:
    notes: list[str]
    source: str                  # "llm" | "rules"
    llm_calls: int = 0
    tokens: int = 0


@dataclass
class ReviewReport:
    best_value: float
    rescored: float
    consistent: bool
    certified: dict = field(default_factory=dict)   # {"exact": "p/q", "value": float} | {"skipped": why}
    beats_prior: bool = False
    beats_record: bool = False


@dataclass
class LibrarianReport:
    offered: list[str] = field(default_factory=list)
    saved: list[str] = field(default_factory=list)


EvolverReport = CoderReport      # the v1 name

__all__ = ["Role", "ROLES", "ALIASES", "LLM_ROLES", "TOOLS", "canonical", "role", "Direction", "Note", "CoderReport",
           "EvolverReport", "DebuggerReport", "StrategistReport", "ResearcherReport", "AnalystReport", "ReviewReport",
           "LibrarianReport", "ANALYST_PROMPT", "STRATEGIST_PROMPT", "RESEARCHER_PROMPT", "DEBUGGER_PROMPT",
           "DIRECTION_HEADER"]
