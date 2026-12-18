"""The dispatcher: which roles this round staffs, decided from the task's measurable state. Rules first; then, if asked
(--llm-plan), the heavy model proposes a team plan as JSON, which is validated against the catalog, the switches and the
budget, and an invalid plan falls back to the rules. Every decision carries its reason and is logged each round.

Rules (thresholds in DispatchConfig):
    coder        always; the count is team.size_team's n (KV memory, tokens, throughput, cap)
    debugger     the last generation's valid share is below `low_valid` and it left failed programs to fix
    strategist   the best value has not improved for `plateau` generations: new directions
    researcher   the same plateau: known techniques and bounds from the offline digests
    analyst      once there is an archive: early in the run (the first `early` generations), then every `analyst_every`
                 rounds
    reviewer     the best value improved since the last review: re-score, certify, mark (and always at the end). The
                 supervisor checks this again after the round's build, since that is when a new best appears
    librarian    not a round role: it offers skills at the start and saves them at the end
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..discovery.state import RunState
from .roles import ALIASES, LLM_ROLES, ROLES, canonical

ROUND_ROLES = ("coder", "debugger", "strategist", "researcher", "analyst", "reviewer")

PLAN_PROMPT = """You plan the team for one round of an evolutionary program search on problem {problem}.

The run's state:
{signals}

Roles you may staff (name: what it does; most at once):
{catalog}

Coders: at most {max_coders} (the serving limits). LLM calls left in the budget: {calls_left}.
Reply with JSON only: {{"team": {{"role": count, ...}}, "why": "one sentence"}}."""

ROLE_LINES = {
    "coder": "writes or edits a search program for an assigned direction",
    "debugger": "asks for minimal fixes of the last generation's failed programs",
    "strategist": "writes 2-5 search directions for the coders",
    "researcher": "finds known techniques in the offline paper digests",
    "analyst": "writes notes on the archive for later prompts",
    "reviewer": "re-scores and certifies the best construction (no LLM)",
}


@dataclass(frozen=True)
class DispatchConfig:
    low_valid: float = 0.5       # valid share below this adds a debugger
    plateau: int = 3             # generations without a new best that add a strategist and a researcher
    early: int = 2               # generations counted as early (analyst on)
    analyst_every: int = 2
    llm_plan: bool = False       # the heavy model proposes the team (validated; rules on failure)


@dataclass
class Signals:
    round: int                   # this round's number (1-based)
    generation: int
    valid_share: float           # the last generation's valid children / children (nan before any)
    failed: int                  # failed programs of the last generation a debugger could fix
    stalled: int                 # generations since the best value last improved
    new_best: bool               # the best improved since the last review


@dataclass
class TeamPlan:
    counts: dict                 # role -> how many this round
    reasons: dict                # role -> why (or why not)
    source: str                  # "rules" | "llm" | "rules (llm plan invalid: ...)"
    signals: dict = field(default_factory=dict)


def fixable(st: RunState, debugged: set) -> list:
    """The last generation's failed programs a debugger can work on: there is code, it failed in evaluation (not a repeat,
    not an empty answer), and nobody has asked for its fix yet."""
    return [p for p in st.programs if p.generation == st.generation - 1 and p.patch in ("full", "diff") and not p.valid
            and p.code and p.reason and not p.reason.startswith(("repeat of", "unchanged copy"))
            and p.id not in debugged]


def signals(st: RunState, rnd: int, reviewed_value: float, debugged: set) -> Signals:
    last = [p for p in st.programs if p.generation == st.generation - 1 and p.patch in ("full", "diff")]
    share = sum(p.valid for p in last) / len(last) if last else float("nan")
    stalled = 0
    for h in reversed(st.history[:-1]):
        if h["best"] != st.history[-1]["best"]:
            break
        stalled += 1
    new = st.best_program is not None and st.best_value != reviewed_value     # the start construction is no claim
    return Signals(rnd, st.generation, share, len(fixable(st, debugged)), stalled, new)


def rules(sig: Signals, coders: int, cfg: DispatchConfig, disabled: set) -> TeamPlan:
    counts, why = {}, {}

    def put(name, on, reason):
        if on and name in disabled:
            counts[name], why[name] = 0, f"disabled (would have run: {reason})"
        else:
            counts[name], why[name] = (1 if on else 0), reason

    counts["coder"], why["coder"] = coders, f"{coders} sized by team.size_team"
    low = sig.valid_share == sig.valid_share and sig.valid_share < cfg.low_valid
    put("debugger", low and sig.failed > 0,
        f"valid share {sig.valid_share:.2f} {'<' if low else '>='} {cfg.low_valid}, {sig.failed} failed to fix")
    flat = sig.stalled >= cfg.plateau
    put("strategist", flat, f"best flat for {sig.stalled} generations ({'>=' if flat else '<'} {cfg.plateau})")
    put("researcher", flat, f"best flat for {sig.stalled} generations ({'>=' if flat else '<'} {cfg.plateau})")
    early = 1 <= sig.generation <= cfg.early
    due = sig.generation >= 1 and (early or sig.round % max(1, cfg.analyst_every) == 0)
    put("analyst", due, "nothing archived yet" if not sig.generation else
        "early run" if early else (f"every {cfg.analyst_every} rounds" if due else "not due"))
    put("reviewer", sig.new_best, "new best since the last review" if sig.new_best else "no new best")
    return TeamPlan(counts, why, "rules", vars(sig))


def validate(obj, max_coders: int, disabled: set, calls_left: float) -> dict:
    """The plan's counts, or ValueError saying why it is not acceptable."""
    if not isinstance(obj, dict) or not isinstance(obj.get("team"), dict):
        raise ValueError('not an object with a "team" object')
    counts = {}
    for name, n in obj["team"].items():
        try:
            r = canonical(name)
        except KeyError:
            raise ValueError(f"unknown role {name!r}") from None
        if r not in ROUND_ROLES:
            raise ValueError(f"{r} is not a round role")
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ValueError(f"{name}: count {n!r} is not a non-negative integer")
        top = max_coders if r == "coder" else ROLES[r].max_count
        if n > top:
            raise ValueError(f"{name}: {n} > the most allowed ({top})")
        if n and r in disabled:
            raise ValueError(f"{name} is disabled")
        counts[r] = counts.get(r, 0) + n
    if counts.get("coder", 0) < 1:
        raise ValueError("a round needs at least one coder")
    llm = sum(n for r, n in counts.items() if r in LLM_ROLES)
    if llm > calls_left:
        raise ValueError(f"{llm} LLM workers but {calls_left:g} calls left")
    return counts


def parse_json(text: str):
    """The first JSON object or list in a model's answer (it may wrap it in a fence or prose)."""
    m = re.search(r"[\[{].*[\]}]", text, re.S)
    if not m:
        raise ValueError("no JSON in the answer")
    return json.loads(m.group(0))


def llm_plan(complete, problem_key: str, sig: Signals, base: TeamPlan, max_coders: int, disabled: set,
             calls_left: float) -> tuple[TeamPlan, int, int]:
    """(plan, llm calls, tokens). The model's plan if it validates, else the rules' plan with the reason it was refused.
    The reviewer follows the rules whatever the model says (it costs no call and certification is not optional)."""
    catalog = "\n".join(f"- {r}: {ROLE_LINES[r]}; at most {max_coders if r == 'coder' else ROLES[r].max_count}"
                        for r in ROUND_ROLES if r not in disabled)
    prompt = PLAN_PROMPT.format(problem=problem_key, signals=json.dumps(vars(sig)), catalog=catalog,
                                max_coders=max_coders, calls_left=calls_left)
    ans = complete("plan", [prompt])[0]
    try:
        obj = parse_json(ans.text)
        counts = validate(obj, max_coders, disabled, calls_left)
    except (ValueError, json.JSONDecodeError) as e:
        return TeamPlan(base.counts, base.reasons, f"rules (llm plan invalid: {e})", base.signals), 1, ans.tokens
    counts = {r: counts.get(r, 0) for r in ROUND_ROLES}
    counts["reviewer"] = base.counts["reviewer"]
    reasons = {r: f"llm plan: {str(obj.get('why', ''))[:160]}" for r in ROUND_ROLES}
    reasons["reviewer"] = base.reasons["reviewer"]
    return TeamPlan(counts, reasons, "llm", base.signals), 1, ans.tokens


__all__ = ["DispatchConfig", "Signals", "TeamPlan", "ROUND_ROLES", "signals", "fixable", "rules", "validate",
           "llm_plan", "parse_json", "ALIASES"]
