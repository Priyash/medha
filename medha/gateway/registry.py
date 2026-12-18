"""What models are being served, under which alias and tier, at what relative cost.

An Endpoint is one model on one server. Two endpoints may share an alias, for example the same model on two nodes; the
router then treats them as one choice with failover. `cost` is the relative GPU cost per generated token: 1.0 for the
reference model, about 3.5 for a 14B model in NF4 (planner estimates). With it the bandit compares improvement per unit
of compute, not per call.

A registry is plain data and loads from a dict or a JSON/YAML file:

    endpoints:
      - {alias: fast, model: Qwen/Qwen3-4B, base_url: http://127.0.0.1:8000/v1, tier: fast, cost: 1.0}
      - {alias: heavy, model: Qwen/Qwen3-14B, base_url: http://127.0.0.1:8001/v1, tier: heavy, cost: 3.5}

Tiers. "fast" (volume), "heavy" (planning and reflection) and, since 18 Dec 2026, "coder": a code-specialised model
(Qwen3-Coder-30B-A3B, say) that takes the proposal volume when one is served. ROLE_TIERS says which tier each
gateway role prefers, first served wins: the coder and debugger roles' "propose" goes to the coder tier, else the fast
one, else the heavy one; the strategist's "plan" and the researcher's and analyst's "reflect" go to the heavy tier, else
the fast one. A mixed pool, then, is one small fast model plus one large heavy model (plus, optionally, a coder model):

    endpoints:
      - {alias: fast, model: openai/gpt-oss-20b, base_url: http://127.0.0.1:8011/v1, tier: fast, cost: 1.0}
      - {alias: coder, model: Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8, base_url: http://127.0.0.1:8012/v1, tier: coder}
      - {alias: heavy, model: openai/gpt-oss-120b, base_url: http://127.0.0.1:8013/v1, tier: heavy, cost: 2.0}

When an alias is down the gateway fails over to the first served tier of FAILOVER[tier] (failover_tier).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ("fast", "heavy", "coder")
ROLE_TIERS = {             # gateway role -> tiers in order of preference (router.RulesPolicy)
    "propose": ("coder", "fast", "heavy"),
    "plan": ("heavy", "fast", "coder"),
    "reflect": ("heavy", "fast", "coder"),
    "review": ("heavy", "fast", "coder"),
}
FAILOVER = {               # an alias's tier -> the tiers that answer when every endpoint of it is down
    "fast": ("heavy", "coder"),
    "heavy": ("fast", "coder"),
    "coder": ("fast", "heavy"),
}


@dataclass(frozen=True)
class Endpoint:
    alias: str
    model: str                       # the id the server serves (a Hugging Face id for vLLM)
    base_url: str                    # OpenAI-compatible, ending in /v1
    tier: str = "fast"
    cost: float = 1.0                # relative GPU cost per generated token
    temperatures: tuple[float, ...] = (0.8,)
    max_tokens: int = 2048
    thinking: bool = False           # Qwen3's thinking mode (off: ~2,000 fewer tokens an answer)
    concurrency: int = 16            # requests in flight at once (1 for a Mac's MLX server: on 18 Dec four long
                                     # thinking-mode requests at once killed its generation thread)

    def __post_init__(self):
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, not {self.tier!r}")
        if self.cost <= 0 or not self.temperatures:
            raise ValueError("cost must be positive and at least one temperature given")


@dataclass
class Registry:
    endpoints: list[Endpoint] = field(default_factory=list)

    def tier(self, tier: str) -> list[Endpoint]:
        return [e for e in self.endpoints if e.tier == tier]

    def aliases(self) -> list[str]:
        return list(dict.fromkeys(e.alias for e in self.endpoints))

    def tier_for(self, role: str) -> str | None:
        """The served tier a gateway role goes to (ROLE_TIERS; an unknown role is a proposal), or None if none is."""
        for t in ROLE_TIERS.get(role, ROLE_TIERS["propose"]):
            if self.tier(t):
                return t
        return None

    def failover_tier(self, tier: str) -> str:
        """The tier whose first alias answers when `tier`'s alias is down: the first served one of FAILOVER[tier]
        (fast -> heavy and heavy -> fast, as before the coder tier existed)."""
        order = FAILOVER.get(tier, ("fast", "heavy"))
        return next((t for t in order if self.tier(t)), order[0])

    def by_alias(self, alias: str) -> list[Endpoint]:
        out = [e for e in self.endpoints if e.alias == alias]
        if not out:
            raise KeyError(f"no endpoint serves {alias!r}; served: {self.aliases()}")
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Registry":
        return cls([Endpoint(**{**e, "temperatures": tuple(e.get("temperatures", (0.8,)))}) for e in d["endpoints"]])

    @classmethod
    def load(cls, path: str | Path) -> "Registry":
        text = Path(path).read_text()
        if str(path).endswith((".yaml", ".yml")):
            import yaml

            return cls.from_dict(yaml.safe_load(text))
        return cls.from_dict(json.loads(text))


__all__ = ["Endpoint", "Registry", "TIERS", "ROLE_TIERS", "FAILOVER"]
