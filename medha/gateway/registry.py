"""What models are being served, under which alias and tier, at what relative cost.

An Endpoint is one model on one server. Two endpoints may share an alias, for example the same model on two nodes; the
router then treats them as one choice with failover. `cost` is the relative GPU cost per generated token: 1.0 for the
reference model, about 3.5 for a 14B model in NF4 (planner estimates). With it the bandit compares improvement per unit
of compute, not per call.

A registry is plain data and loads from a dict or a JSON/YAML file:

    endpoints:
      - {alias: fast, model: Qwen/Qwen3-4B, base_url: http://127.0.0.1:8000/v1, tier: fast, cost: 1.0}
      - {alias: heavy, model: Qwen/Qwen3-14B, base_url: http://127.0.0.1:8001/v1, tier: heavy, cost: 3.5}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

TIERS = ("fast", "heavy")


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


__all__ = ["Endpoint", "Registry", "TIERS"]
