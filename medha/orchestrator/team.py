"""How many evolver agents run at once: computed every round from what the server can hold, what the budget has left and
how fast the server answers, never fixed by hand.

    n = max(1, min(memory_slots, token_slots, throughput_slots, cap))

    memory_slots      KV-cache tokens the serving GPU holds // one agent's context. An agent sends `calls_per_agent`
                      prompts a generation, all in flight together, each keeping prompt + answer in the KV cache. Past
                      this, vLLM queues or preempts requests and more agents only add waiting.
    token_slots       tokens left in the budget // tokens one agent spends a generation (the ledger's measured average,
                      or a prior before the first round). More agents than this would spend the budget in one round.
    throughput_slots  measured tokens/s x the target seconds a generation // tokens one agent spends a generation. More
                      agents than this make a generation slower than the target.
    cap               the request's ceiling.

A limit that cannot be computed yet (no KV figure for an external server, no throughput measured) does not bind; the
TeamSize row says so. Every row carries its inputs, so a run's log shows why it used k agents.

The throughput rate is measured at the last round's team size, and a vLLM server answers more tokens/s at a larger batch,
so a measured rate understates the rate at k + 1. When the last generation finished inside the target, the limit therefore
allows at least one agent more than last time; otherwise a small first round would pin the team small for good.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

PRIOR_PROMPT_TOKENS = 2000      # a discovery prompt (problem block, parent, inspirations, scratchpad), before data exists
PRIOR_TOKENS_PER_CALL = 3000    # prompt + answer, before data exists
LIMITS = ("memory", "tokens", "throughput", "cap")


@dataclass(frozen=True)
class TeamInputs:
    cap: int
    calls_per_agent: int                 # prompts one evolver sends a generation (islands x children per island)
    tokens_left: float                   # math.inf: no token budget
    kv_tokens: float | None              # KV-cache tokens the server holds (None: unknown, so memory does not bind)
    context_per_call: float              # tokens one call keeps in the KV cache (prompt + answer)
    tokens_per_agent_gen: float          # tokens one evolver spends a generation
    measured: bool                       # tokens_per_agent_gen came from the ledger (False: the prior)
    tokens_per_s: float | None = None    # measured server throughput (None: not measured yet)
    target_gen_s: float = 0.0            # seconds a generation should take (0: throughput does not bind)
    last_k: int = 0                      # the last round's team size
    last_gen_s: float = 0.0              # the last round's LLM wall time


@dataclass(frozen=True)
class TeamSize:
    n: int
    binding: str                         # the limit that set n: memory | tokens | throughput | cap
    memory_slots: float                  # math.inf: did not bind (not computable)
    token_slots: float
    throughput_slots: float
    cap: int
    inputs: TeamInputs

    def row(self) -> dict:
        def show(v):
            return None if v == math.inf else int(v)
        inp = {k: (None if v == math.inf else v) for k, v in asdict(self.inputs).items()}
        return {"n": self.n, "binding": self.binding, "memory_slots": show(self.memory_slots),
                "token_slots": show(self.token_slots), "throughput_slots": show(self.throughput_slots), "cap": self.cap,
                "inputs": inp}


def size_team(x: TeamInputs) -> TeamSize:
    per_agent_ctx = x.context_per_call * max(1, x.calls_per_agent)
    memory = math.inf if x.kv_tokens is None or per_agent_ctx <= 0 else x.kv_tokens // per_agent_ctx
    tokens = math.inf if x.tokens_left == math.inf or x.tokens_per_agent_gen <= 0 else \
        x.tokens_left // x.tokens_per_agent_gen
    throughput = math.inf
    if x.tokens_per_s and x.target_gen_s > 0 and x.tokens_per_agent_gen > 0:
        throughput = (x.tokens_per_s * x.target_gen_s) // x.tokens_per_agent_gen
        if x.last_k and x.last_gen_s < x.target_gen_s:         # the rate at last_k understates the rate at last_k + 1
            throughput = max(throughput, x.last_k + 1)
    values = dict(zip(LIMITS, (memory, tokens, throughput, x.cap)))
    binding = min(LIMITS, key=lambda k: (values[k], LIMITS.index(k)))
    return TeamSize(max(1, int(min(values.values()))), binding, memory, tokens, throughput, x.cap, x)


@dataclass
class Meter:
    """The evolvers' measured spend, from the ledger after each round (the same numbers the gateway ledger keeps for the
    "propose" role: every Proposal's tokens and seconds)."""
    calls: int = 0
    tokens: int = 0
    agent_gens: int = 0                  # evolver-generations run so far (k a round, summed)
    llm_wall_s: float = 0.0              # wall time of the batched LLM calls
    last_k: int = 0
    last_gen_s: float = 0.0

    def add_round(self, k: int, calls: int, tokens: int, wall_s: float) -> None:
        self.calls += calls
        self.tokens += tokens
        self.agent_gens += k
        self.llm_wall_s += wall_s
        self.last_k, self.last_gen_s = k, wall_s

    def tokens_per_call(self) -> float:
        return self.tokens / self.calls if self.calls else 0.0

    def tokens_per_s(self) -> float | None:
        return self.tokens / self.llm_wall_s if self.tokens and self.llm_wall_s > 0 else None

    def inputs(self, cap: int, calls_per_agent: int, tokens_left: float, kv_tokens: float | None,
               max_answer_tokens: int, target_gen_s: float, prior_tokens_per_call: float = PRIOR_TOKENS_PER_CALL
               ) -> TeamInputs:
        measured = self.agent_gens > 0 and self.calls > 0
        per_call = self.tokens_per_call() if measured else prior_tokens_per_call
        per_agent = self.tokens / self.agent_gens if measured else calls_per_agent * per_call
        # vLLM's paged KV cache fills as a call writes, so a call holds what it actually uses: the measured prompt +
        # answer once there are data; before that, a prior prompt plus the longest answer allowed (the safe side)
        context = per_call if measured else PRIOR_PROMPT_TOKENS + max_answer_tokens
        return TeamInputs(cap, calls_per_agent, tokens_left, kv_tokens, context, per_agent, measured,
                          self.tokens_per_s(), target_gen_s, self.last_k, self.last_gen_s)


def kv_capacity(hf_id: str, gpu_gb: float, gpus: int, bf16: bool, utilisation: float = 0.88) -> float | None:
    """KV-cache tokens vLLM keeps for a registered model served on this hardware (medha.compute.memory's serving plan:
    16-bit if it fits, else NF4, and its tensor-parallel size). None: an unregistered model or no GPU."""
    from ..compute.memory import as_served, serve_plan
    from ..compute.models import MODELS

    spec = next((m for m in MODELS.values() if m.hf_id == hf_id), None)
    if spec is None or gpus <= 0:
        return None
    p = serve_plan(spec, gpu_gb, gpus, bf16)
    return as_served(spec, p.weights).kv_capacity_tokens(gpu_gb, utilisation, p.vllm_tp)


def kv_capacity_here(hf_id: str, utilisation: float = 0.88) -> float | None:
    """kv_capacity on this machine's GPUs (None without CUDA)."""
    from ..compute.memory import host

    gpu_gb, gpus, bf16, _ = host()
    return kv_capacity(hf_id, gpu_gb, gpus, bf16, utilisation)


__all__ = ["TeamInputs", "TeamSize", "size_team", "Meter", "kv_capacity", "kv_capacity_here", "LIMITS",
           "PRIOR_TOKENS_PER_CALL", "PRIOR_PROMPT_TOKENS"]
