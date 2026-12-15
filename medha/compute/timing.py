"""From counted work to seconds on a given GPU.

Every term is a roofline with an efficiency factor plus a fixed overhead, bracketed by three scenarios:

    forward pass   max(2·C·T / (peak·mfu), W / (bw·bw_eff)) + layers · launch      (eager PyTorch, no KV cache)
    training step  2 x the forward compute and weight traffic (the base is frozen: activation grads only)
                   + 2.5 x the launch overhead + a CPU-side cost per step (optimizer, CPS bookkeeping)
    vLLM generate  prefill 2·C·P / (peak·mfu) + waves · decode steps · (W/(bw·bw_eff) + 2·C·c/(peak·mfu) + step overhead)
                   c = sequences in flight = min(sequences in the call, KV-cache capacity / tokens per sequence),
                   waves = sequences / c. The weight read and the compute are added, not maxed: an upper
                   bound that stays safe when calls of very different sizes are averaged.

C: compute parameters, W: weight bytes, T: tokens in the batch (padded), P: prompt tokens.
`optimistic` and `pessimistic` move every factor together, so the bracket is wide on purpose; `calibrate`
narrows it with seconds measured on a real run.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import Flavor
from .models import ModelSpec
from .workload import Workload


@dataclass(frozen=True)
class Scenario:
    name: str
    chars_per_token: float = 3.2     # stand-in counts bytes; real tokenizers pack ~2.5-4 chars per token here
    mfu: float = 0.30                # achieved fraction of peak FLOPs, small-batch eager PyTorch
    bw_eff: float = 0.65             # achieved fraction of HBM bandwidth
    launch_ms_per_layer: float = 0.5 # eager kernel-launch + Python overhead per decoder layer per forward
    step_cpu_ms: float = 10.0        # per training step, outside the model
    out_tokens: float = 180.0        # CAC: mean generated tokens per sample (capped by max_tokens)
    # CAC in thinking mode: reasoning + answer per sample (capped by max_tokens). Calibrated on 9 Dec: the open
    # thinking gate (1,280 answers, one T4) had not finished after ~11.3 h of generation, which this model matches
    # only with answers averaging >= ~2,600 tokens (hard puzzles run the reasoning to the cap)
    think_tokens: float = 3000.0
    tail: float = 1.5                # CAC: decode steps per call = longest sample / mean sample
    vllm_step_ms: float = 3.0        # vLLM scheduler overhead per decode step
    vllm_init_s: float = 120.0       # engine start: weights + CUDA graphs + KV-cache profiling
    startup_min: float = 9.0         # image pull + pip install + test suite, once per Job
    download_gbps: float = 0.3       # GB/s from the Hub into the Job (once per model)
    load_gbps: float = 1.0           # GB/s from local cache into GPU (each bench arm reloads)
    host_factor: float = 1.0         # CAC host work (sandbox, search) on the Job's CPU vs the profiling CPU


SCENARIOS = {
    "optimistic": Scenario("optimistic", chars_per_token=4.0, mfu=0.45, bw_eff=0.80, launch_ms_per_layer=0.35,
                           step_cpu_ms=5, out_tokens=110, think_tokens=2000, tail=1.3, vllm_step_ms=2,
                           vllm_init_s=60, startup_min=6,
                           download_gbps=0.5, load_gbps=2.0, host_factor=0.6),
    "expected": Scenario("expected"),
    "pessimistic": Scenario("pessimistic", chars_per_token=2.5, think_tokens=4096, mfu=0.20, bw_eff=0.50, launch_ms_per_layer=0.7,
                            step_cpu_ms=20, out_tokens=384, tail=1.0, vllm_step_ms=5, vllm_init_s=240,
                            startup_min=14, download_gbps=0.15, load_gbps=0.5, host_factor=1.5),
}


class TimeModel:
    def __init__(self, scenario: Scenario):
        self.s = scenario

    def _pass(self, m: ModelSpec, g: Flavor, calls: int, tokens: float) -> float:
        """Seconds for `calls` forward passes covering `tokens` real tokens in total."""
        if calls == 0:
            return 0.0
        per_call_tokens = tokens / calls
        compute = 2 * m.compute_b * 1e9 * per_call_tokens / (g.tflops * 1e12 * self.s.mfu)
        memory = m.weights_gb * 1e9 / (g.tbps * 1e12 * self.s.bw_eff)
        return calls * (max(compute, memory) + m.layers * self.s.launch_ms_per_layer / 1e3)

    def bench_seconds(self, w: Workload, m: ModelSpec, g: Flavor) -> float:
        cpt = self.s.chars_per_token
        fwd = self._pass(m, g, w.fwd_calls, w.fwd_tokens / cpt)
        train = 2 * self._pass(m, g, w.train_calls, w.train_tokens / cpt)
        train += w.train_calls * (0.5 * m.layers * self.s.launch_ms_per_layer + self.s.step_cpu_ms) / 1e3
        return fwd + train

    def generate_seconds(self, w: Workload, m: ModelSpec, g: Flavor, thinking: bool = False) -> float:
        if w.gen_calls == 0:
            return 0.0
        tp = m.vllm_tp(g.mem_gb, g.gpus, long_answers=thinking)
        scale = tp * (0.8 if tp > 1 else 1.0)            # tensor parallel over PCIe: ~20% lost to all-reduce
        peak, cpt = g.tflops * 1e12 * scale, self.s.chars_per_token
        prompts = w.gen_prompts or w.gen_calls          # profiles made before batching: one prompt per call
        prefill = 2 * m.compute_b * 1e9 * (w.prompt_chars / cpt) / (peak * self.s.mfu)
        mean_out = self.s.think_tokens if thinking else self.s.out_tokens
        steps = min(w.max_tokens or mean_out, mean_out * self.s.tail)
        if thinking and w.max_tokens and mean_out * self.s.tail >= w.max_tokens:
            steps += 512    # budget forcing: an answer cut off at the cap gets up to 512 tokens to answer (backends)
        per_seq_tokens = w.prompt_chars / cpt / prompts + steps
        seqs_per_call = w.gen_seqs / w.gen_calls
        kv = m.kv_capacity_tokens(g.mem_gb, m.vllm_utilisation(g.mem_gb, tp=tp), tp)
        in_flight = max(1.0, min(seqs_per_call, kv / per_seq_tokens))
        waves = seqs_per_call / in_flight
        # every decode step reads the weights AND the KV cache of every sequence in flight (on average half its
        # length so far). With 4k-token reasoning answers the cache read is ~40% of the weights' on a T4: left out,
        # the 9 Dec thinking gate was priced at 6.2 h and ran past 11.75 h
        kv_read = in_flight * (per_seq_tokens - steps / 2) * m.kv_kb_per_token * 1e3
        step = ((m.weights_gb * 1e9 + kv_read) / (g.tbps * 1e12 * scale * self.s.bw_eff)
                + 2 * m.compute_b * 1e9 * in_flight / (peak * self.s.mfu) + self.s.vllm_step_ms / 1e3)
        return prefill + w.gen_calls * waves * steps * step

    def load_seconds(self, m: ModelSpec, loads: int) -> float:
        return loads * (m.weights_gb / self.s.load_gbps + 10)

    def download_seconds(self, m: ModelSpec) -> float:
        return m.weights_gb / self.s.download_gbps


__all__ = ["Scenario", "SCENARIOS", "TimeModel"]
