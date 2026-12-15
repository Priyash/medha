"""Replay a plan step on stand-ins and record its Workload (see profile.py for what is counted)."""

from __future__ import annotations

import contextlib
import random
import tempfile
import time
from pathlib import Path

from .plan import Step
from .profile import BackboneCounter, CountingBackend, ProfileStore, Workload


class ByteTokenizer:
    """Offline stand-in for a Hugging Face tokenizer: bytes 0-255, specials 256-258."""

    bos_token_id, eos_token_id, pad_token_id = 256, 257, 258

    def __len__(self):
        return 300

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def standin_cortex(max_len_bytes: int = 768, mem_slots: int = 1024, intermediate_size: int = 128):
    """A 4-layer random Qwen3 behind the real PretrainedCortex. 768 bytes ~ the real 256-token window."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    from ..cortex.pretrained import HFTokenizer, PretrainedConfig, PretrainedCortex

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=intermediate_size, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=max_len_bytes)
    lm = AutoModelForCausalLM.from_config(cfg).eval()
    return PretrainedCortex(lm, HFTokenizer(ByteTokenizer()),
                            PretrainedConfig(model_id="standin", mem_slots=mem_slots, mem_topk=4, max_len=max_len_bytes))


class CapableReader(contextlib.AbstractContextManager):
    """During a replay, the frozen teacher's read of a source still runs (its passes are counted) but returns
    the source's stated answer, as a capable base model would. Without this the random stand-in disagrees
    with itself, triage finds nothing to write, and grounded arms would look free."""

    def __enter__(self):
        from ..evolution.policy import ConsolidationPolicy

        self._cls, self._orig = ConsolidationPolicy, ConsolidationPolicy._read
        orig = self._orig

        def read(policy, ep):
            orig(policy, ep)
            return ep.item.queries[0][1]

        ConsolidationPolicy._read = read
        return self

    def __exit__(self, *exc):
        self._cls._read = self._orig
        return False


class Replayer:
    """Replays each bench at two small sizes and extrapolates affinely to the plan's size.

    Why affine is exact enough here: every per-write cost (training steps, certification passes) is
    stationary, a facts run always evaluates 10 times whatever its length (eval_every = writes // 10), an
    autonomy cycle ingests a fixed-size corpus under a fixed per-cycle budget, and an evolve run triages a
    fixed episode stream with `budget` capping the writes. What is left is a per-arm constant (loading,
    splitting the known set, baselines), which is the intercept. CAC runs are affine in cycles (each cycle
    draws a fixed number of tasks); the gate is replayed at full size.

    For CAC, `wall_seconds` is kept and extrapolated too: it is host-side work (sandboxed execution of every
    candidate, the symbolic search channel) that a GPU Job also pays for by the minute.
    """

    PROXIES = {"facts": ("writes", 10, 20), "evolve": ("budget", 10, 20), "autonomy": ("cycles", 2, 4)}

    def __init__(self, store: ProfileStore, log=print):
        self.store, self.log = store, log

    def _extrapolate(self, step: Step, force: bool) -> dict[str, Workload] | None:
        import dataclasses

        if step.kind in ("gate", "compile"):
            return None
        if step.kind == "cac":
            if step.cac_cycles:
                return None
            from ..compounding import PRESETS

            field, x1, x2, x = "cac_cycles", 2, 4, PRESETS[step.preset].cycles
            lo, hi = (self.ensure(dataclasses.replace(step, cac_cycles=v), force) for v in (x1, x2))
            return {a: _affine(lo[a], hi[a], x1, x2, x, keep_wall=True) for a in lo}
        field, x1, x2 = self.PROXIES[step.bench]
        x = getattr(step, field)
        if x <= x2:
            return None
        lo, hi = (self.ensure(dataclasses.replace(step, **{field: v}), force) for v in (x1, x2))
        return {a: _affine(lo[a], hi[a], x1, x2, x) for a in lo}

    def ensure(self, step: Step, force: bool = False) -> dict[str, Workload]:
        if step.kind in ("listfn", "selfplay", "ttt", "census"):   # priced by formula (Estimator)
            return {}
        if step.kind == "selfteach":        # priced as the steps it runs
            for part in step.components():
                self.ensure(part, force)
            return {}
        return self._ensure(step, force)

    def _ensure(self, step: Step, force: bool = False) -> dict[str, Workload]:
        """Workload of one seed for every arm of the step, replaying only what the store lacks."""
        arms = [a for a, _ in step.units()]
        missing = force or any(self.store.get(step.profile_key(a)) is None for a in arms)
        if missing:
            extrapolated = self._extrapolate(step, force)
            if extrapolated is not None:
                for arm, w in extrapolated.items():
                    self.store.put(step.profile_key(arm), w)
                return extrapolated
            self.log(f"profiling {step.kind} {step.bench or step.corpus or step.grammar} ({', '.join(arms)})")
            got = {"bench": self._bench, "gate": self._gate, "cac": self._cac, "compile": self._compile}[step.kind](step)
            for arm, w in got.items():
                self.store.put(step.profile_key(arm), w)
        return {a: self.store.get(step.profile_key(a)) for a in arms}

    # -------------------------------------------------------------- benches
    def _bench(self, step: Step) -> dict[str, Workload]:
        from ..experiments.pretrained_stream import PretrainedScaleBench

        out = {}
        for arm, _ in step.units():
            w = Workload()

            def load(w=w, arm=arm):
                w.loads += 1
                # certified subject edits need room outside the protected keys' span (Qwen3-4B: 9,728 wide);
                # at 128 every edit is refused and its work would go uncounted. Only calls are counted, not time.
                return standin_cortex(intermediate_size=4096 if arm == "edit" else 128)

            with tempfile.TemporaryDirectory() as tmp:
                bench = PretrainedScaleBench(load, "standin", n_writes=step.writes,
                                             eval_every=max(1, step.writes // 10), out=tmp)
                run = {"facts": lambda: bench.facts(arm, 0), "evolve": lambda: bench.evolve(arm, 0, step.budget),
                       "autonomy": lambda: bench.autonomy(arm, 0, step.cycles, step.budget)}[step.bench]
                t0 = time.time()
                with BackboneCounter(w), CapableReader():
                    run()
                w.wall_seconds = round(time.time() - t0, 1)
            out[arm] = w
        return out

    # -------------------------------------------------------------- CAC
    def _gate(self, step: Step) -> dict[str, Workload]:
        from ..compounding import PRESETS
        from ..compounding.backends import ScriptedBackend
        from ..compounding.dsl import TaskGenerator
        from ..compounding.library import Library
        from ..compounding.sandbox import Executor
        from ..compounding.solver import Solver

        from ..compounding.presets import with_thinking

        cfg, w = PRESETS[step.preset], Workload()
        if step.thinking:       # the answer limit is recorded (max_tokens); the time model sets the length
            cfg = with_thinking(cfg)
        backend = CountingBackend(ScriptedBackend(0), w)
        solver = Solver(backend, Executor(), step.gate_k, cfg.max_tokens, cfg.temperature, reveal_reference=False)
        gen, empty = TaskGenerator(3), Library()
        for d in cfg.sealed_depths:   # as scripts/run/cac_gate.py: one batched call per depth
            tasks = gen.batch([d] * step.gate_tasks)
            backend.generate_batch([solver.prompt(t, empty) for t in tasks], step.gate_k, cfg.max_tokens, cfg.temperature)
        return {"gate": w}

    def _cac(self, step: Step) -> dict[str, Workload]:
        import dataclasses
        import json

        from ..compounding import CACRun
        from ..compounding.backends import ScriptedBackend
        from ..compounding.presets import configure

        cfg = configure(step.preset, grammar=step.grammar, all_leads=step.all_leads, cycles=step.cac_cycles or None,
                        open_ended=step.open_ended, thinking=step.thinking)
        cfg = dataclasses.replace(cfg, backend="scripted")   # same sizes; scripted completions
        out = {}
        with tempfile.TemporaryDirectory() as tmp:
            for arm in sorted((a for a, _ in step.units()), key=lambda a: a in ("matched", "frozen")):
                w = Workload()   # the estimator adds one model load per CAC/gate invocation
                backend = CountingBackend(ScriptedBackend(0), w)
                ref = Path(tmp) / "cac__s0.json"
                match_to = json.loads(ref.read_text()) if arm in ("matched", "frozen") else None
                random.seed(0)
                t0 = time.time()
                CACRun(cfg, arm, 0, tmp, backend=backend, match_to=match_to).run(log=lambda *a, **k: None)
                w.wall_seconds = round(time.time() - t0, 1)
                out[arm] = w
        return out


    # -------------------------------------------------------------- expert iteration
    HF_PROMPTS_PER_CALL = 2   # scripts/run/run_compile.py --prompts-per-call

    def _compile(self, step: Step) -> dict[str, Workload]:
        """One generation of expert iteration (scripts/run/run_compile.py), counted rather than run: the CPU replay
        and the corpus are built for real and timed (host work); the evaluation prompts and the training rows are
        the script's own, and their sizes give the GPU work. Sampling is HF generate, several prompts a call;
        training is LoRA with activation checkpointing (a recompute forward) plus the KL anchor's forward."""
        import math
        import statistics

        from ..compounding.backends import NullBackend
        from ..compounding.expert import (corpus_rows, covered, dream_traces, final_world, replay_record,
                                          traces_from_record)
        from ..compounding.library import Library
        from ..compounding.sandbox import Executor
        from ..compounding.solver import Solver

        w, chat = Workload(loads=1), 80            # the chat template adds about 80 characters to a prompt
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            record = replay_record(tmp, cycles=step.cycles, seed=step.seeds[0], arm=step.replay_arm or "reference")
            replayed = time.time() - t0
        t1 = time.time()
        solver = Solver(NullBackend(), Executor(), step.gate_k, 384, 0.8, primitives=True)
        traces = (traces_from_record if step.corpus == "experience" else dream_traces)(record, solver)
        rows = corpus_rows(traces, max(t.cycle for t in traces))
        tasks = final_world(record).batch([d for d in (step.depths or record["config"]["sealed_depths"])
                                           for _ in range(step.gate_tasks)])
        covered(tasks, record)
        own_replay = step.replay_arm or not step.base_from     # the dreams control reuses the experience replay
        w.wall_seconds = round((replayed if own_replay else 0.0) + time.time() - t1, 1)
        evals = 0 if step.no_eval else 1 if step.base_from else 2   # the control reuses the base's scores
        w.gen_calls = evals * math.ceil(len(tasks) / self.HF_PROMPTS_PER_CALL)
        w.gen_prompts = evals * len(tasks)
        w.gen_seqs = w.gen_prompts * step.gate_k
        w.prompt_chars = evals * sum(len(solver.prompt(t, Library())) + chat for t in tasks)
        w.max_tokens = 384
        row = statistics.mean(len(p) + len(y) + chat for p, y, _ in rows)
        w.train_calls = w.backward_calls = step.distil_steps
        w.train_tokens = round(step.distil_steps * 4 * row * 1.1)      # batch 4, padded to its longest row
        w.fwd_calls = 2 * step.distil_steps                             # checkpoint recompute + the KL anchor
        w.fwd_tokens = 2 * w.train_tokens
        return {step.corpus: w}


def _affine(lo: Workload, hi: Workload, x1: float, x2: float, x: float, keep_wall: bool = False) -> Workload:
    """f(x) = a + b·x through (x1, lo) and (x2, hi); loads and the token cap do not scale."""
    vals = {}
    for f, y1 in lo.to_dict().items():
        y2 = getattr(hi, f)
        if f in ("loads", "max_tokens"):
            vals[f] = y2
            continue
        b = (y2 - y1) / (x2 - x1)
        vals[f] = max(0, round(y2 + b * (x - x2), 1 if f == "wall_seconds" else None))
    if not keep_wall:
        vals["wall_seconds"] = 0.0
    return Workload(**vals)


__all__ = ["Replayer", "standin_cortex", "ByteTokenizer"]
