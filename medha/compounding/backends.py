"""Where completions come from. One interface, four providers:

    ScriptedBackend   deterministic stand-in for tests and smoke runs (no model; NOT evidence)
    NullBackend       never answers: a CAC run on it is the symbolic search alone (CPU replays, expert iteration)
    HFBackend         Hugging Face transformers on CUDA, Apple MPS or CPU (Mac or Colab)
    MLXBackend        mlx-lm on Apple Silicon: the fast path on a Mac
    VLLMBackend       vLLM on an NVIDIA GPU: the fast path on Colab / H100

Every call returns the completions and the token counts, because CAC's endpoint is cost in tokens.
"""

from __future__ import annotations

import os
import random
import re
import zlib
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    output_tokens: int
    forced: bool = False     # thinking mode: the reasoning hit max_tokens and was closed to ask for the answer


class LLMBackend:
    name = "base"

    def generate(self, prompt: str, n: int, max_tokens: int, temperature: float) -> list[Completion]:
        raise NotImplementedError

    def generate_batch(self, prompts: list[str], n: int, max_tokens: int, temperature: float) -> list[list[Completion]]:
        """Completions for several prompts, in order. Backends that can share a decode step across prompts
        (vLLM) override this; the default is the one-at-a-time loop, so results are unchanged elsewhere."""
        return [self.generate(p, n, max_tokens, temperature) for p in prompts]


class NullBackend(LLMBackend):
    """An LLM that never writes a usable solve(). A CAC run on it is the symbolic search and library alone:
    the 8 Dec Qwen3-4B run solved 1 of 519 tasks, and a run on this double reproduces it cycle for cycle on a
    CPU. scripts/run/run_compile.py uses such a replay as the source of verified programs (expert iteration)."""

    name = "null"

    def generate(self, prompt, n, max_tokens, temperature):
        return [Completion("", len(prompt) // 4, 50) for _ in range(n)]


def make_backend(kind: str, model: str | None = None, **kw) -> LLMBackend:
    if kind == "scripted":
        return ScriptedBackend(**kw)
    if kind == "null":
        return NullBackend()
    if kind in ("hf", "mlx", "vllm"):
        from ..cortex.pretrained.registry import open_model

        open_model(model)        # only openly licensed bases (Apache 2.0 / MIT), checked before weights load
    if kind == "hf":
        return HFBackend(model, **kw)
    if kind == "mlx":
        return MLXBackend(model, **kw)
    if kind == "vllm":
        return VLLMBackend(model, **kw)
    raise ValueError(f"unknown backend {kind!r}")


class HFBackend(LLMBackend):
    name = "hf"

    def __init__(self, model: str, device: str | None = None, dtype: str | None = None, thinking: bool = False,
                 adapter: str | None = None):
        """adapter: a LoRA adapter directory (an expert-iteration student, scripts/run/run_compile.py)."""
        import torch

        self.thinking = thinking
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ..utils import pick_device, pick_dtype

        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model)
        # where the weights go and at what precision (compute.memory): 16-bit on one GPU when it fits, else
        # spread over the GPUs, else NF4 (QLoRA) -- the same placement training, the judge and vLLM use
        from ..compute.memory import hf_load_kwargs, host, placement_for
        self.placement = placement_for(model) if dtype is None and self.device.startswith("cuda") else None
        kw = hf_load_kwargs(self.placement, host()[0])
        if "device_map" in kw:     # accelerate places the layers; inputs go to the first GPU
            self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
            self.device = "cuda:0"
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model, dtype=kw.get("dtype") or getattr(torch, dtype or pick_dtype(self.device))).to(self.device).eval()
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()

    @classmethod
    def from_model(cls, model, tok, thinking: bool = False) -> "HFBackend":
        """A backend over a model already in memory (e.g. a student being judged before it is saved)."""
        self = cls.__new__(cls)
        self.model, self.tok, self.thinking = model, tok, thinking
        self.device = next(model.parameters()).device
        self.placement = None
        return self

    # >1: that many prompts share one generate call, left-padded (decoding is memory-bound, so 2 prompts x n
    # samples cost about what 1 does). 1 keeps the one-prompt-at-a-time path. scripts/run/run_compile.py sets 2.
    prompts_per_call = 1

    def _text(self, prompt: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=self.thinking) \
            if self.tok.chat_template else prompt

    def generate_batch(self, prompts, n, max_tokens, temperature):
        k = max(1, int(getattr(self, "prompts_per_call", 1)))
        if k == 1:
            return super().generate_batch(prompts, n, max_tokens, temperature)
        out = []
        for i in range(0, len(prompts), k):
            out.extend(self._generate_many(prompts[i:i + k], n, max_tokens, temperature))
        return out

    def _generate_many(self, prompts, n, max_tokens, temperature):
        import torch

        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        side, self.tok.padding_side = self.tok.padding_side, "left"
        try:
            enc = self.tok([self._text(p) for p in prompts], return_tensors="pt", padding=True).to(self.device)
        finally:
            self.tok.padding_side = side
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                      top_p=0.95, max_new_tokens=max_tokens, num_return_sequences=n,
                                      pad_token_id=self.tok.pad_token_id)
        plen, lens = enc["input_ids"].shape[1], enc["attention_mask"].sum(1).tolist()
        return [[Completion(self.tok.decode(o[plen:], skip_special_tokens=True), int(lens[j]),
                            int((o[plen:] != self.tok.pad_token_id).sum())) for o in out[j * n:(j + 1) * n]]
                for j in range(len(prompts))]

    def generate(self, prompt, n, max_tokens, temperature):
        import torch

        text = self._text(prompt)
        enc = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                      top_p=0.95, max_new_tokens=max_tokens, num_return_sequences=n,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        plen = enc["input_ids"].shape[1]
        return [Completion(self.tok.decode(o[plen:], skip_special_tokens=True), plen,
                           int((o[plen:] != (self.tok.pad_token_id or -1)).sum())) for o in out]


class MLXBackend(LLMBackend):
    name = "mlx"

    def __init__(self, model: str, thinking: bool = False):
        from mlx_lm import load

        self.model, self.tok = load(model)
        self.thinking = thinking

    def generate(self, prompt, n, max_tokens, temperature):
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=self.thinking)
        plen = len(self.tok.encode(text))
        outs = []
        for _ in range(n):
            s = generate(self.model, self.tok, prompt=text, max_tokens=max_tokens,
                         sampler=make_sampler(temp=temperature, top_p=0.95))
            outs.append(Completion(s, plen, len(self.tok.encode(s))))
        return outs


def merge_adapter(model: str, adapter: str, out: str | None = None) -> str:
    """A LoRA adapter folded into a copy of its base: merged in fp32 on the CPU (a 4B model: ~16 GB of RAM, which
    Kaggle and Colab have; the GPU stays free for vLLM), saved in fp16 with the tokenizer and its chat template.
    The copy is deleted when the process exits. Returns its folder."""
    import atexit
    import gc
    import shutil
    import tempfile

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = out or tempfile.mkdtemp(prefix="medha-merged-")
    base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.half().save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(model).save_pretrained(out)
    del merged, base
    gc.collect()
    atexit.register(shutil.rmtree, out, True)
    return out


class VLLMBackend(LLMBackend):
    name = "vllm"

    def __init__(self, model: str, gpu_memory_utilization: float = 0.85, thinking: bool = False,
                 max_model_len: int | None = None, adapter: str | None = None, lora_slots: bool = False):
        """lora_slots: start with vLLM's LoRA enabled and no adapter, so `use_adapter` can switch students per
        request on one copy of the base (multi-LoRA serving: the judge of a multi-generation run).
        max_model_len: vLLM reserves KV cache for one sequence of the model's full context (Qwen3-4B: 40,960
        tokens, about 5.6 GiB) and refuses to start if it does not fit. On a 16 GB T4 about 3.5 GiB is left after
        the fp16 weights. CAC prompts with a full 64-entry library are about 3k tokens, so the context is fitted
        to the GPU (`fit_context`) between 4k and 16k unless given."""
        from vllm import LLM

        from ..compute.memory import placement_for

        # compute.memory: 16-bit when training and serving both fit, else NF4 for both -- an adapter is served on
        # the weights it was trained against (bitsandbytes NF4 here, never AWQ)
        self.placement = placement = placement_for(model, long_answers=thinking)
        weights = placement.weights if placement else "16bit"
        ctx, util, tp = self.fit_context(model, gpu_memory_utilization, long_answers=thinking, weights=weights)
        # An expert-iteration student (scripts/run/run_compile.py) is served with its adapter folded into a copy of
        # the base weights when that is possible and the host has the RAM for an fp32 merge: vLLM's LoRA kernels
        # are not shown to run on a T4 (vLLM 0.4 failed there with "no kernel image is available"; today's Triton
        # kernels may exceed Turing's 64 KB shared memory), and a merged model needs none. Otherwise (NF4
        # weights, which cannot take a merge without changing them, or too little RAM) vLLM's LoRA kernels serve
        # it; the selfteach-14b-canary rung checks that path on a T4 before any long run depends on it.
        # MEDHA_VLLM_LORA=1 forces the kernels.
        lora_kernels = lora_slots or (bool(adapter) and (os.environ.get("MEDHA_VLLM_LORA") == "1" or
                                                         (placement is not None and placement.serve_adapter == "lora")))
        served = merge_adapter(model, adapter) if adapter and not lora_kernels else model
        lora = {"enable_lora": True, "max_lora_rank": 64} if lora_kernels else {}
        quant = {"quantization": "bitsandbytes", "load_format": "bitsandbytes"} if weights == "nf4" else {}
        self.llm = LLM(model=served, gpu_memory_utilization=util, dtype=self.dtype(),
                       max_model_len=max_model_len or ctx, tensor_parallel_size=tp, **lora, **quant)
        self.thinking = thinking
        self.lora_request = None
        self.served = served
        self._lora_ids: dict[str, int] = {}
        if lora_kernels and adapter:
            self.use_adapter(adapter)

    def use_adapter(self, path: str | None) -> None:
        """Serve the next requests with this LoRA adapter (None: the base). Needs the LoRA kernels on
        (`lora_slots`, or an adapter served through them). Each adapter keeps one id, so vLLM caches it."""
        if path is None:
            self.lora_request = None
            return
        from vllm.lora.request import LoRARequest

        ids = self.__dict__.setdefault("_lora_ids", {})
        ids.setdefault(path, len(ids) + 1)
        self.lora_request = LoRARequest(f"student{ids[path]}", ids[path], path)

    @staticmethod
    def fit_context(model: str, utilisation: float = 0.85, cap: int = 16384,
                    floor: int = 4096, long_answers: bool = False, weights: str = "16bit") -> tuple[int, float, int]:
        """(max_model_len, gpu_memory_utilization, tensor_parallel_size) for the GPUs present, by the cost
        model's rules (compute.models): one GPU unless the model does not fit one or would leave room for
        less than a full context there (then two, if there are two: Kaggle gives two T4s); the roomier
        memory share for a big model on a small GPU; and 80% of the KV room, in steps of 1024, 4k to 16k.
        long_answers (thinking mode): both GPUs when there are two, for the KV pool (ModelSpec.vllm_tp)."""
        from ..compute.memory import as_served
        from ..compute.models import MODELS

        spec = next((m for m in MODELS.values() if m.hf_id == model), None)
        if spec is not None:
            spec = as_served(spec, weights)       # NF4 weights leave more of the GPU to the KV cache
        try:
            import torch

            total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            gpus = max(1, torch.cuda.device_count())
        except (ImportError, RuntimeError, AssertionError, AttributeError):
            return cap, utilisation, 1
        if spec is None:
            return cap, utilisation, 1
        tp = spec.vllm_tp(total_gb, gpus, cap, long_answers=long_answers)
        utilisation = max(utilisation, spec.vllm_utilisation(total_gb, cap, tp))
        tokens = int(spec.kv_capacity_tokens(total_gb, utilisation, tp) * 0.8) // 1024 * 1024
        return max(floor, min(cap, tokens)), utilisation, tp

    @staticmethod
    def dtype() -> str:
        """"auto" (the checkpoint's bf16) on GPUs with native bf16; "half" before Ampere. vLLM refuses a bf16
        model on a T4 ("bfloat16 is only supported on GPUs with compute capability of at least 8.0")."""
        from ..utils.device import cuda_native_bf16

        return "auto" if cuda_native_bf16() else "half"

    def _lora(self) -> dict:
        """The adapter request, only when an adapter is loaded (so engines and doubles without LoRA still work)."""
        req = getattr(self, "lora_request", None)
        return {"lora_request": req} if req is not None else {}

    ANSWER_TOKENS = 512      # thinking mode: tokens for the answer once a cut-off reasoning is closed

    def _params(self, n: int, max_tokens: int, temperature: float):
        """Qwen's settings for thinking mode are temperature 0.6, top-p 0.95, top-k 20 (greedy or unrestricted
        sampling there risks endless repetition, which spends the whole budget on nothing)."""
        from vllm import SamplingParams

        extra = {"top_k": 20} if self.thinking else {}
        return SamplingParams(n=n, max_tokens=max_tokens, temperature=temperature, top_p=0.95, **extra)

    def _chat(self, convs, n, max_tokens, temperature) -> list[list[Completion]]:
        outs = self.llm.chat(convs, self._params(n, max_tokens, temperature),
                             chat_template_kwargs={"enable_thinking": self.thinking}, **self._lora())
        done = [[Completion(o.text, len(out.prompt_token_ids), len(o.token_ids)) for o in out.outputs]
                for out in outs]
        if self.thinking and getattr(self, "force_answers", True):
            self._force_answers(convs, outs, done, temperature)
        return done

    def _force_answers(self, convs, outs, done, temperature) -> None:
        """Budget forcing (Muennighoff et al. 2025, s1): a completion whose reasoning hit max_tokens before </think>
        has no answer at all. Close the reasoning and let the model answer, with up to ANSWER_TOKENS more tokens;
        the prompt is the conversation, the reasoning so far and "</think>". The answer must still pass the hidden
        tests: this only stops a long derivation from counting as no answer. The 9 Dec calibration put most
        reasoning answers near the 4,096-token cap."""
        todo = [(i, j) for i, out in enumerate(outs) for j, o in enumerate(out.outputs)
                if getattr(o, "finish_reason", None) == "length" and "</think>" not in o.text]
        if not todo:
            return
        tok = self.llm.get_tokenizer()
        prompts = []
        for i, j in todo:
            head = tok.apply_chat_template(convs[i], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            prompts.append(head + outs[i].outputs[j].text.rstrip() + "\n</think>\n\n")
        more = self.llm.generate(prompts, self._params(1, self.ANSWER_TOKENS, temperature), **self._lora())
        for (i, j), m in zip(todo, more):
            c, o = done[i][j], m.outputs[0]
            done[i][j] = Completion(c.text.rstrip() + "\n</think>\n\n" + o.text, c.prompt_tokens,
                                    c.output_tokens + len(o.token_ids), forced=True)

    def generate(self, prompt, n, max_tokens, temperature):
        return self._chat([[{"role": "user", "content": prompt}]], n, max_tokens, temperature)[0]

    def generate_batch(self, prompts, n, max_tokens, temperature):
        """One vLLM call for all prompts: every decode step advances len(prompts) x n sequences instead of n,
        turning a weight-bandwidth-bound loop into a compute-bound one (the bulk of CAC's GPU time)."""
        if not prompts:
            return []
        return self._chat([[{"role": "user", "content": p}] for p in prompts], n, max_tokens, temperature)


class ScriptedBackend(LLMBackend):
    """A pipeline test double. It reads the hidden program from the prompt's `# reference:` hint (which only
    the smoke runner adds), writes a solution that calls library helpers where they match, and fails with a
    probability that grows with the number of steps it must write itself. Useful to test the machinery;
    it says nothing about whether real models compound."""

    name = "scripted"

    def __init__(self, seed: int = 0, step_success: float = 0.8):
        self.rng, self.p = random.Random(seed), step_success

    def generate(self, prompt, n, max_tokens, temperature):
        m = re.search(r"# reference: (.*)", prompt)
        if "Propose helper" in prompt:
            return [Completion(self._propose(prompt), len(prompt) // 4, 60)]
        if not m:
            return [Completion("def solve(xs):\n    return xs\n", len(prompt) // 4, 10) for _ in range(n)]
        steps = [s for s in m.group(1).split(" | ") if s]
        helpers = dict(re.findall(r"def (\w+)\(xs\):  # steps: (.*)", prompt))
        out = []
        for _ in range(n):
            calls, i = [], 0
            while i < len(steps):
                for name, hs in sorted(helpers.items(), key=lambda kv: -len(kv[1].split(" | "))):
                    hsteps = hs.split(" | ")
                    if steps[i:i + len(hsteps)] == hsteps:
                        calls.append(f"    xs = {name}(xs)")
                        i += len(hsteps)
                        break
                else:
                    calls.append(f"    xs = {steps[i]}")
                    i += 1
            own = sum(1 for c in calls if "(xs)" not in c)
            ok = self.rng.random() < self.p ** own
            body = "\n".join(calls) if ok else "    xs = xs[::-1]"
            code = f"def solve(xs):\n{body}\n    return xs\n"
            out.append(Completion(f"```python\n{code}```", len(prompt) // 4, len(code) // 4))
        return out

    def _propose(self, prompt):
        seqs = re.findall(r"# steps: (.*)", prompt)
        pairs: dict[str, int] = {}
        for s in seqs:
            st = s.split(" | ")
            for a, b in zip(st, st[1:]):
                pairs[f"{a} | {b}"] = pairs.get(f"{a} | {b}", 0) + 1
        best = sorted(pairs.items(), key=lambda kv: -kv[1])[:2]
        out = []
        for j, (pair, _) in enumerate(best):
            a, b = pair.split(" | ")
            name = f"h{zlib.crc32(pair.encode()) % 10**6}"
            out.append(f"```python\ndef {name}(xs):  # steps: {pair}\n    xs = {a}\n    xs = {b}\n    return xs\n```")
        return "\n".join(out)
