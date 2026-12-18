"""GRPO on an Apple-silicon Mac: an MLX sampler and an MLX trainer over ONE (optionally 4-bit) model (18 Dec).

The PyTorch path (core.rl.GRPOTrainer + a vLLM rollout server) needs CUDA. On a Mac the same experiment runs here, with the
same interfaces, so a run script switches between them with one flag (scripts/run/run_rlscience.py --backend mlx|torch):

    MLXBackend       an LLMBackend (generate / generate_batch with n, max_tokens, temperature) over an mlx-lm model; the
                     chat template is applied exactly as rollout_server.ServerBackend._text applies it (no thinking), so
                     the text the policy continued is the text the trainer scores. Optional 4-bit weights, optional LoRA.
    MLXGRPOTrainer   core.rl.GRPOTrainer's interface and maths: step(groups) -> rl.StepReport, advantage "grpo" |
                     "entropic" (rl.py's own functions), LoRA on the attention projections (mlx-lm's LoRA layers), KL to
                     the base by the k3 estimator with the reference = the same model with its adapters switched off (no
                     second copy of the weights), one on-policy step per batch, the non-finite guard, save/load adapter.

On-policy: `MLXBackend.from_model(trainer.model, tok)` samples from the very object the trainer updates (the quantized
weights plus the live LoRA), so the importance ratio is 1, as in rl.GRPOTrainer, and no adapter has to be shipped between
processes. Adapters are saved in mlx-lm's format (adapters.safetensors + adapter_config.json), which `mlx_lm.load(...,
adapter_path=...)`, `mlx_lm.server --adapter-path` and this module all read.

mlx / mlx-lm are imported lazily: the rest of the repository (and its tests) never needs them.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

from .backends import Completion, LLMBackend
from .rl import ADVANTAGES, ATTENTION_TARGETS, StepReport


def mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
        return True
    except ImportError:
        return False


def _ids(tok, text: str) -> list[int]:
    """Token ids without special tokens: the chat template already wrote them (same rule as rl.GRPOTrainer._encode)."""
    return list(tok.encode(text, add_special_tokens=False))


def _eos_ids(tok) -> set[int]:
    ids = set(getattr(tok, "eos_token_ids", None) or [])
    if getattr(tok, "eos_token_id", None) is not None:
        ids.add(int(tok.eos_token_id))
    return ids


def _lora_modules(model):
    from mlx_lm.tuner.lora import LoRALinear
    return [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]


@contextmanager
def adapters_off(model):
    """The base model: every LoRA layer's scale set to 0 (y = W x + 0 * B A x is exactly W x), restored on exit.
    The scale is a Python float read when the layer is called, so a graph built inside this block is the base's."""
    mods = _lora_modules(model)
    saved = [m.scale for m in mods]
    try:
        for m in mods:
            m.scale = 0.0
        yield model
    finally:
        for m, s in zip(mods, saved):
            m.scale = s


def attention_keys(model) -> list[str]:
    """The attention projections of one transformer block, by this model's own module names (rl.lora_targets for MLX):
    ["self_attn.q_proj", ...], or the fused qkv_proj of Phi-3/4."""
    names = [n for n, _ in model.layers[0].named_modules()]
    for targets in ATTENTION_TARGETS:
        keys = [n for n in names if n.rsplit(".", 1)[-1] in targets]
        if {k.rsplit(".", 1)[-1] for k in keys} == set(targets):
            return sorted(keys)
    raise ValueError(f"no known attention projections among {names[:20]}...")


def _body_and_head(model):
    """(body, head) when the model is the usual decoder + output layer, so the head runs only on the answer positions
    (rl.logits_at's reason: full-vocabulary logits at every position cost 151,936 x 4 bytes a token on Qwen3); None for
    models that transform logits after the head (soft-capping) or have another shape: they take the plain path."""
    args = getattr(model, "args", None)
    body = getattr(model, "model", None)
    if body is None or args is None or getattr(args, "final_logit_softcapping", None):
        return None
    if getattr(args, "tie_word_embeddings", False) and hasattr(getattr(body, "embed_tokens", None), "as_linear"):
        return body, body.embed_tokens.as_linear
    if hasattr(model, "lm_head"):
        return body, model.lm_head
    return None


# ------------------------------------------------------------------ sampling

class MLXBackend(LLMBackend):
    name = "mlx"

    def __init__(self, model: str, adapter: str | None = None, quantize_bits: int | None = None,
                 max_batch: int = 16, top_p: float = 1.0, seed: int = 0, thinking: bool = False,
                 check_license: bool = True):
        """model: an mlx-lm model folder or Hub id (mlx-community/Qwen3-1.7B-4bit is already 4-bit). quantize_bits: quantize
        a 16-bit checkpoint after loading (4: QLoRA-style; ignored when the checkpoint is already quantized). max_batch:
        sequences decoded together (the KV cache of a 1.7B model is ~114 KB a token, so 16 x 800 tokens is ~1.5 GB).
        top_p 1.0 (no truncation): RL needs samples from the policy itself; pass@k studies often use 0.95."""
        if check_license and not os.path.isdir(model):
            from .licenses import open_model
            open_model(model)                     # only openly licensed bases, checked before weights load
        from mlx_lm import load

        m, tok = load(model)
        if quantize_bits and not _is_quantized(m):
            import mlx.nn as nn
            nn.quantize(m, group_size=64, bits=int(quantize_bits))
        self._setup(m, tok, max_batch, top_p, seed, thinking)
        self.source = model
        if adapter:
            self.load_adapter(adapter)

    @classmethod
    def from_model(cls, model, tok, max_batch: int = 16, top_p: float = 1.0, seed: int = 0,
                   thinking: bool = False) -> "MLXBackend":
        """A backend over a model already in memory: the trainer's own (on-policy sampling) or a test's tiny model."""
        self = cls.__new__(cls)
        self._setup(model, tok, max_batch, top_p, seed, thinking)
        self.source = "<in-memory>"
        return self

    def _setup(self, model, tok, max_batch, top_p, seed, thinking):
        import mlx.core as mx

        self.model, self.tok, self.max_batch, self.top_p, self.thinking = model, tok, max(1, int(max_batch)), top_p, thinking
        self.adapter: str | None = None
        mx.random.seed(seed)
        model.eval()

    # the same function ServerBackend uses: one rule for the chat template across every sampler
    def _text(self, prompt: str) -> str:
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=self.thinking)
        return prompt

    def load_adapter(self, path: str | None) -> None:
        """Serve with this mlx-lm adapter from now on (None: the bare base). A previous adapter is removed first."""
        from mlx_lm.tuner.utils import load_adapters, remove_lora_layers

        if _lora_modules(self.model):
            remove_lora_layers(self.model)
        if path:
            load_adapters(self.model, str(path))
        self.adapter = str(path) if path else None
        self.model.eval()

    def generate(self, prompt, n, max_tokens, temperature):
        ids = _ids(self.tok, self._text(prompt))
        out: list[Completion] = []
        for i in range(0, n, self.max_batch):
            b = min(self.max_batch, n - i)
            for toks in self._sample(ids, b, max_tokens, temperature):
                out.append(Completion(self.tok.decode(toks, skip_special_tokens=True), len(ids), len(toks)))
        return out

    def _sample(self, ids: list[int], b: int, max_tokens: int, temperature: float) -> list[list[int]]:
        """b continuations of one prompt, decoded together (the prompt repeated b times: no padding, one KV cache)."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=float(temperature), top_p=float(self.top_p) if self.top_p < 1.0 else 0.0)
        eos = _eos_ids(self.tok)
        eos_arr = mx.array(sorted(eos)) if eos else None
        cache = make_prompt_cache(self.model)
        x = mx.array([ids] * b)
        logits = self.model(x, cache=cache)[:, -1, :]
        done = mx.zeros((b,), dtype=mx.bool_)
        steps = []
        for _ in range(max(0, int(max_tokens))):
            logprobs = logits.astype(mx.float32)
            logprobs = logprobs - mx.logsumexp(logprobs, axis=-1, keepdims=True)
            tok = sampler(logprobs).reshape(b)
            steps.append(tok)
            if eos_arr is not None:
                done = mx.logical_or(done, (tok[:, None] == eos_arr[None, :]).any(axis=-1))
            mx.eval(tok, done)
            if bool(done.all()):
                break
            logits = self.model(tok[:, None], cache=cache)[:, -1, :]
        if not steps:
            return [[] for _ in range(b)]
        grid = mx.stack(steps, axis=1).tolist()
        out = []
        for row in grid:
            cut = next((j for j, t in enumerate(row) if t in eos), len(row))
            out.append(row[:cut])
        del cache
        return out


def _is_quantized(model) -> bool:
    import mlx.nn as nn
    return any(isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules())


# ------------------------------------------------------------------ training

class MLXGRPOTrainer:
    def __init__(self, model, tok, lr: float = 1e-5, beta: float = 0.04, lora: dict | None = None,
                 checkpointing: bool = False, clip: float | None = 1.0, micro: int = 4, max_len: int = 2048,
                 epochs: int = 1, advantage: str = "grpo", betas: tuple[float, float] = (0.9, 0.999),
                 weight_decay: float = 0.01):
        """The same arguments as rl.GRPOTrainer. lora: {"r", "lora_alpha", "target_modules" (attention keys; default this
        model's), "num_layers" (blocks adapted from the top; default all), "lora_dropout"}; PEFT's alpha/r is mlx-lm's
        `scale`. An mlx-lm model that already carries LoRA layers (an adapter being continued) is trained as it is."""
        if advantage not in ADVANTAGES:
            raise ValueError(f"advantage must be one of {sorted(ADVANTAGES)}")
        if epochs != 1:
            raise ValueError("epochs > 1 reuses stale rollouts and needs the importance ratio; not implemented")
        import mlx.optimizers as optim
        from mlx_lm.tuner.utils import linear_to_lora_layers

        self.advantage = ADVANTAGES[advantage]
        self.advantage_name = advantage
        self.tok, self.beta, self.clip, self.micro, self.max_len = tok, beta, clip, max(1, micro), max_len
        self.model = model
        model.freeze()
        lora = dict(lora or {})
        r = int(lora.get("r", 16))
        self.lora_config = {
            "rank": r,
            "scale": float(lora.get("lora_alpha", 2 * r)) / r,
            "dropout": float(lora.get("lora_dropout", 0.0)),
            "keys": list(lora.get("target_modules") or attention_keys(model)),
        }
        self.num_layers = int(lora.get("num_layers") or len(model.layers))
        if not _lora_modules(model):
            linear_to_lora_layers(model, self.num_layers, self.lora_config)
        else:                                       # continue an adapter: only its LoRA leaves train, its shape is kept
            mods = _lora_modules(model)
            live = {id(m) for m in mods}
            for m in mods:
                m.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            self.lora_config.update(rank=int(mods[0].lora_a.shape[1]), scale=float(mods[0].scale),
                                    keys=sorted({n for n, m in model.layers[-1].named_modules() if id(m) in live}
                                                or self.lora_config["keys"]))
            self.num_layers = sum(1 for layer in model.layers if any(id(m) in live for _, m in layer.named_modules()))
        if checkpointing:
            from mlx_lm.tuner.trainer import grad_checkpoint
            grad_checkpoint(model.layers[0])
        self.opt = optim.AdamW(learning_rate=lr, betas=list(betas), weight_decay=weight_decay)
        self.steps = 0
        self._split = _body_and_head(model)
        model.eval()

    # -- encoding and log-probabilities
    def _encode(self, prompt: str, answer: str) -> tuple[list[int], int]:
        p = _ids(self.tok, prompt)
        eos = getattr(self.tok, "eos_token_id", None)
        a = _ids(self.tok, answer) + ([int(eos)] if eos is not None else [])
        ids = (p + a)[: self.max_len]
        return ids, min(len(p), len(ids))

    def _batch(self, ids, starts):
        """Right-padded inputs and, flat, the positions whose next token is an answer token, and those targets."""
        import mlx.core as mx

        n = max(len(x) for x in ids)
        pad = getattr(self.tok, "pad_token_id", None)
        pad = 0 if pad is None else int(pad)
        grid = [x + [pad] * (n - len(x)) for x in ids]
        pos, tgt, counts = [], [], []
        for i, (x, s) in enumerate(zip(ids, starts)):
            lo, hi = max(s - 1, 0), len(x) - 1
            pos += [i * (n - 1) + j for j in range(lo, hi)]
            tgt += [x[j + 1] for j in range(lo, hi)]
            counts.append(max(0, hi - lo))
        return mx.array(grid), mx.array(pos), mx.array(tgt), counts

    def _logps(self, model, inputs, pos, tgt):
        """log pi(target) at the selected positions [N] and the policy's summed entropy there (no gradient)."""
        import mlx.core as mx

        if self._split is not None:
            body, head = self._split
            h = body(inputs)[:, :-1, :]
            h = h.reshape(-1, h.shape[-1])
            logits = head(mx.take(h, pos, axis=0)).astype(mx.float32)
        else:
            full = model(inputs)[:, :-1, :]
            logits = mx.take(full.reshape(-1, full.shape[-1]), pos, axis=0).astype(mx.float32)
        logsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = mx.take_along_axis(logsm, tgt[:, None], axis=-1).squeeze(-1)
        ent = mx.stop_gradient(-(mx.exp(logsm) * logsm).sum())
        return logp, ent

    def token_logps(self, prompt: str, answer: str, base: bool = False) -> list[float]:
        """Per-token log-probabilities of one answer (evaluation and tests), by the policy or (base=True) the reference."""
        import mlx.core as mx

        ids, s = self._encode(prompt, answer)
        inputs, pos, tgt, _ = self._batch([ids], [s])
        if base:
            with adapters_off(self.model):
                lp, _ = self._logps(self.model, inputs, pos, tgt)
                mx.eval(lp)
        else:
            lp, _ = self._logps(self.model, inputs, pos, tgt)
            mx.eval(lp)
        return lp.tolist()

    # -- the update
    def step(self, groups: list[tuple[str, list[str], list[float]]]) -> StepReport:
        """One update from fresh rollouts: groups of (prompt, answers, rewards). The prompt is the chat-templated text the
        sampler continued (MLXBackend._text), as rl.GRPOTrainer expects."""
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.optimizers import clip_grad_norm
        from mlx.utils import tree_flatten, tree_map

        rows, skipped, rewards = [], 0, []
        for prompt, answers, rs in groups:
            rewards += [x for x in rs if x > -math.inf]
            adv = self.advantage(rs)
            if adv is None:
                skipped += 1
                continue
            rows += [(prompt, a, x) for a, x in zip(answers, adv)]
        reward_mean = sum(rewards) / max(1, len(rewards))
        if not rows:
            return StepReport(0.0, 0.0, 0.0, 0, skipped, 0, reward_mean)
        encoded = [self._encode(p, a) for p, a, _ in rows]
        total_tokens = sum(len(ids) - s for ids, s in encoded) or 1
        beta, model = self.beta, self.model

        def loss_fn(m, inputs, pos, tgt, adv, ref):
            logp, ent = self._logps(m, inputs, pos, tgt)
            pg = -(adv * logp).sum() / total_tokens
            d = ref - logp
            kl = (mx.exp(d) - d - 1).sum() / total_tokens          # k3: unbiased, non-negative
            return pg + beta * kl, pg, kl, ent

        value_and_grad = nn.value_and_grad(model, loss_fn)
        model.train()
        grads = None
        pg_sum = kl_sum = ent_sum = 0.0
        ent_n = 0
        for i in range(0, len(rows), self.micro):
            chunk, enc = rows[i:i + self.micro], encoded[i:i + self.micro]
            inputs, pos, tgt, counts = self._batch([e[0] for e in enc], [e[1] for e in enc])
            with adapters_off(model):                                 # the reference: adapters off, no gradient
                ref, _ = self._logps(model, inputs, pos, tgt)
                ref = mx.stop_gradient(ref)
                mx.eval(ref)
            adv = mx.array([float(a) for (_, _, a), c in zip(chunk, counts) for _ in range(c)])
            (_, pg, kl, ent), g = value_and_grad(model, inputs, pos, tgt, adv, ref)
            grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
            mx.eval(grads, pg, kl, ent)
            pg_sum += float(pg)
            kl_sum += float(kl)
            ent_sum += float(ent)
            ent_n += int(tgt.size)
        # one inf gradient through the optimiser makes every adapter weight NaN: check the norm and the loss, skip the step
        if self.clip:
            grads, norm = clip_grad_norm(grads, self.clip)
        else:
            norm = mx.sqrt(sum((v.astype(mx.float32) ** 2).sum() for _, v in tree_flatten(grads)))
        norm = float(norm)
        nonfinite = not (math.isfinite(norm) and math.isfinite(pg_sum) and math.isfinite(kl_sum))
        if not nonfinite:
            self.opt.update(model, grads)
            mx.eval(model.parameters(), self.opt.state)
        model.eval()
        self.steps += 1
        return StepReport(pg_sum + beta * kl_sum, pg_sum, kl_sum, len(groups) - skipped, skipped, total_tokens,
                          reward_mean, ent_sum / max(1, ent_n), norm, nonfinite)

    # -- adapters
    def save_adapter(self, path) -> str:
        """adapters.safetensors + adapter_config.json in mlx-lm's format (mlx_lm.load(adapter_path=...) reads it)."""
        import mlx.core as mx
        from mlx.utils import tree_flatten

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(self.model.trainable_parameters()))
        mx.save_safetensors(str(path / "adapters.safetensors"), weights)
        (path / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora", "num_layers": self.num_layers, "lora_parameters": self.lora_config,
            "trainer": "medha.core.mlx_backend.MLXGRPOTrainer", "advantage": self.advantage_name, "steps": self.steps,
        }, indent=1))
        return str(path)

    def load_adapter(self, path) -> None:
        """Adapter weights saved by save_adapter into this trainer's LoRA layers (same rank, keys and layers)."""
        import mlx.core as mx

        weights = mx.load(str(Path(path) / "adapters.safetensors"))
        self.model.load_weights(list(weights.items()), strict=False)
        mx.eval(self.model.parameters())

    # PEFT-style name, so code written for rl.GRPOTrainer (trainer.model.save_pretrained) has one call for both
    def save_pretrained(self, path) -> str:
        return self.save_adapter(path)


# ------------------------------------------------------------------ a tiny random model (tests, smoke runs; no download)

def tiny_model(seed: int = 0, hidden: int = 32, layers: int = 2):
    """A randomly initialised 2-layer Llama over a 260-symbol character tokenizer (the MLX twin of tests/test_selfplay's
    `tiny` fixture): a few hundred KB, for tests and pipeline smoke runs only. Returns (model, TokenizerWrapper)."""
    import mlx.core as mx
    import tokenizers
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from transformers import PreTrainedTokenizerFast

    vocab = {chr(i) if 32 <= i < 127 else f"<0x{i:02X}>": i for i in range(256)}
    vocab.update({"<pad>": 256, "<eos>": 257, "<unk>": 258})
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    t.decoder = tokenizers.decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.chat_template = ("{% for m in messages %}{{ m['content'] }}{% endfor %}"
                          "{% if add_generation_prompt %}\n>>{% endif %}")
    mx.random.seed(seed)
    model = Model(ModelArgs(model_type="llama", hidden_size=hidden, num_hidden_layers=layers, intermediate_size=2 * hidden,
                            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=260,
                            tie_word_embeddings=False))
    mx.eval(model.parameters())
    return model, TokenizerWrapper(fast)


__all__ = ["MLXBackend", "MLXGRPOTrainer", "adapters_off", "attention_keys", "mlx_available", "tiny_model"]
