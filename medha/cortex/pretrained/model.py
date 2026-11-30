"""A pretrained Hugging Face model (Gemma 4, Qwen3, Llama, ...) as Medha's cortex.

The base model stays frozen. One sparse memory layer is retrofitted after a middle decoder layer
(as in "retrofitted memory layers", arXiv 2604.05248) and is the only place sleep writes go.
Its values start at zero, so before any training the retrofitted model computes exactly what the
base model computes.

Two consequences keep this practical at billions of parameters:
  - teacher copies share the frozen base (only the small memory layer is copied), and
  - snapshots for rollback store only the memory layer.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from ..backbone import Backbone
from ..layers import ActiveSet
from ..memory.sparse_memory import SparseMemoryLayer
from .tokenizer import HFTokenizer


@dataclass
class PretrainedConfig:
    model_id: str = ""
    mem_slots: int = 16384
    mem_topk: int = 16
    mem_layer: float = 0.5   # < 1: fraction of the depth; >= 1: layer index
    max_len: int = 512
    dtype: str = "bfloat16"
    d_model: int = 0         # filled in from the base model

    def to_dict(self) -> dict:
        return asdict(self)


class _Route:
    """Shared by a model and its frozen copies: tells the hook on the shared base which memory to use."""

    def __init__(self):
        self.memory: SparseMemoryLayer | None = None

    def __call__(self, module, inputs, output):
        mem = self.memory
        if mem is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden + mem(hidden.float()).to(hidden.dtype)
        return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden


def decoder_layers(lm: nn.Module) -> nn.ModuleList:
    """The longest ModuleList called `layers`: the decoder stack in every common architecture."""
    found = [m for name, m in lm.named_modules() if isinstance(m, nn.ModuleList) and name.split(".")[-1] == "layers"]
    if not found:
        raise ValueError("could not find the decoder layers of this model")
    return max(found, key=len)


class PretrainedCortex(Backbone):
    def __init__(self, lm: nn.Module, tokenizer, cfg: PretrainedConfig):
        super().__init__()
        self.lm, self.tokenizer = lm, tokenizer
        hidden = lm.config.get_text_config().hidden_size
        cfg.d_model = hidden
        self.cfg = cfg
        self.active = ActiveSet()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        layers = decoder_layers(lm)
        index = int(cfg.mem_layer * len(layers)) if cfg.mem_layer < 1 else int(cfg.mem_layer)
        self.mem_index = min(max(index, 0), len(layers) - 1)
        device = next(lm.parameters()).device
        self.mem = SparseMemoryLayer(hidden, cfg.mem_slots, cfg.mem_topk, "mem", self.active, value_std=0.0).to(device)
        self._route = _Route()
        self._hook = layers[self.mem_index].register_forward_hook(self._route)

    # ----------------------------------------------------------------- construction
    @classmethod
    def from_pretrained(cls, model_id: str, device: str = "cpu", **cfg) -> "PretrainedCortex":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = PretrainedConfig(model_id=model_id, **cfg)
        dtype = getattr(torch, config.dtype)
        try:
            lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except (ValueError, KeyError):  # multimodal checkpoints (Gemma 4) register under another auto class
            from transformers import AutoModelForImageTextToText

            lm = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
        tok = HFTokenizer(AutoTokenizer.from_pretrained(model_id))
        return cls(lm.to(device).eval(), tok, config)

    # ----------------------------------------------------------------- structure
    @property
    def memory(self) -> SparseMemoryLayer:
        return self.mem

    def linears(self):
        return []  # LoRA targets need AdaptiveLinear layers; on a pretrained base, write into memory slots

    @property
    def device(self):
        return self.mem.values.device

    def base_params(self) -> int:
        return sum(p.numel() for p in self.lm.parameters())

    # ----------------------------------------------------------------- compute
    def forward(self, idx, width: float = 1.0, think_steps: int = 1):
        self._route.memory = self.mem
        try:
            return self.lm(input_ids=idx, use_cache=False).logits.float()
        finally:
            self._route.memory = None

    # ----------------------------------------------------------------- copies and versions
    def frozen_copy(self) -> "PretrainedCortex":
        shared = {id(self.lm): self.lm, id(self._route): self._route, id(self._hook): self._hook,
                  id(self.tokenizer): self.tokenizer}
        twin = copy.deepcopy(self, shared)
        twin.mem.requires_grad_(False)
        return twin.eval()

    def mutable_state(self) -> dict:
        return {f"mem.{k}": v for k, v in self.mem.state_dict().items()}

    def load_mutable_state(self, state: dict) -> None:
        self.mem.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mem.")})

    def train(self, mode: bool = True):
        super().train(mode)
        self.lm.eval()  # the frozen base never uses dropout
        return self

    # ----------------------------------------------------------------- persistence
    def save(self, path: str | Path, **extra):
        """Saves only the memory layer; the base is re-downloaded from `model_id`."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backbone": "pretrained", "model": self.mutable_state(), "config": self.cfg.to_dict(), **extra}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu"):
        ck = torch.load(path, map_location=device, weights_only=True)  # never unpickle code
        cfg = {k: v for k, v in ck["config"].items() if k not in ("model_id", "d_model")}
        model = cls.from_pretrained(ck["config"]["model_id"], device=device, **cfg)
        model.load_mutable_state(ck["model"])
        return model.eval(), ck
