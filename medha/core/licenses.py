"""Base models Medha is planned to run on, with the reason for each choice (checked Nov 2026).

Only openly licensed bases are allowed: a licence that permits use, modification and redistribution,
commercial or not, anywhere (Apache 2.0 or MIT; checked Dec 2026: every Qwen3 dense model and Gemma 4 are
Apache 2.0). `open_model` is the gate every runner calls before it loads weights; a model that is not listed
here, with such a licence, is refused. Quantized conversions of a listed model (MLX, AWQ...) are listed as its
`aliases`: they carry the same licence.
"""

from __future__ import annotations

from dataclasses import dataclass


OPEN_LICENSES = ("apache-2.0", "mit")


@dataclass(frozen=True)
class BaseModel:
    model_id: str
    params: str
    role: str
    hardware: str
    why: str
    license: str = "apache-2.0"
    aliases: tuple[str, ...] = ()


BASES = {
    "gemma4-e4b": BaseModel(
        "google/gemma-4-E4B", "4.5B effective (8B with embeddings)", "primary",
        "M2 Max 32 GB (bf16) or one H100",
        "Apache 2.0, built for phones and laptops, 140+ languages; Gemma 4 leads open models on Indic "
        "knowledge and pragmatics benchmarks; efficient tokenizer for Indian scripts."),
    "gemma4-e2b": BaseModel(
        "google/gemma-4-E2B", "2.3B effective (5.1B with embeddings)", "fast iteration",
        "M2 Max 32 GB", "Same family and tokenizer as the primary base, half the compute."),
    "qwen3-1.7b": BaseModel(
        "Qwen/Qwen3-1.7B", "1.7B", "fallback / simplest retrofit",
        "M2 Max 32 GB", "Plain decoder architecture, easiest to add a memory layer; weaker on Indic.",
        aliases=("mlx-community/Qwen3-1.7B-4bit",)),
    "qwen3-0.6b": BaseModel(
        "Qwen/Qwen3-0.6B", "0.6B", "CPU smoke runs", "any CPU", "Small enough for GitHub's CPU runners."),
    "qwen3-4b": BaseModel(
        "Qwen/Qwen3-4B", "4B", "4B-class baseline", "one T4 in fp16 (Kaggle), L4, M2 Max",
        "Runs cleanly in fp16 on free T4s, unlike Gemma; the model of the first GPU results.",
        aliases=("mlx-community/Qwen3-4B-4bit", "Qwen/Qwen3-4B-AWQ")),
    "qwen3-8b": BaseModel(
        "Qwen/Qwen3-8B", "8.2B", "scale-up", "24 GB+ in bf16 (L4, A6000), or 2x T4 split",
        "Same family as the 4B baseline, so a change in results is scale, not architecture.",
        aliases=("Qwen/Qwen3-8B-AWQ",)),
    "qwen3-14b": BaseModel(
        "Qwen/Qwen3-14B", "14.8B", "scale-up", "40 GB+ in bf16 (A6000, A100); 4-bit AWQ on 2x T4",
        "Same family, one step up.", aliases=("Qwen/Qwen3-14B-AWQ",)),
    "qwen3-32b": BaseModel(
        "Qwen/Qwen3-32B", "32.8B", "flagship (Qwen)", "80 GB+ in bf16 (A100 80GB, RTX PRO 6000)",
        "Largest dense Qwen3; Apache 2.0 like the rest of the dense family.", aliases=("Qwen/Qwen3-32B-AWQ",)),
    "gemma4-12b": BaseModel(
        "google/gemma-4-12B", "12B (exact repo id to confirm)", "scale-up", "1-2 H100", "Next step once the mechanism holds at 4B."),
    "gemma4-31b": BaseModel(
        "google/gemma-4-31B", "31B", "flagship", "4-8 H100",
        "Strongest open model on IndicQuest v2 and VakyArth (Indic) at its size."),
}


def open_model(name: str) -> BaseModel:
    """The registered base for a key ("qwen3-4b"), a Hugging Face id ("Qwen/Qwen3-4B") or a listed conversion,
    if its licence lets Medha be used everywhere. Anything else raises ValueError, before weights load."""
    for key, base in BASES.items():
        if name in (key, base.model_id, *base.aliases):
            if base.license.lower() not in OPEN_LICENSES:
                raise ValueError(f"{name}: licence {base.license} is not one of {', '.join(OPEN_LICENSES)}")
            return base
    raise ValueError(f"{name} is not a registered open base model; add it to medha/cortex/pretrained/registry.py "
                     f"with its licence (allowed: {', '.join(OPEN_LICENSES)}) after checking the licence itself")
