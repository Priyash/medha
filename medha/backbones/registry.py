"""Base models Medha is planned to run on, with the reason for each choice (checked Nov 2026)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaseModel:
    model_id: str
    params: str
    role: str
    hardware: str
    why: str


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
        "M2 Max 32 GB", "Plain decoder architecture, easiest to add a memory layer; weaker on Indic."),
    "gemma4-12b": BaseModel(
        "google/gemma-4-12B", "12B (exact repo id to confirm)", "scale-up", "1-2 H100", "Next step once the mechanism holds at 4B."),
    "gemma4-31b": BaseModel(
        "google/gemma-4-31B", "31B", "flagship", "4-8 H100",
        "Strongest open model on IndicQuest v2 and VakyArth (Indic) at its size."),
}
