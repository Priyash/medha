"""Medha's five-layer architecture, plus cross-cutting governance.

    1  Foundation Intelligence          pretrained LLM, reasoning, planning, tools        (frozen initially)
    2  Memory and Knowledge             CPS, CSE, grounded facts, provenance, forgetting
    3  Self-Evolution Intelligence      discovery, curiosity, verification, curriculum
    4  Capability Compounding           CAC, CAC-R, abstraction, composition, reach
    5  Autonomous Capability Growth     CEI-LCG compile, new generations, cross-generation evaluation
    G  Governance and Evaluation        independent verifiers, sealed benchmarks, rollback, compute accounting

Each layer only depends on the layers below it and on governance; governance depends on nothing above it
and can veto any layer. `registry` maps every module to its layer and evidence status; `system` wires
them into one MedhaSystem.
"""

from .registry import LAYERS, Component, Layer, describe, layer_of
from .system import MedhaSystem

__all__ = ["LAYERS", "Layer", "Component", "describe", "layer_of", "MedhaSystem"]
