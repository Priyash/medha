"""Experiments that test Medha against other ways of learning continually.

    fact_stream.py   write N new facts one at a time; measure retention, plasticity and damage
    methods.py       the methods compared (named WriteConfig presets)
"""

from .fact_stream import FactStreamExperiment, StreamResult
from .methods import METHODS, method_config

__all__ = ["FactStreamExperiment", "StreamResult", "METHODS", "method_config"]
