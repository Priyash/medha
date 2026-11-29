"""Reading from a cortex: decoding, evaluation and answer confidence.

    decoding.py   Decoder: greedy/sampled generation, exact-match evaluation, per-answer confidence
"""

from .decoding import Decoder

__all__ = ["Decoder"]
