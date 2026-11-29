"""Which earlier memories to rehearse while writing a new one.

    base.py            ReplayPolicy: the interface
    none.py            NoReplay
    uniform.py         RandomReplay: uniform over earlier memories
    weakest_first.py   WeakestFirstReplay: the ones the model is least sure of
"""

from .base import ReplayPolicy
from .none import NoReplay
from .uniform import RandomReplay
from .weakest_first import WeakestFirstReplay

__all__ = ["ReplayPolicy", "NoReplay", "RandomReplay", "WeakestFirstReplay"]
