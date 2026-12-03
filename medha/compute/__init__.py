"""What a validation run costs on rented GPUs, and the plan the GPU job executes.

    plan.py      the rungs as data (also what the HF Job runs)
    profile.py   counted work (forward/backward passes, LLM generate calls)
    replay.py    measure that work on stand-ins, no GPU needed
    timing.py    counted work -> seconds on a GPU, three scenarios
    hardware.py  HF Jobs flavors and prices;  models.py  base model sizes
    estimate.py  seconds -> dollars, memory-fit check, job timeout from a budget
"""

from .estimate import Calibration, Estimate, Estimator
from .hardware import FLAVORS, OTHER, Flavor, flavor
from .models import MODELS, ModelSpec, model
from .plan import RUNGS, Rung, Step, rung
from .profile import ProfileStore, Workload
from .timing import SCENARIOS, TimeModel

__all__ = ["Calibration", "Estimate", "Estimator", "FLAVORS", "OTHER", "Flavor", "flavor", "MODELS", "ModelSpec", "model",
           "RUNGS", "Rung", "Step", "rung", "ProfileStore", "Workload", "SCENARIOS", "TimeModel"]
