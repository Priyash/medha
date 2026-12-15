"""What a GPU run costs and where it fits, and the plan the GPU job executes.

    plan.py      the rungs as data (what the Kaggle / Colab / HF job runs)
    studies.py   the live rungs, in order, with what each result decides (docs/RUNS.md)
    workload.py  counted work (LLM calls, tokens, training passes), built by formula per step
    timing.py    counted work -> seconds on a GPU, three scenarios
    hardware.py  GPU flavors and prices;  models.py  base model sizes;  memory.py  where the weights go
    estimate.py  seconds -> dollars, memory-fit check, job timeout from a budget
    runners/     Kaggle, Colab and the job script they run
"""

from .estimate import Estimate, Estimator
from .hardware import FLAVORS, OTHER, Flavor, flavor
from .models import MODELS, ModelSpec, model
from .plan import RUNGS, Rung, Step, rung
from .timing import SCENARIOS, TimeModel
from .workload import Workload

__all__ = ["Estimate", "Estimator", "FLAVORS", "OTHER", "Flavor", "flavor", "MODELS", "ModelSpec", "model",
           "RUNGS", "Rung", "Step", "rung", "Workload", "SCENARIOS", "TimeModel"]
