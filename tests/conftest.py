import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.config import CortexConfig  # noqa: E402
from medha.cortex import Cortex  # noqa: E402
from medha.world import FactWorld  # noqa: E402


@pytest.fixture
def cfg():
    return CortexConfig(d_model=32, n_layer=2, n_head=2, ffn_mult=2.0, max_len=48, mem_slots=64, mem_topk=4)


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return Cortex(cfg).eval()


@pytest.fixture
def world():
    return FactWorld(seed=0, n_background=20)


@pytest.fixture
def rng():
    return random.Random(0)
