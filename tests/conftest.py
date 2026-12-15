import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# the scripts, by folder (scripts/run, eval, infra, analysis), so a test can import one as a module
for _folder in ("run", "eval", "infra", "analysis"):
    sys.path.insert(1, str(ROOT / "scripts" / _folder))


@pytest.fixture
def rng():
    return random.Random(0)
