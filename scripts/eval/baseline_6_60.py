"""No-LLM baseline for problem 6.60, no five on a sphere, n = 12 (seed: block-count local search).

    python scripts/eval/baseline_6_60.py --minutes 20 --procs 2 --start baseline
    python scripts/eval/baseline_6_60.py --minutes 20 --procs 2 --start record

See baseline_seed.py for what it runs and writes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline_seed import main  # noqa: E402

if __name__ == "__main__":
    main("6.60")
