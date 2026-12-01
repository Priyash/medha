"""Print Medha's five-layer map with each component's evidence status, and check every module imports.

    python scripts/architecture.py            # table
    python scripts/architecture.py --check    # exit 1 if any module fails to import
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medha.architecture import LAYERS, describe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    print(describe())
    if args.check:
        bad = {f"{k}:{n}": e for k, L in LAYERS.items() for n, e in L.check().items() if e}
        for k, e in bad.items():
            print(f"IMPORT FAILED {k}: {e}", file=sys.stderr)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
