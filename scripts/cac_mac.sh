#!/usr/bin/env bash
# CAC Stage 1 pilot on an Apple Silicon Mac. Keeps the Mac awake, resumes finished arms, logs to a file.
#   bash scripts/cac_mac.sh            # seed 0, all arms, MLX (pip install mlx-lm)
#   PRESET=mac-hf bash scripts/cac_mac.sh   # transformers on MPS instead
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET="${PRESET:-mac}"
SEEDS="${SEEDS:-0}"
OUT="results/cac/$PRESET"
mkdir -p "$OUT"
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m pytest -q tests/test_compounding.py
for seed in $SEEDS; do
  for arm in cac exemplars everything; do
    if [ -f "$OUT/${arm}__s${seed}.json" ] && grep -q "\"cycle\": 20" "$OUT/${arm}__s${seed}.json"; then
      echo "done already: $arm seed $seed"; continue
    fi
    caffeinate -i python scripts/run_cac.py --preset "$PRESET" --arms "$arm" --seeds "$seed" --out "$OUT" \
      2>&1 | tee -a "$OUT/log.txt"
  done
done
python scripts/run_cac.py --report "$OUT"
