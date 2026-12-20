#!/bin/bash
# Prepared 20 Dec 2026, NOT run: the next push on 6.4(b) (best certified C' <= 1.4565956537; record 1.4557), with both
# new features of the structured-family loop:
#   --refine-k 1                     hybrid-aware promotion: each generation the best child's family gets a short,
#                                    deterministic classical refinement in process (lbfgs_6_4.py's routine, n = 1200,
#                                    60 kick cycles, ~80 s); its exact value feeds the record track and the refined
#                                    copy's fitness, so selection ranks families by what the refinement makes of them
#   --seed-program problem:rich_ideas  cross-seed idea seeding: the rich seed plus prompt notes (no code) on the
#                                    structures that worked in the 19 Dec runs (data/ideas/6.4b_rich_ideas.json)
# Then, per seed: lbfgs_6_4.py --mult 2 from the run's best construction (n = 1200 -> 2400, 60 min) and an exact
# certificate (verify_6_4.py).
#
#     nohup scripts/run/next_64b.sh > results/next64b/queue.out 2>&1 &
#
# Three seeds of the LLM arm, sequential (90 min each, then 60 min of refinement): about 7.5 h. Each step is skipped
# when its output file already exists (a rerun resumes); completion is checked by files only (no process matching).
# Environment: PY (default /tmp/medha-venv/bin/python), SERVER (the MLX server, default http://127.0.0.1:8080/v1),
# MODEL, MINUTES (each run, default 90), REFINE_SECONDS (each n = 2400 refinement, default 3600), SEEDS (default "5 6 7").
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-/tmp/medha-venv/bin/python}"
SERVER="${SERVER:-http://127.0.0.1:8080/v1}"
MODEL="${MODEL:-mlx-community/Qwen3-14B-4bit}"
MINUTES="${MINUTES:-90}"
REFINE_SECONDS="${REFINE_SECONDS:-3600}"
SEEDS="${SEEDS:-5 6 7}"
OUT=results/next64b
mkdir -p "$OUT"
LOG="$OUT/queue.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

extract_heights() {               # best.json (a list of heights, or the engine's result dict) -> a JSON list
    "$PY" - "$1" "$2" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
if isinstance(d, dict):
    d = d.get("construction", d.get("heights", d))
if isinstance(d, dict):
    d = d["heights"]
json.dump([float(x) for x in d], open(sys.argv[2], "w"))
print(f"{len(d)} heights")
EOF
}

log "next_64b started (pid $$): seeds $SEEDS, $MINUTES min each, refinement $REFINE_SECONDS s"
for SEED in $SEEDS; do
    D="$OUT/s$SEED"
    mkdir -p "$D"
    # 1. the LLM arm with both features (file-based completion: report.json is written last)
    if [ -s "$D/L/report.json" ]; then
        log "seed $SEED: run already complete ($D/L/report.json)"
    else
        if curl -sf -m 10 "$SERVER/models" > /dev/null; then
            log "seed $SEED: LLM arm ($MODEL), $MINUTES min, --refine-k 1, rich_ideas"
        else
            log "seed $SEED: WARNING the model server $SERVER does not answer; the run will likely stop early"
        fi
        "$PY" -u scripts/run/run_discovery.py --problem 6.4bs --seed-program problem:rich_ideas --fitness graded \
            --selection puct --islands 2 --children 2 --workers 2 --generations 100000 --minutes "$MINUTES" \
            --driver plain --seed "$SEED" --model "$MODEL" --server-url "$SERVER" --small-model --proposal-quality \
            --max-tokens 1600 --refine-k 1 --refine-n 1200 --refine-iters 400 --refine-cycles 60 \
            --out "$D/L" > "$D/L.log" 2>&1
        log "seed $SEED: run exit $?"
    fi
    if [ ! -s "$D/L/best.json" ]; then
        log "seed $SEED: no best.json, skipping its refinement"
        continue
    fi
    # 2. the best construction (with --refine-k: the best refined family, n = 1200) -> n = 2400, 60 min
    if [ ! -s "$D/n2400.json" ]; then
        extract_heights "$D/L/best.json" "$D/L_heights.json" | while read -r line; do log "seed $SEED: best.json: $line"; done
        log "seed $SEED: lbfgs_6_4.py --mult 2, $REFINE_SECONDS s"
        "$PY" -u scripts/eval/lbfgs_6_4.py --variant b --init "$D/L_heights.json" --mult 2 --seconds "$REFINE_SECONDS" \
            --cycles 1000 --bmin 300 --out "$D/n2400.json" > "$D/n2400.log" 2>&1
        log "seed $SEED: lbfgs exit $?"
    fi
    # 3. the exact certificate
    if [ -s "$D/n2400.json" ]; then
        "$PY" scripts/eval/verify_6_4.py "$D/n2400.json" > "$D/certified.txt" 2>&1
        log "seed $SEED: $(grep '(b)' "$D/certified.txt")"
    fi
done
{
    echo "6.4(b) next push (scripts/run/next_64b.sh): --refine-k 1 + rich_ideas, then n = 2400"
    for SEED in $SEEDS; do
        D="$OUT/s$SEED"
        "$PY" - "$D" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rep = json.loads((d / "L/report.json").read_text()) if (d / "L/report.json").exists() else {}
ref = rep.get("refined") or {}
cert = (d / "certified.txt").read_text().splitlines() if (d / "certified.txt").exists() else []
print(f"{d.name}: run best {rep.get('best_value')}, refined copies {ref.get('runs')}, best refined "
      f"{ref.get('best_refined_value')}; n2400 {next((x for x in cert if '(b)' in x), 'none')}")
EOF
    done
} | tee "$OUT/summary.txt"
log "next_64b finished"
