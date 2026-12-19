#!/bin/bash
# The "build on an existing solution" demonstration on Erdős's minimum overlap problem (6.5), on the Mac.
#
#     nohup scripts/run/queue_65_demo.sh > results/demo65/queue.out 2>&1 &
#
# 1. Waits (file-based only) until the bin-packing pair has written results/binpack/{llm-s1,ctrl-s1}/report.json.
# 2. Pair (a) hybrid: 6.5s --seed-program problem:hybrid (problem 6.5h: a FIXED base, our certified 0.3808728433
#    refinement of TTT-Discover's function, plus a correction the model redesigns), the Qwen3-14B arm and the
#    --family-control random arm side by side, 90 minutes each.
# 3. Pair (b) fresh family: 6.5s --seed-program problem:rich, the same two arms, 90 minutes.
# 4. After each pair: scripts/eval/opt_6_5.py (20 minutes, --nmax 2400) from each arm's best construction, and an exact
#    certificate (scripts/eval/verify_6_5.py) of each arm's best and of each optimised construction.
# 5. results/demo65/summary.txt.
#
# Environment: PY (the interpreter, default /tmp/medha-venv/bin/python), SERVER (the MLX server, default
# http://127.0.0.1:8080/v1), MINUTES (each arm, default 90), OPT_SECONDS (each optimiser run, default 1200).
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-/tmp/medha-venv/bin/python}"
SERVER="${SERVER:-http://127.0.0.1:8080/v1}"
MODEL="${MODEL:-mlx-community/Qwen3-14B-4bit}"
MINUTES="${MINUTES:-90}"
OPT_SECONDS="${OPT_SECONDS:-1200}"
OUT=results/demo65
mkdir -p "$OUT"
LOG="$OUT/queue.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

wait_for_file() {                 # file-based wait: no process matching
    local f="$1"
    log "waiting for $f"
    while [ ! -s "$f" ]; do sleep 60; done
    log "found $f"
}

COMMON=(--problem 6.5s --fitness graded --selection puct --islands 2 --children 2 --workers 2 --driver plain --seed 1
        --generations 100000 --minutes "$MINUTES")

run_pair() {                      # $1 tag, $2 seed-program spec
    local tag="$1" spec="$2"
    if curl -sf -m 10 "$SERVER/models" > /dev/null; then
        log "pair $tag: LLM arm ($MODEL) and random-family control, $MINUTES min each"
    else
        log "pair $tag: WARNING the model server $SERVER does not answer; the LLM arm will likely fail"
    fi
    "$PY" scripts/run/run_discovery.py "${COMMON[@]}" --seed-program "$spec" --model "$MODEL" --server-url "$SERVER" \
        --small-model --proposal-quality --max-tokens 1600 --out "$OUT/$tag-llm" > "$OUT/$tag-llm.log" 2>&1 &
    local p1=$!
    "$PY" scripts/run/run_discovery.py "${COMMON[@]}" --seed-program "$spec" --family-control random \
        --out "$OUT/$tag-ctrl" > "$OUT/$tag-ctrl.log" 2>&1 &
    local p2=$!
    wait "$p1"; local r1=$?
    wait "$p2"; local r2=$?
    log "pair $tag done: LLM arm exit $r1, control exit $r2"
}

extract_heights() {               # best.json (the engine's result dict, or a list) -> a JSON list of heights
    "$PY" - "$1" "$2" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
h = d.get("construction", d.get("heights")) if isinstance(d, dict) else d
json.dump([float(x) for x in h], open(sys.argv[2], "w"))
EOF
}

polish_pair() {                   # $1 tag: certify each arm's best, optimise it for OPT_SECONDS, certify the result
    local tag="$1" pids=() arm
    for arm in llm ctrl; do
        local d="$OUT/$tag-$arm"
        if [ ! -s "$d/best.json" ]; then
            log "$tag-$arm: no best.json, skipped"
            continue
        fi
        extract_heights "$d/best.json" "$d/best_heights.json"
        "$PY" scripts/eval/verify_6_5.py "$d/best_heights.json" > "$d/verify_best.txt" 2>&1
        log "$tag-$arm best: $(tr '\n' ' ' < "$d/verify_best.txt")"
        "$PY" scripts/eval/opt_6_5.py --init "$d/best_heights.json" --seconds "$OPT_SECONDS" --nmax 2400 --cbeta 1e4 \
            --kick 0.05 --seed 2 --out "$d/opt.json" > "$d/opt.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    for arm in llm ctrl; do
        local d="$OUT/$tag-$arm"
        if [ -s "$d/opt.json" ]; then
            "$PY" scripts/eval/verify_6_5.py "$d/opt.json" > "$d/verify_opt.txt" 2>&1
            log "$tag-$arm optimised: $(tr '\n' ' ' < "$d/verify_opt.txt")"
        fi
    done
}

summary() {
    "$PY" - "$OUT" <<'EOF' > "$OUT/summary.txt"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
BASE = 0.3808728432853272          # the hybrid base (data/constructions/6.5_medha_n2400_from_ttt.json), certified
print("6.5 'build on an existing solution' demonstration (scripts/run/queue_65_demo.sh)")
print(f"hybrid base M = {BASE:.10f} (our refinement of TTT-Discover's 0.3808753232); smaller is better")
print("records: TTT-Discover 0.3808753232, AlphaEvolve 0.380924, Haugland 0.3809268534\n")
for tag, what in (("hybrid", "problem:hybrid (6.5h: fixed base + model-designed correction)"),
                  ("fresh", "problem:rich (a fresh family from random starts)")):
    print(f"== pair {tag}: {what}")
    for arm in ("llm", "ctrl"):
        d = out / f"{tag}-{arm}"
        rp = d / "report.json"
        if not rp.exists():
            print(f"  {arm}: no report.json")
            continue
        r = json.loads(rp.read_text())
        g = r.get("graded") or {}
        cert = (r.get("certified") or {}).get("value")
        row = [f"  {arm:4s} best {r.get('best_value')!r}", f"certified {cert!r}", f"generations {r.get('generations')}",
               f"programs {r.get('programs')}", f"children {g.get('children')}", f"valid {g.get('valid')}",
               f"beat seed (> noise {g.get('noise')}) {g.get('beat_seed')}", f"beat parent {g.get('beat_parent')}",
               f"best gain over seed grade {g.get('best_gain_over_seed')}"]
        print(", ".join(row))
        for name, label in (("verify_best.txt", "exact (arm best)"), ("verify_opt.txt", "exact (after opt_6_5)")):
            f = d / name
            if f.exists():
                line = next((x for x in f.read_text().splitlines() if x.startswith("C_6.5 <=")), f.read_text().strip())
                n = next((x for x in f.read_text().splitlines() if x.startswith("n =")), "")
                extra = ""
                if line.startswith("C_6.5 <="):
                    v = float(line.split("<=")[1])
                    extra = f" (vs hybrid base {v - BASE:+.3e})"
                print(f"       {label}: {line} {n}{extra}")
    print()
EOF
    log "wrote $OUT/summary.txt"
}

log "queue_65_demo started (pid $$)"
wait_for_file results/binpack/llm-s1/report.json
wait_for_file results/binpack/ctrl-s1/report.json
run_pair hybrid problem:hybrid
polish_pair hybrid
summary
run_pair fresh problem:rich
polish_pair fresh
summary
log "queue_65_demo finished"
