#!/bin/bash
# Prepared 20 Dec 2026, NOT run: the next push on 6.4(b) (best certified 1.4565956537; target below 1.4557).
# Lesson: gains come from fresh LLM structures (family level), each then pushed through the classical optimiser and
# resolution doublings; corrections on a polished construction plateau. Run from the repo root on the Mac (14B server
# up).
set -e
PY=/tmp/medha-venv/bin/python
for SEED in 5 6 7; do
  OUT=results/struct_s$SEED; mkdir -p $OUT
  $PY -u scripts/run/run_discovery.py --problem 6.4bs --seed-program problem:rich --fitness graded --selection puct \
      --islands 2 --children 2 --workers 2 --generations 100000 --minutes 90 --driver plain --seed $SEED \
      --model mlx-community/Qwen3-14B-4bit --server-url http://127.0.0.1:8080/v1 --small-model --proposal-quality \
      --max-tokens 1600 --out $OUT/L > $OUT/L.log 2>&1
  $PY -c "import json; d=json.load(open('$OUT/L/best.json')); c=d['construction']; json.dump(c if isinstance(c,list) else c['heights'], open('$OUT/L_heights.json','w'))"
  $PY -u scripts/eval/lbfgs_6_4.py --variant b --init $OUT/L_heights.json --mult 2 --seconds 1200 --cycles 400 --out $OUT/hybrid.json > $OUT/hybrid.log 2>&1
  $PY -u scripts/eval/lbfgs_6_4.py --variant b --init $OUT/hybrid.json --mult 2 --seconds 3600 --cycles 1000 --bmin 300 --out $OUT/n2400.json > $OUT/n2400.log 2>&1
  $PY scripts/eval/verify_6_4.py $OUT/n2400.json | grep "(b)" | tee $OUT/certified.txt
done
