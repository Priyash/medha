#!/usr/bin/env bash
# Every CPU experiment behind research/LEADS.md, re-run with more seeds (used by .github/workflows/sims.yml).
set -euo pipefail
SEEDS=${SEEDS:-"$(seq -s ' ' 0 19)"}
python research/absorption_experiment.py --generations 12 --seeds $SEEDS --out results/sims/absorption
python research/schema_experiment.py --seeds $SEEDS --out results/sims/schema
python research/reach_experiment.py --seeds $SEEDS --arms uniform policy lts lts-search value --no-full --out results/sims/reach
python research/subgoal_experiment.py --seeds $SEEDS --out results/sims/subgoal
python research/false_evolution_experiment.py --seeds $SEEDS --out results/sims/false_evolution
python research/verifier_experiment.py --seeds $SEEDS --calib 5 --out results/sims/verifier
python research/challenger_experiment.py --seeds $SEEDS --out results/sims/challenger
python research/target_variant_experiment.py --seeds $SEEDS --out results/sims/target_variants
