#!/usr/bin/env bash
# Validate an AI triage model for POLE testing on a simulated multi-centre study.
#
#   ./run_pipeline.sh             default seed  -> results/test/
#   SEED=7 ./run_pipeline.sh      another simulated study
#
set -euo pipefail

SETTINGS=config/settings.yaml
DATA=data/test
OUT=results/test
SEED=${SEED:-2026}

echo "== 1. Simulate the cohorts and the silent trial (seed $SEED)"
python scripts/simulate_study.py "$DATA" "$SEED"

echo "== 2. Lock the model, external validation"
python scripts/01_validation.py "$SETTINGS" "$DATA" "$OUT"

echo "== 3. Triage threshold and how it travels"
python scripts/02_thresholds.py "$SETTINGS" "$DATA" "$OUT"

echo "== 4. Silent trial and monitoring"
python scripts/03_silent_trial.py "$SETTINGS" "$DATA" "$OUT"

echo "== 5. Decision curve and costs"
python scripts/04_decision.py "$SETTINGS" "$DATA" "$OUT"

echo "== 6. Check the results against the planted truth"
python scripts/check_test_results.py "$DATA" "$OUT"
echo "Done. Results are in $OUT/"
