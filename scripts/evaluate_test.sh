#!/bin/bash
# Held-out test-slice scorer for attack_scores.npz artifacts.
#
# Mirrors scripts/evaluate.sh's argument contract:
#   ./evaluate_test.sh [input_or_glob] [output_json] [diagnostics_json]
#
# The test pass reads scoring/scores_train.json when present and verifies
# that every train-scored method entry is also scored on the held-out slice.
# For multi-column score artifacts, it also reads train diagnostics and applies
# the train-selected score column instead of reselecting on held-out labels.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs/*/attack_scores.npz}"
OUTPUT="${2:-scoring/scores_test.json}"
DIAGNOSTICS="${3:-scoring/diagnostics_test.json}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"
TRAIN_DIAGNOSTICS="${TRAIN_DIAGNOSTICS:-scoring/diagnostics_train.json}"

python -m eval.test.evaluate \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --diagnostics "$DIAGNOSTICS" \
  --method-filter "$TRAIN_SCORES" \
  --train-diagnostics "$TRAIN_DIAGNOSTICS"
