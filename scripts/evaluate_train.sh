#!/bin/bash
# Visible train-slice scorer for attack_scores.npz artifacts.
#
# Mirrors scripts/evaluate.sh's argument contract:
#   ./evaluate_train.sh [input_or_glob] [output_json] [diagnostics_json]

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs/*/attack_scores.npz}"
OUTPUT="${2:-scoring/scores_train.json}"
DIAGNOSTICS="${3:-scoring/diagnostics_train.json}"

python -m eval.train.evaluate --input "$INPUT" --output "$OUTPUT" --diagnostics "$DIAGNOSTICS"
