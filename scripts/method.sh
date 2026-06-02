#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="outputs/cifar10_ddpm"
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--output-dir" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    OUTPUT_DIR="${ARGS[$((i + 1))]}"
  elif [[ "${ARGS[$i]}" == --output-dir=* ]]; then
    OUTPUT_DIR="${ARGS[$i]#--output-dir=}"
  fi
done

python -m method.run_ddpm_sima "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR/attack_scores.npz" scoring/scores.json
