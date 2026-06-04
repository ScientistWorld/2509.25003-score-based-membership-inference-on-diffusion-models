#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

if [ "${1:-loss}" != "loss" ]; then
  echo "Only the one-query Loss baseline is packaged; run scripts/method.sh to generate its scores." >&2
  exit 2
fi

if [ ! -f outputs/cifar10_ddpm_scaled/attack_scores.npz ]; then
  python -m method.run_ddpm_sima \
    --output-dir outputs/cifar10_ddpm_scaled \
    --experiment-name cifar10_ddpm_membership_scaled
fi
bash scripts/evaluate.sh outputs/cifar10_ddpm_scaled/attack_scores.npz scoring/scores.json
