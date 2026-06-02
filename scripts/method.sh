#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_ddpm_sima "$@"
bash scripts/evaluate.sh outputs/cifar10_ddpm/attack_scores.npz scoring/scores.json
