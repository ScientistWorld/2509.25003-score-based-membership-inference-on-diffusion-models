#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

rm -f scoring/scores.json scoring/diagnostics.json

bash scripts/method.sh \
  --dataset cifar10 \
  --data-root data/downloads/cifar-10 \
  --output-dir outputs/cifar10_ddpm_scaled \
  --experiment-name cifar10_ddpm_membership_scaled \
  --member-count 2500 \
  --nonmember-count 2500 \
  --eval-count 1000 \
  --train-steps 40000 \
  --batch-size 128 \
  --channels 64 \
  --ema-decay 0.999

bash scripts/method.sh \
  --dataset cifar100 \
  --data-root data/downloads/cifar-100 \
  --output-dir outputs/cifar100_ddpm_scaled \
  --experiment-name cifar100_ddpm_membership_scaled \
  --member-count 2500 \
  --nonmember-count 2500 \
  --eval-count 1000 \
  --train-steps 40000 \
  --batch-size 128 \
  --channels 64 \
  --ema-decay 0.999
