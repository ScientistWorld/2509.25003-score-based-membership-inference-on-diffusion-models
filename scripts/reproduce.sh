#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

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
