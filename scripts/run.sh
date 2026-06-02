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

bash scripts/method.sh \
  --data-root data/downloads/cifar-10 \
  --output-dir outputs/cifar10_ddpm \
  --member-count 2500 \
  --nonmember-count 2500 \
  --eval-count 512 \
  --train-steps 12000 \
  --batch-size 128 \
  --channels 48
