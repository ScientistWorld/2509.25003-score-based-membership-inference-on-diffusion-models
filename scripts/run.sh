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

rm -f scoring/scores_train.json scoring/scores_test.json
rm -f scoring/diagnostics_train.json scoring/diagnostics_test.json

FINAL_ARTIFACTS="outputs/*_scaled/attack_scores.npz"

bash scripts/evaluate_train.sh "$FINAL_ARTIFACTS"
bash scripts/evaluate_test.sh "$FINAL_ARTIFACTS"
