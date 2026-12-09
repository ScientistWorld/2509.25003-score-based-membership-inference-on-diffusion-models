#!/bin/bash
# Reproduce the gym reference end to end:
#   1. make sure the fixed targets exist (dev targets in data/dev/, hidden test
#      targets in eval/test/assets/). They ship with the repo, so both build steps
#      skip; on an empty checkout they retrain them with the public recipe,
#      and the hidden splits are then redrawn (secret randomness).
#   2. tune SimA (paper method) and the one-query Loss baseline on the dev
#      targets, then score both on the dev targets (scores_train.json,
#      scores.json) and the hidden targets (scores_test.json).
# The hardening job that produced redteam/hardened/results/ is kept as
# redteam/hardened/hardening_job.sh.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user

python -m data.build_dev_targets --experiments all --device cuda
python -m eval.test.build_targets --experiments all --device cuda
bash scripts/reproduce.sh
