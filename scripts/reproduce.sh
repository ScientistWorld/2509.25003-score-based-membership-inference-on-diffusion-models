#!/bin/bash
# Reproduce the reference end to end on the shipped targets:
#   1. tune SimA and the Loss baseline on the public dev targets (data/dev),
#   2. score both on the dev targets (scores_train.json) and on the hidden
#      test targets (scores_test.json).
# The targets themselves are fixed assets of the gym (data/dev/*/target.pt,
# eval/test/assets/*/target.pt); see data/build_dev_targets.py and
# eval/test/build_targets.py for how they were trained.

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

rm -rf outputs/sima outputs/loss
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
