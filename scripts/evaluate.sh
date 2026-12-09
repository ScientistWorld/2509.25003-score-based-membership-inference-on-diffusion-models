#!/bin/bash
# Standard evaluation entry point: scores every method on disk
# (outputs/<run>/attack.json) on the public dev targets and writes
# scoring/scores.json. Uses only eval/ and data/ (never method/).
#
#   bash scripts/evaluate.sh
#
# The hidden test (scripts/evaluate_test.sh) runs the same procedure on
# different targets whose member splits are secret.

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

python -m eval.train.evaluate --output scoring/scores.json --diagnostics scoring/diagnostics.json
