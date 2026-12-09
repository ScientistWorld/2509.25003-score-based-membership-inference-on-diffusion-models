#!/bin/bash
# Train-side (dev) scorer. Takes no arguments.
#
# Scores every method on disk (every outputs/<run>/attack.json) against the
# public dev targets in data/dev/ through the same query interface as the
# hidden test and writes scoring/scores_train.json (+ diagnostics_train.json).

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

python -m eval.train.evaluate
