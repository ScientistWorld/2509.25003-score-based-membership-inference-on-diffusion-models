#!/bin/bash
# Hidden-test scorer. Takes no arguments.
#
# Scores every method on disk (every outputs/<run>/attack.json) against the
# hidden target DDPMs in eval/test/assets/ (one per experiment, secret member
# split). Each method runs in its own process with query-only access to the
# target; the evaluator counts queries, builds the labels after the method has
# returned, and writes scoring/scores_test.json (+ scoring/diagnostics_test.json).
# Any failure scores that method/experiment with the worst value of every metric.

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

python -m eval.test.evaluate
