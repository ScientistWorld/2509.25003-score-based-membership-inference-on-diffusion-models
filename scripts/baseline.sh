#!/bin/bash
# Run the paper's one-query Loss baseline (Matsumoto et al.): sweep t = 0..300
# on the public dev targets and write outputs/loss/attack.json.
#
#   bash scripts/baseline.sh [loss]

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

if [ "${1:-loss}" != "loss" ]; then
  echo "Only the one-query Loss baseline is packaged." >&2
  exit 2
fi
python -m method.sweep --attack loss --out outputs/loss
bash scripts/evaluate.sh
