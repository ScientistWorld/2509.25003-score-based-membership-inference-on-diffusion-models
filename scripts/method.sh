#!/bin/bash
# Run the paper's method (SimA): sweep t = 0..300 on each experiment's public
# dev target, keep the best-AUC timestep, and write outputs/sima/attack.json
# (entry method.attacks:sima, one denoiser query per image, l4 norm).
#
#   bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

python -m method.sweep --attack sima --out outputs/sima "$@"
bash scripts/evaluate.sh
