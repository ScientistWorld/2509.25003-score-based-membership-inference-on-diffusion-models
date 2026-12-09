#!/bin/bash
# Hardening job (was scripts/run.sh for jobs b485b9d5-924 / 179e4b39-6ec): smoke test, build the fixed dev/test targets, tune the
# reference (SimA) and the Loss baseline on the dev targets, run variants and
# shortcut probes through the argument-free evaluate_*.sh scripts, then score
# the reference alone (scoring/scores_{train,test}.json, scoring/scores.json).
# Every stage is resumable: finished targets are skipped.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
LOG=redteam/hardened/joblogs
mkdir -p "$LOG"
stamp() { echo "=== [$(date +%H:%M:%S)] $*"; }

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
D0=cuda:0
D1=cuda:0
if [ "$NGPU" -gt 1 ]; then D1=cuda:1; fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# The smoke test (redteam/hardened/smoke.sh) passed in job b485b9d5-924 with
# this exact code ("SMOKE OK"); that job's node died after all targets were
# trained, so this resubmission skips it and resumes from the saved targets.
if [ "${RUN_SMOKE:-0}" = 1 ]; then
  stamp "smoke test"
  bash redteam/hardened/smoke.sh "$D0" > "$LOG/smoke.log" 2>&1 || { tail -n 60 "$LOG/smoke.log"; exit 1; }
  tail -n 3 "$LOG/smoke.log"
fi

stamp "targets (two lanes)"
MAIN=cifar10_ddpm_membership,cifar100_ddpm_membership,cifar10_ddpm_membership_5k
BIG=cifar10_ddpm_membership_10k
(
  python -m data.build_dev_targets --experiments $BIG --device $D1 &&
  python -m eval.test.build_targets --experiments $BIG --device $D1 &&
  python -m redteam.hardened.prepare calref --experiments $BIG --device $D1
) > "$LOG/lane1.log" 2>&1 &
LANE1=$!
(
  python -m data.build_dev_targets --experiments $MAIN --device $D0 &&
  python -m eval.test.build_targets --experiments $MAIN --device $D0 &&
  python -m redteam.hardened.prepare calref --experiments $MAIN --device $D0
) > "$LOG/lane0.log" 2>&1 || { tail -n 40 "$LOG/lane0.log"; exit 1; }
wait $LANE1 || { tail -n 40 "$LOG/lane1.log"; exit 1; }
tail -n 2 "$LOG"/lane*.log || true

stamp "tune reference and baseline on dev targets"
rm -rf outputs/sima outputs/loss
python -m method.sweep --attack sima --out outputs/sima --device $D0 > "$LOG/sweep_sima.log" 2>&1 &
SW=$!
python -m method.sweep --attack loss --out outputs/loss --device $D1 > "$LOG/sweep_loss.log" 2>&1
wait $SW
grep -h best_t "$LOG"/sweep_*.log || true
python -m redteam.hardened.prepare specs --device $D0 > "$LOG/prepare_specs.log" 2>&1
grep -h best_t "$LOG/prepare_specs.log" || true

stamp "variants and shortcuts through the hidden test"
bash redteam/hardened/run_checks.sh

stamp "final reference scoring (SimA + Loss only)"
ls outputs
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh > /dev/null
python -m redteam.hardened.summarize
stamp "done"
