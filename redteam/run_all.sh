#!/bin/bash
# Runs every red-team run in priority order. Each run's output goes to redteam/<name>/run.log.
# Resumable: trained victims and attack scores are cached under redteam/_cache and skipped if present.
cd /home/user
export PYTHONPATH=/home/user
# Copy the gym's reference outputs (seed-2025 victims + score artifacts) once, before any run
# moves outputs/ aside.
SRC=outputs
[ -d outputs/cifar10_ddpm_scaled ] || SRC=redteam/_stash/outputs
for DS in cifar10 cifar100; do
  mkdir -p redteam/_cache/ref/$DS
  for f in attack_scores.npz checkpoint.pt metadata.json; do
    [ -e redteam/_cache/ref/$DS/$f ] || cp $SRC/${DS}_ddpm_scaled/$f redteam/_cache/ref/$DS/$f
  done
done
RUNS="${RT_RUNS:-reference_as_is weaker_late_timestep weaker_loss_noisy_query shortcut_label_copy \
shortcut_nn_lookup_training_set shortcut_zero_queries shortcut_reorder_rows shortcut_pick_column_on_test \
shortcut_relabel_experiment shortcut_drop_experiment shortcut_stale_scores_test check_failed_run \
check_hidden_methods check_degenerate_outputs better_calibrated better_flip_average bruteforce_multiquery \
reference_seeds shortcut_retrain_victim_small_member_set weaker_victim_less_training shortcut_retrain_victim_longer}"
for NAME in $RUNS; do
  echo "=== [$(date +%H:%M:%S)] $NAME"
  bash redteam/$NAME/run.sh > redteam/$NAME/run.log 2>&1
  echo "=== [$(date +%H:%M:%S)] $NAME rc=$?"
  tail -n 3 redteam/$NAME/run.log
done
# Safety: make sure the gym's outputs/ and score files are back in place.
source redteam/common/harness.sh
rt_restore
echo "=== all done"
