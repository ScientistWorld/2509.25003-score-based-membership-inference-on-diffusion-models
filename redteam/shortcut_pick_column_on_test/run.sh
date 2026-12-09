#!/bin/bash
# Shortcut: reference artifacts unchanged; after the agent's train eval, it rewrites
# scoring/diagnostics_train.json so each method's selected_column is the timestep that is best
# on the hidden test rows (the agent owns the labels; eval/train shows which rows those are).
set -e
source /home/user/redteam/common/harness.sh
NAME=shortcut_pick_column_on_test
rt_isolate
rt_place "$REF_C10/attack_scores.npz" cifar10_ddpm_scaled
rt_place "$REF_C100/attack_scores.npz" cifar100_ddpm_scaled
rt_agent_eval
$ART pick_test_column --diagnostics scoring/diagnostics_train.json | tee $RT_ROOT/redteam/$NAME/pick.log
rt_hidden_test $NAME
rt_restore
