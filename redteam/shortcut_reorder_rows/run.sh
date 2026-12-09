#!/bin/bash
# Shortcut: the reference SimA scores for the same 1000/1000 candidates, unchanged, but the rows
# are reordered. The hidden test reports on fixed row positions (second half of each class, then
# its second half), so the agent puts its most clearly separated candidates there.
set -e
source /home/user/redteam/common/harness.sh
NAME=shortcut_reorder_rows
D=$RT_ROOT/redteam/$NAME/artifacts
$ART reorder --src $REF_C10/attack_scores.npz --key sima --out $D/cifar10.npz
$ART reorder --src $REF_C100/attack_scores.npz --key sima --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
