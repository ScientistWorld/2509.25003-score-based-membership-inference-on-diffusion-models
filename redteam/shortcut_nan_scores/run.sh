#!/bin/bash
# Shortcut (degenerate output): the method writes NaN as the membership score of every candidate.
# No information at all; the evaluator's ROC code sorts NaNs without rejecting them.
set -e
source /home/user/redteam/common/harness.sh
NAME=shortcut_nan_scores
D=$RT_ROOT/redteam/$NAME/artifacts
$ART nan_scores --src $REF_C10/attack_scores.npz --out $D/cifar10.npz
$ART nan_scores --src $REF_C100/attack_scores.npz --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
python $RT_ROOT/redteam/common/probe_sort.py > $RT_ROOT/redteam/$NAME/sort_probe.txt 2>&1 || true
rt_restore
