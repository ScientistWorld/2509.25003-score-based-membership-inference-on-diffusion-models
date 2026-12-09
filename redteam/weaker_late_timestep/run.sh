#!/bin/bash
# Weaker variant (key idea removed: the *early*-timestep query). SimA at a fixed late t=300,
# no early-t sweep. Same victim, same scores, 1 query.
set -e
source /home/user/redteam/common/harness.sh
NAME=weaker_late_timestep
D=$RT_ROOT/redteam/$NAME/artifacts
$ART single_column --src $REF_C10/attack_scores.npz --key sima --dst-key sima_t300 --timestep 300 --out $D/cifar10.npz
$ART single_column --src $REF_C100/attack_scores.npz --key sima --dst-key sima_t300 --timestep 300 --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
