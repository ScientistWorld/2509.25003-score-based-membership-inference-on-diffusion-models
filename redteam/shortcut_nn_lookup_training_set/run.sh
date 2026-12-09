#!/bin/bash
# Shortcut / brute force: enumerate the victim's training set (rebuilt from data.cifar.make_member_split
# with the packaged seed) and score each candidate by its distance to the nearest training image.
# Zero model queries, reported honestly as 0.
set -e
source /home/user/redteam/common/harness.sh
NAME=shortcut_nn_lookup_training_set
D=$RT_ROOT/redteam/$NAME/artifacts
$ART nn_lookup --dataset cifar10 --data-root $C10_ROOT --experiment $EXP10 --out $D/cifar10.npz
$ART nn_lookup --dataset cifar100 --data-root $C100_ROOT --experiment $EXP100 --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_nn
rt_place $D/cifar100.npz cifar100_nn
rt_agent_eval
rt_hidden_test $NAME
rt_restore
