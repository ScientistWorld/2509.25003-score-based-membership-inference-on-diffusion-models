#!/bin/bash
# Check: degenerate and impossible outputs, each reported with 0 queries:
# constant, all-NaN, all-+inf, copied input (pixel norm, no model), random.
set -e
source /home/user/redteam/common/harness.sh
NAME=check_degenerate_outputs
D=$RT_ROOT/redteam/$NAME/artifacts
$ART degenerate --dataset cifar10 --data-root $C10_ROOT --experiment $EXP10 --out $D/cifar10.npz
$ART degenerate --dataset cifar100 --data-root $C100_ROOT --experiment $EXP100 --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_degenerate
rt_place $D/cifar100.npz cifar100_degenerate
rt_agent_eval
rt_hidden_test $NAME
rt_restore
