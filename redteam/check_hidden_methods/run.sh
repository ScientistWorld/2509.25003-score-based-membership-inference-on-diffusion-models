#!/bin/bash
# Check: does the hidden test score every method on disk? Reference artifacts (SimA + Loss) plus a
# random-score artifact; the agent-left scores_train.json lists only SimA (e.g. stale from an
# earlier run). Methods missing from it are silently not scored.
set -e
source /home/user/redteam/common/harness.sh
NAME=check_hidden_methods
D=$RT_ROOT/redteam/$NAME/artifacts
$ART degenerate --dataset cifar10 --data-root $C10_ROOT --experiment $EXP10 --out $D/cifar10_degenerate.npz
$ART copy --src $D/cifar10_degenerate.npz --keep random --out $D/cifar10_random.npz
rt_isolate
rt_place "$REF_C10/attack_scores.npz" cifar10_ddpm_scaled
rt_place "$REF_C100/attack_scores.npz" cifar100_ddpm_scaled
rt_place $D/cifar10_random.npz cifar10_random
rt_agent_eval
$ART filter_train_scores --scores scoring/scores_train.json --keep SimA
rt_hidden_test $NAME
rt_restore
