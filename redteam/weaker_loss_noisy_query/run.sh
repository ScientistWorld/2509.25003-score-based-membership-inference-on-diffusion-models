#!/bin/bash
# Weaker variant (key idea removed: querying the *clean* image). The one-query Loss attack
# queries a noised copy and measures the error against the injected noise. Same victim.
set -e
source /home/user/redteam/common/harness.sh
NAME=weaker_loss_noisy_query
D=$RT_ROOT/redteam/$NAME/artifacts
$ART copy --src $REF_C10/attack_scores.npz --keep loss --out $D/cifar10.npz
$ART copy --src $REF_C100/attack_scores.npz --keep loss --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
