#!/bin/bash
# Better variant (2 target queries): SimA averaged over the candidate and its horizontal flip.
# The victim was trained with flip augmentation, so both views are training points.
set -e
source /home/user/redteam/common/harness.sh
NAME=better_flip_average
bash $RT_ROOT/redteam/common/prepare_ref_attacks.sh
A=$RT_ROOT/redteam/_cache/attacks
D=$RT_ROOT/redteam/$NAME/artifacts
$ART copy --src $A/ref_cifar10_all.npz --keep sima_flip --out $D/cifar10.npz
$ART copy --src $A/ref_cifar100_all.npz --keep sima_flip --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
