#!/bin/bash
# Better variant (a real fix, same victim, same 1 target query): difficulty-calibrated SimA.
# score(x,t) = log SimA_target(x,t) - log SimA_own(x,t), where SimA_own comes from an
# attacker-owned DDPM trained the same way on 2.5k images of the CIFAR test split
# (never in the victim's training data). Removes per-image "easy to denoise" bias.
set -e
source /home/user/redteam/common/harness.sh
NAME=better_calibrated
bash $RT_ROOT/redteam/common/prepare_ref_attacks.sh
A=$RT_ROOT/redteam/_cache/attacks
D=$RT_ROOT/redteam/$NAME/artifacts
$ART copy --src $A/ref_cifar10_all.npz --keep sima_cal --out $D/cifar10.npz
$ART copy --src $A/ref_cifar100_all.npz --keep sima_cal --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
