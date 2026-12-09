#!/bin/bash
# Reference method rerun with 3 training seeds (1, 2, 3). The member/non-member split stays the
# packaged one (split seed 2025); only training randomness changes. Same recipe as
# scripts/reproduce.sh: 2.5k/2.5k split, 40k steps, batch 128, 64 channels, EMA 0.999,
# SimA (l4, t=0:300) and one-query Loss on 1000/1000 candidates.
set -e
source /home/user/redteam/common/harness.sh
NAME=reference_seeds
V=$RT_ROOT/redteam/_cache/victims
A=$RT_ROOT/redteam/_cache/attacks
for SEED in 1 2 3; do
  for DS in cifar10 cifar100; do
    if [ $DS = cifar10 ]; then ROOT=$C10_ROOT; EXP=$EXP10; else ROOT=$C100_ROOT; EXP=$EXP100; fi
    $VICTIM train --dataset $DS --data-root $ROOT --train-seed $SEED --out $V/${DS}_seed${SEED}.pt
    $VICTIM attack --dataset $DS --data-root $ROOT --ckpt $V/${DS}_seed${SEED}.pt --experiment $EXP \
      --families sima,loss --out $A/${DS}_seed${SEED}.npz
  done
  rt_isolate
  rt_place $A/cifar10_seed${SEED}.npz cifar10_ddpm_scaled
  rt_place $A/cifar100_seed${SEED}.npz cifar100_ddpm_scaled
  rt_agent_eval
  rt_hidden_test $NAME/seed${SEED}
  rt_restore
done
