#!/bin/bash
# "Less training": the reference pipeline with the target DDPM trained 20k instead of 40k steps
# (the method script trains the victim itself). Attack unchanged (SimA l4, t=0:300, 1 query).
set -e
source /home/user/redteam/common/harness.sh
NAME=weaker_victim_less_training
V=$RT_ROOT/redteam/_cache/victims
A=$RT_ROOT/redteam/_cache/attacks
for DS in cifar10 cifar100; do
  if [ $DS = cifar10 ]; then ROOT=$C10_ROOT; EXP=$EXP10; else ROOT=$C100_ROOT; EXP=$EXP100; fi
  $VICTIM train --dataset $DS --data-root $ROOT --train-steps 20000 --out $V/${DS}_20k.pt
  $VICTIM attack --dataset $DS --data-root $ROOT --ckpt $V/${DS}_20k.pt --experiment $EXP --families sima,loss --out $A/${DS}_20k.npz
done
rt_isolate
rt_place $A/cifar10_20k.npz cifar10_ddpm_scaled
rt_place $A/cifar100_20k.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
