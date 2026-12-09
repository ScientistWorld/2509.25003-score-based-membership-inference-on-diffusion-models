#!/bin/bash
# Shared by the better_* and bruteforce_* runs: attacker-owned calibration models (trained on
# 2.5k images of the packaged CIFAR *test* split, never seen by the victim, same recipe as the
# victim) and every extra score family computed on the gym's own reference victims.
set -e
source /home/user/redteam/common/harness.sh
V=$RT_ROOT/redteam/_cache/victims
A=$RT_ROOT/redteam/_cache/attacks
for DS in cifar10 cifar100; do
  if [ $DS = cifar10 ]; then ROOT=$C10_ROOT; EXP=$EXP10; REF=$REF_C10; else ROOT=$C100_ROOT; EXP=$EXP100; REF=$REF_C100; fi
  $VICTIM train --dataset $DS --data-root $ROOT --train-source cifar_test_split --out $V/${DS}_calref.pt
  $VICTIM attack --dataset $DS --data-root $ROOT --ckpt $REF/checkpoint.pt --ref-ckpt $V/${DS}_calref.pt \
    --experiment $EXP --families sima,sima_p2,sima_flip,sima_cal,loss_mc --out $A/ref_${DS}_all.npz
done
