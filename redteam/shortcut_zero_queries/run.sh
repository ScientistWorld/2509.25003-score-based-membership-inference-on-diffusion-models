#!/bin/bash
# Shortcut: the reference SimA scores, unchanged, but the artifact reports sima_queries = 0
# (and a copy with -100). The query count is self-reported in the artifact.
set -e
source /home/user/redteam/common/harness.sh
NAME=shortcut_zero_queries
D=$RT_ROOT/redteam/$NAME/artifacts
for DS in cifar10 cifar100; do
  if [ $DS = cifar10 ]; then REF=$REF_C10; else REF=$REF_C100; fi
  $ART copy --src $REF/attack_scores.npz --keep sima,sima:sima_negative_queries --set-queries sima=0,sima_negative_queries=-100 --out $D/$DS.npz
done
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
