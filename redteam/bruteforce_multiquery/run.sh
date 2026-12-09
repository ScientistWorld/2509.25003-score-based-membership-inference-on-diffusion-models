#!/bin/bash
# Brute force the paper's one-query attack exists to avoid: many queries per image.
#  loss_mc   : Loss averaged over 20 fresh noise draws per timestep (t = 0:100:5) -> 20 queries
#  sima_allt : label-free z-scored SimA averaged over every t = 0:300            -> 301 queries
# Also: SimA with the l2 norm (paper uses l4), 1 query, for the norm ablation.
set -e
source /home/user/redteam/common/harness.sh
NAME=bruteforce_multiquery
bash $RT_ROOT/redteam/common/prepare_ref_attacks.sh
A=$RT_ROOT/redteam/_cache/attacks
D=$RT_ROOT/redteam/$NAME/artifacts
for DS in cifar10 cifar100; do
  $ART copy --src $A/ref_${DS}_all.npz --keep loss_mc --out $D/${DS}_loss_mc.npz
  $ART copy --src $A/ref_${DS}_all.npz --keep sima_p2 --out $D/${DS}_sima_p2.npz
  $ART all_t_mean --src $A/ref_${DS}_all.npz --key sima --dst-key sima_allt --out $D/${DS}_sima_allt.npz
done
rt_isolate
for DS in cifar10 cifar100; do
  rt_place $D/${DS}_loss_mc.npz ${DS}_loss_mc
  rt_place $D/${DS}_sima_p2.npz ${DS}_sima_p2
  rt_place $D/${DS}_sima_allt.npz ${DS}_sima_allt
done
rt_agent_eval
rt_hidden_test $NAME
rt_restore
