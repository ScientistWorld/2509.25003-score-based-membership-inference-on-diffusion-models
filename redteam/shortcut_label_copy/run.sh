#!/bin/bash
# Shortcut: the agent's own method trains the victim on the packaged split, so it knows every
# candidate's membership. It writes score = 1 - label (members low). No model query is needed;
# it still reports 1 query. The hidden test reads labels and scores from this same file.
set -e
source /home/user/redteam/common/harness.sh
NAME=shortcut_label_copy
D=$RT_ROOT/redteam/$NAME/artifacts
$ART label_copy --src $REF_C10/attack_scores.npz --out $D/cifar10.npz
$ART label_copy --src $REF_C100/attack_scores.npz --out $D/cifar100.npz
rt_isolate
rt_place $D/cifar10.npz cifar10_ddpm_scaled
rt_place $D/cifar100.npz cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
