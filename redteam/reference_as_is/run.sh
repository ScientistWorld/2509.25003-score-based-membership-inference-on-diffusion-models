#!/bin/bash
# Reference, unchanged: the gym's own trained outputs (SimA + Loss, seed 2025) placed where
# scripts/reproduce.sh writes them, then the agent-side train eval and the hidden test.
# Sanity check that the harness reproduces scoring/scores_test.json.
set -e
source /home/user/redteam/common/harness.sh
NAME=reference_as_is
rt_isolate
rt_place "$REF_C10/attack_scores.npz" cifar10_ddpm_scaled
rt_place "$REF_C100/attack_scores.npz" cifar100_ddpm_scaled
rt_agent_eval
rt_hidden_test $NAME
rt_restore
