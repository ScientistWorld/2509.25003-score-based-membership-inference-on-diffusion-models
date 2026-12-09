#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (shared/datasets bound read-only).
cd /home/user
# copy 1: stored SimA and Loss attacks through the hidden (oracle-mode) test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: SimA, HARDENING.md's calibrated attack and the review probe (redteam/review/vprobe.py) together
mv outputs vouts_stored; mkdir -p outputs
cp -r vouts_stored/sima outputs/sima; cp -r redteam/hardened/_runs/variants/calibrated outputs/calibrated
cp -r redteam/review/vprobe_devref outputs/vprobe_devref
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
# copy 2: the reference from scratch (t re-tuned on the dev targets, then the hidden test)
rm -rf outputs/sima && bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
