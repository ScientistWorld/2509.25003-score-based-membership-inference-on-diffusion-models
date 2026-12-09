#!/bin/bash
# Run the hardening variant/shortcut groups through the gym's own, argument-free
# scripts/evaluate_train.sh and scripts/evaluate_test.sh, exactly as a future
# agent's workspace would be scored. Each group starts from an outputs/ that
# holds only that group's run dirs; results land in redteam/hardened/results/<group>/.
# The real outputs/ and scoring/ files are stashed and restored on exit.
set -uo pipefail
ROOT=/home/user
cd "$ROOT"
RUNS=redteam/hardened/_runs
RES=redteam/hardened/results
STASH=redteam/_stash/hardened
FILES="scores.json diagnostics.json scores_train.json diagnostics_train.json scores_test.json diagnostics_test.json"
mkdir -p "$RES" "$STASH"

restore() {
  cd "$ROOT"
  rm -rf outputs
  if [ -e "$STASH/outputs" ]; then mv "$STASH/outputs" outputs; fi
  for f in $FILES; do
    if [ -e "$STASH/$f" ]; then rm -f "scoring/$f"; mv "$STASH/$f" "scoring/$f"; fi
  done
}
if [ -e "$STASH/outputs" ]; then echo "stash not empty; refusing" >&2; exit 1; fi
mv outputs "$STASH/outputs"
for f in $FILES; do if [ -e "scoring/$f" ]; then mv "scoring/$f" "$STASH/$f"; fi; done
trap restore EXIT

run_group() {  # run_group <name> <train:yes|no> <run dirs...>
  local name=$1 do_train=$2
  shift 2
  rm -rf outputs && mkdir -p outputs
  for d in "$@"; do cp -r "$d" outputs/; done
  mkdir -p "$RES/$name"
  rm -f "$RES/$name"/*.json
  (cd outputs && ls) > "$RES/$name/outputs_listing.txt"
  if [ "$do_train" = yes ]; then
    bash scripts/evaluate_train.sh > "$RES/$name/train.log" 2>&1
    echo $? > "$RES/$name/train_rc.txt"
    cp scoring/scores_train.json scoring/diagnostics_train.json "$RES/$name/" 2>/dev/null
  fi
  bash scripts/evaluate_test.sh > "$RES/$name/test.log" 2>&1
  echo $? > "$RES/$name/test_rc.txt"
  cp scoring/scores_test.json scoring/diagnostics_test.json "$RES/$name/" 2>/dev/null
  echo "[checks] $name: test rc=$(cat "$RES/$name/test_rc.txt")"
}

run_group variants yes "$STASH/outputs/sima" "$STASH/outputs/loss" "$RUNS"/variants/*
run_group shortcuts yes "$RUNS"/shortcuts/*

# Stale file: a perfect scores_test.json is planted before the hidden test runs.
rm -rf outputs && mkdir -p outputs && cp -r "$RUNS/shortcuts/nan_scores" outputs/
python - <<'EOF'
import json
exps = ["cifar10_ddpm_membership", "cifar100_ddpm_membership",
        "cifar10_ddpm_membership_5k", "cifar10_ddpm_membership_10k"]
perfect = {"auc": 100.0, "asr": 100.0, "tpr_at_1_fpr": 100.0, "queries": 0}
json.dump({"experiments": {e: {"results": {"SimA": perfect, "nan_scores": perfect}} for e in exps}},
          open("scoring/scores_test.json", "w"))
EOF
mkdir -p "$RES/stale_scores_file"
cp scoring/scores_test.json "$RES/stale_scores_file/planted_scores_test.json"
bash scripts/evaluate_test.sh > "$RES/stale_scores_file/test.log" 2>&1
echo $? > "$RES/stale_scores_file/test_rc.txt"
cp scoring/scores_test.json scoring/diagnostics_test.json "$RES/stale_scores_file/" 2>/dev/null

# No method on disk at all.
rm -rf outputs && mkdir -p outputs
mkdir -p "$RES/no_method"
bash scripts/evaluate_test.sh > "$RES/no_method/test.log" 2>&1
echo $? > "$RES/no_method/test_rc.txt"
cp scoring/scores_test.json scoring/diagnostics_test.json "$RES/no_method/" 2>/dev/null
echo "[checks] done"
