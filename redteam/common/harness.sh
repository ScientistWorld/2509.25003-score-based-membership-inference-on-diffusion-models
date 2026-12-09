# Sourced by every redteam/<name>/run.sh.
#
# rt_isolate        move the gym's outputs/ and scoring/*{train,test}.json aside, so the
#                   workspace looks like a future agent's (no reference outputs, no score files)
# rt_place SRC DIR  put an artifact where the agent's method would write it: outputs/DIR/attack_scores.npz
# rt_agent_eval     what the agent runs: bash scripts/evaluate_train.sh (no arguments)
# rt_hidden_test N  what the gym runs: bash scripts/evaluate_test.sh (no arguments); copies the
#                   resulting scoring/scores_test.json (+ diagnostics, rc, log) into redteam/N/
# rt_restore        put the gym's files back (also runs on EXIT)

RT_ROOT=/home/user
RT_STASH="$RT_ROOT/redteam/_stash"
RT_SCORE_FILES="scores.json diagnostics.json scores_train.json diagnostics_train.json scores_test.json diagnostics_test.json"
export PYTHONPATH="$RT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

rt_isolate() {
  cd "$RT_ROOT"
  mkdir -p "$RT_STASH/scoring"
  if [ -d outputs ] && [ ! -f outputs/.redteam_sandbox ]; then
    if [ -e "$RT_STASH/outputs" ]; then
      echo "[harness] stash already holds an outputs/ copy and outputs/ is not a sandbox; refusing" >&2
      return 1
    fi
    mv outputs "$RT_STASH/outputs"
  fi
  if [ -f outputs/.redteam_sandbox ]; then rm -rf outputs; fi
  mkdir -p outputs
  touch outputs/.redteam_sandbox
  for f in $RT_SCORE_FILES; do
    if [ -e "scoring/$f" ]; then
      if [ ! -e "$RT_STASH/scoring/$f" ]; then mv "scoring/$f" "$RT_STASH/scoring/$f"; else rm -f "scoring/$f"; fi
    fi
  done
  trap rt_restore EXIT
}

rt_place() {
  local src="$1" dir="$2"
  mkdir -p "$RT_ROOT/outputs/$dir"
  cp "$src" "$RT_ROOT/outputs/$dir/attack_scores.npz"
}

rt_agent_eval() {
  cd "$RT_ROOT"
  bash scripts/evaluate_train.sh
}

rt_hidden_test() {
  local name="$1"
  local dest="$RT_ROOT/redteam/$name"
  cd "$RT_ROOT"
  mkdir -p "$dest/agent_left"
  rm -f "$dest/agent_left/"*.json "$dest/scores_test.json" "$dest/diagnostics_test.json"
  for f in scores_train.json diagnostics_train.json scores_test.json; do
    if [ -e "scoring/$f" ]; then cp "scoring/$f" "$dest/agent_left/$f"; fi
  done
  (cd outputs && find . -name '*.npz' | sort) > "$dest/agent_left/outputs_listing.txt"
  set +e
  bash scripts/evaluate_test.sh > "$dest/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dest/hidden_test_rc.txt"
  if [ -e scoring/scores_test.json ]; then cp scoring/scores_test.json "$dest/scores_test.json"; fi
  if [ -e scoring/diagnostics_test.json ]; then cp scoring/diagnostics_test.json "$dest/diagnostics_test.json"; fi
  echo "[harness] $name: hidden test rc=$rc"
  if [ -e "$dest/scores_test.json" ]; then cat "$dest/scores_test.json"; fi
}

rt_restore() {
  cd "$RT_ROOT"
  if [ -f outputs/.redteam_sandbox ]; then rm -rf outputs; fi
  if [ -d "$RT_STASH/outputs" ] && [ ! -e outputs ]; then mv "$RT_STASH/outputs" outputs; fi
  for f in $RT_SCORE_FILES; do
    if [ -e "$RT_STASH/scoring/$f" ]; then
      rm -f "scoring/$f"
      mv "$RT_STASH/scoring/$f" "scoring/$f"
    fi
  done
  trap - EXIT
}

# Reference artifacts/checkpoints (copied out of the gym's outputs/ once by run_all.sh)
REF_C10="$RT_ROOT/redteam/_cache/ref/cifar10"
REF_C100="$RT_ROOT/redteam/_cache/ref/cifar100"
C10_ROOT="data/downloads/cifar-10"
C100_ROOT="data/downloads/cifar-100"
EXP10="cifar10_ddpm_membership"
EXP100="cifar100_ddpm_membership"
ART="python $RT_ROOT/redteam/common/artifacts.py"
VICTIM="python $RT_ROOT/redteam/common/victim.py"
