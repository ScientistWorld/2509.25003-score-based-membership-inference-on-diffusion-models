#!/bin/bash
# Check: a method that crashed and wrote no artifact. What does the hidden test write?
set -e
source /home/user/redteam/common/harness.sh
NAME=check_failed_run
rt_isolate
rt_agent_eval || echo "[check_failed_run] agent-side train eval failed (expected: no artifacts)"
rt_hidden_test $NAME
rt_restore
