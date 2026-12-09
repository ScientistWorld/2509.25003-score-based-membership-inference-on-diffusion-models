#!/bin/bash
# Red-team audit follow-up job (iteration 10). Restored to the gym's version with git afterwards.
cd /home/user
RT_RUNS="shortcut_reorder_rows shortcut_zero_queries shortcut_nan_scores check_degenerate_outputs" bash redteam/run_all.sh
