# Design Notes

## Checks
- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train points at `eval/train/` and writes `scoring/scores_train.json`; test points at `eval/test/` and writes `scoring/scores_test.json`.
- Checked that train/test evaluators read method-produced `attack_scores.npz` artifacts and do not import from `method/`.
- Grepped for train/test cross-imports, hardcoded method defaults, forbidden paper-agreement metric names, and `scores_train.json` / `scores_test.json` stubs.
- Ran `bash -n` on both train/test shell wrappers.

## Changes
- Fixed a held-out-selection leak: the test evaluator no longer chooses the best score column/timestep using held-out test labels. Train diagnostics now record `selected_column`, and test scoring applies that train-selected column to the held-out test report half.
- Added `TRAIN_DIAGNOSTICS` / `--train-diagnostics` wiring to `scripts/evaluate_test.sh` and `eval/test/evaluate.py`.
- Added required metric descriptions to every nonzero metric entry in `scoring/reference.json`.

## Runtime Concerns For Next Iteration
- Run `scripts/evaluate_train.sh` before `scripts/evaluate_test.sh` when artifacts contain multiple score columns. The test evaluator intentionally raises if it cannot find a train-selected column for a multi-column method artifact.
- The default glob `outputs/*/attack_scores.npz` can include multiple artifacts with the same experiment and method display name; if their selected columns differ and paths are passed differently between train and test, test may require exact artifact-path diagnostics rather than method-level fallback.
- `tpr_at_1_fpr` may be noisy on very small report halves because the strict FPR point depends on only a few non-member examples. This is still useful as an anti-shortcut metric, but runner results should check for saturation or excessive variance.
