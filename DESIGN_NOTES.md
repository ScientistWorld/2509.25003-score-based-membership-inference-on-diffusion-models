# Design Notes

> **Superseded (2026-12-09):** the `attack_scores.npz` artifact interface and calibration-half evaluation described below were replaced by the oracle-mode hidden test with fixed targets. See `HARDENING.md` and `briefing/evaluation.md`. This file is kept as history.

## Checks
- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train points at `eval/train/` and writes `scoring/scores_train.json`; test points at `eval/test/` and writes `scoring/scores_test.json`.
- Checked that train/test evaluators read method-produced `attack_scores.npz` artifacts and do not import from `method/`.
- Grepped for train/test cross-imports, hardcoded method defaults, forbidden paper-agreement metric names, and `scores_train.json` / `scores_test.json` stubs.
- Ran `bash -n` on both train/test shell wrappers.
- Ran the split scorer in compute job `db9dc51a-5cd` with `gpus: 0` against the frozen scaled final artifacts, using `outputs/*_scaled/attack_scores.npz`.

## Changes
- Fixed a held-out-selection leak: the test evaluator no longer chooses the best score column/timestep using held-out test labels. Train diagnostics now record `selected_column`, and test scoring applies that train-selected column to the held-out test report half.
- Added `TRAIN_DIAGNOSTICS` / `--train-diagnostics` wiring to `scripts/evaluate_test.sh` and `eval/test/evaluate.py`.
- Added required metric descriptions to every nonzero metric entry in `scoring/reference.json`.
- Updated `scripts/run.sh` for this runtime pass so it runs only `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`, not method retraining.

## Runtime Results
- `scoring/scores_train.json` and `scoring/scores_test.json` were produced from the job run; the job completed with exit code 0 in about 57 seconds.
- Method sets match exactly across train and test for both experiments: `Loss` and `SimA`.
- CIFAR-10 SimA remains clearly above Loss: train AUC 97.58 vs 91.55, test AUC 96.65 vs 90.74. The SimA train/test AUC gap is -0.93 points.
- CIFAR-100 SimA remains clearly above Loss: train AUC 93.01 vs 84.02, test AUC 93.39 vs 86.74. The SimA train/test AUC gap is +0.38 points.
- No metric is byte-identical across slices except the intentional `queries` constraint, and no benefit metric is saturated at its theoretical ceiling or floor.
- `tpr_at_1_fpr` is the noisiest metric, as expected from the strict low-FPR operating point on 500-example report halves, but it is not saturated and still differentiates methods.

## Runtime Concerns For Next Iteration
- Run `scripts/evaluate_train.sh` before `scripts/evaluate_test.sh` when artifacts contain multiple score columns. The test evaluator intentionally raises if it cannot find a train-selected column for a multi-column method artifact.
- The default glob `outputs/*/attack_scores.npz` can include multiple artifacts with the same experiment and method display name; if their selected columns differ and paths are passed differently between train and test, test may require exact artifact-path diagnostics rather than method-level fallback.
- `tpr_at_1_fpr` may be noisy on very small report halves because the strict FPR point depends on only a few non-member examples. This is still useful as an anti-shortcut metric, but runner results should check for saturation or excessive variance.
