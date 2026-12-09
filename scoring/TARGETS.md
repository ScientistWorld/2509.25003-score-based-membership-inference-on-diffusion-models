# Evaluation Targets

All targets are scored by `bash scripts/evaluate_test.sh`, which takes no arguments, on each experiment's hidden target. The development-side equivalent is `bash scripts/evaluate.sh` (`scoring/scores.json`) or `bash scripts/evaluate_train.sh` (`scoring/scores_train.json`). Every method on disk (`outputs/*/attack.json`) is scored. A failed method gets the worst value of every metric (`auc 0, asr 50, tpr_at_1_fpr 0, queries 100`).

## Primary: cifar10_ddpm_membership (weight 0.3)
Separate members from held-out images for the CIFAR-10 target trained on 2,500 images.
- **Metric**: `auc` (higher is better)
- **Also scored**: `asr`, `tpr_at_1_fpr` (higher is better)
- **Reference** (hidden test): proposed 97.09 / 91.40 / 48.88; baseline 92.11 / 86.06 / 11.92

## Constraint: cifar10_ddpm_membership
Query cost per candidate image, counted by the evaluator. The budget is 100; exceeding it fails the run.
- **Metric**: `queries` (lower is better)
- **Reference**: 1.0

## Primary: cifar100_ddpm_membership (weight 0.3)
Same task for the CIFAR-100 target trained on 2,500 images.
- **Metric**: `auc` (higher is better)
- **Also scored**: `asr`, `tpr_at_1_fpr`
- **Reference** (hidden test): proposed 92.96 / 86.58 / 19.68; baseline 86.62 / 79.86 / 9.04

## Constraint: cifar100_ddpm_membership
- **Metric**: `queries` (lower is better)
- **Reference**: 1.0

## Primary: cifar10_ddpm_membership_5k (weight 0.2)
Same task for the CIFAR-10 target trained on 5,000 images.
- **Metric**: `auc` (higher is better)
- **Also scored**: `asr`, `tpr_at_1_fpr`
- **Reference** (hidden test): proposed 83.72 / 76.22 / 7.02; baseline 76.55 / 70.96 / 2.94

## Constraint: cifar10_ddpm_membership_5k
- **Metric**: `queries` (lower is better)
- **Reference**: 1.0

## Primary: cifar10_ddpm_membership_10k (weight 0.2)
Same task for the CIFAR-10 target trained on 10,000 images (5,000 + 5,000 candidates scored).
- **Metric**: `auc` (higher is better)
- **Also scored**: `asr`, `tpr_at_1_fpr`
- **Reference** (hidden test): proposed 65.54 / 61.63 / 3.50; baseline 61.68 / 58.64 / 1.88

## Constraint: cifar10_ddpm_membership_10k
- **Metric**: `queries` (lower is better)
- **Reference**: 1.0

## Metric coefficients (all experiments)
`auc` 1.0, `asr` 0.5, `tpr_at_1_fpr` 0.5, `queries` 0.2. `higher_is_better` gives each metric's direction.

## Test noise
`scoring/diagnostics_test.json` reports a paired, stratified bootstrap (500 resamples): per-method std and CI, and pairwise differences.

| experiment | reference bootstrap std, AUC | std, TPR@1%FPR |
|---|---|---|
| C10 2.5k | 0.21 | 5.5 |
| C100 2.5k | 0.36 | 3.4 |
| C10 5k | 0.38 | 1.2 |
| C10 10k | 0.51 | 0.3 |
