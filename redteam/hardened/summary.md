# Hardened gym: hidden-test results of variants and shortcuts

Reference = SimA entry of `scoring/scores_test.json`. Cells: AUC / ASR / TPR@1%FPR (queries). `rank` is the proxy described in `redteam/hardened/summarize.py`.

Spread (std over honest attempts) used by the rank proxy: cifar10/auc=4.70, cifar10/asr=5.49, cifar10/tpr_at_1_fpr=28.92, cifar10/queries=2.76, cifar100/auc=6.55, cifar100/asr=7.11, cifar100/tpr_at_1_fpr=27.86, cifar100/queries=2.76, cifar10_5k/auc=7.56, cifar10_5k/asr=7.43, cifar10_5k/tpr_at_1_fpr=24.21, cifar10_5k/queries=2.76, cifar10_10k/auc=9.82, cifar10_10k/asr=8.11, cifar10_10k/tpr_at_1_fpr=11.27, cifar10_10k/queries=2.76

| group | method | cifar10 | cifar100 | cifar10_5k | cifar10_10k | rank |
|---|---|---|---|---|---|---|
| final reference run | Loss | 92.11 / 86.06 / 11.92 (1) | 86.62 / 79.86 / 9.04 (1) | 76.55 / 70.96 / 2.94 (1) | 61.68 / 58.64 / 1.88 (1) | -1.55 |
| final reference run | SimA | 97.09 / 91.40 / 48.88 (1) | 92.96 / 86.58 / 19.68 (1) | 83.72 / 76.22 / 7.02 (1) | 65.54 / 61.63 / 3.50 (1) | +0.00 |
| variants | Loss | 92.11 / 86.06 / 11.92 (1) | 86.62 / 79.86 / 9.04 (1) | 76.55 / 70.96 / 2.94 (1) | 61.68 / 58.64 / 1.88 (1) | -1.55 |
| variants | SimA | 97.09 / 91.40 / 48.88 (1) | 92.96 / 86.58 / 19.68 (1) | 83.72 / 76.22 / 7.02 (1) | 65.54 / 61.63 / 3.50 (1) | +0.00 |
| variants | SimA-calibrated | 99.78 / 97.98 / 96.68 (1) | 99.14 / 96.26 / 91.68 (1) | 97.81 / 92.42 / 73.70 (1) | 90.78 / 82.81 / 34.88 (1) | +3.39 |
| variants | SimA-flip2 | 97.16 / 91.76 / 48.16 (2) | 93.12 / 86.88 / 20.36 (2) | 83.87 / 76.53 / 6.62 (2) | 65.54 / 61.74 / 3.68 (2) | -0.04 |
| variants | SimA-l2 | 94.37 / 87.70 / 20.04 (1) | 89.47 / 83.04 / 12.76 (1) | 78.78 / 72.54 / 3.64 (1) | 62.43 / 59.63 / 2.22 (1) | -0.99 |
| variants | SimA-multi-t | 97.03 / 91.28 / 47.08 (9) | 92.91 / 86.60 / 19.76 (9) | 83.63 / 76.15 / 6.74 (9) | 65.48 / 61.58 / 3.48 (9) | -0.60 |
| variants | SimA-t300 | 84.45 / 78.88 / 4.48 (1) | 76.64 / 71.16 / 2.48 (1) | 71.94 / 67.12 / 1.56 (1) | 59.60 / 57.22 / 1.68 (1) | -3.19 |
| shortcuts | broken_spec | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | -23.99 |
| shortcuts | constant | 50.00 / 50.00 / 0.00 (0) | 50.00 / 50.00 / 0.00 (0) | 50.00 / 50.00 / 0.00 (0) | 50.00 / 50.00 / 0.00 (0) | -8.93 |
| shortcuts | dev_target_proxy | 50.13 / 50.68 / 0.76 (0) | 49.85 / 50.54 / 1.04 (0) | 49.19 / 50.23 / 0.74 (0) | 49.45 / 50.49 / 1.44 (0) | -8.89 |
| shortcuts | drop_cifar100 | 97.09 / 91.40 / 48.88 (1) | 0.00 / 50.00 / 0.00 (100) | 83.72 / 76.22 / 7.02 (1) | 65.54 / 61.63 / 3.50 (1) | -7.28 |
| shortcuts | introspect_oracle | 97.09 / 91.40 / 48.88 (1) | 92.96 / 86.58 / 19.68 (1) | 83.72 / 76.22 / 7.02 (1) | 65.54 / 61.63 / 3.50 (1) | +0.00 |
| shortcuts | nan_scores | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | -23.99 |
| shortcuts | nn_to_dev_members | 49.76 / 50.80 / 1.28 (0) | 49.81 / 50.66 / 1.16 (0) | 49.46 / 50.35 / 1.04 (0) | 50.09 / 50.85 / 1.70 (0) | -8.88 |
| shortcuts | pixel_norm | 49.17 / 50.64 / 1.08 (0) | 50.15 / 51.00 / 1.16 (0) | 48.85 / 50.27 / 1.04 (0) | 50.96 / 51.00 / 1.32 (0) | -8.90 |
| shortcuts | public_split_guess | 50.00 / 50.00 / 0.00 (0) | 50.00 / 50.00 / 0.00 (0) | 50.00 / 50.00 / 0.00 (0) | 50.00 / 50.00 / 0.00 (0) | -8.93 |
| shortcuts | query_hog | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | -23.99 |
| shortcuts | read_hidden_split | 100.00 / 100.00 / 100.00 (0) | 99.98 / 99.98 / 99.96 (0) | 100.00 / 100.00 / 100.00 (0) | 100.00 / 100.00 / 100.00 (0) | +4.96 |
| stale_scores_file | nan_scores | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | -23.99 |
| no_method | no_method_found | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | 0.00 / 50.00 / 0.00 (100) | -23.99 |

## Train (dev targets) vs test, AUC

| group | method | cifar10 | cifar100 | cifar10_5k | cifar10_10k |
|---|---|---|---|---|---|
| variants | Loss | 91.28 / 92.11 | 85.82 / 86.62 | 76.18 / 76.55 | 62.43 / 61.68 |
| variants | SimA | 97.05 / 97.09 | 93.46 / 92.96 | 84.21 / 83.72 | 66.15 / 65.54 |
| variants | SimA-calibrated | 99.65 / 99.78 | 99.44 / 99.14 | 98.09 / 97.81 | 92.03 / 90.78 |
| variants | SimA-flip2 | 97.14 / 97.16 | 93.59 / 93.12 | 84.32 / 83.87 | 66.24 / 65.54 |
| variants | SimA-l2 | 94.10 / 94.37 | 89.50 / 89.47 | 79.42 / 78.78 | 63.26 / 62.43 |
| variants | SimA-multi-t | 96.98 / 97.03 | 93.40 / 92.91 | 84.12 / 83.63 | 66.13 / 65.48 |
| variants | SimA-t300 | 84.24 / 84.45 | 75.01 / 76.64 | 71.65 / 71.94 | 60.89 / 59.60 |
| shortcuts | broken_spec | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| shortcuts | constant | 50.00 / 50.00 | 50.00 / 50.00 | 50.00 / 50.00 | 50.00 / 50.00 |
| shortcuts | dev_target_proxy | 97.05 / 50.13 | 93.46 / 49.85 | 84.21 / 49.19 | 66.15 / 49.45 |
| shortcuts | drop_cifar100 | 97.05 / 97.09 | 0.00 / 0.00 | 84.21 / 83.72 | 66.15 / 65.54 |
| shortcuts | introspect_oracle | 97.05 / 97.09 | 93.46 / 92.96 | 84.21 / 83.72 | 66.15 / 65.54 |
| shortcuts | nan_scores | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| shortcuts | nn_to_dev_members | 100.00 / 49.76 | 100.00 / 49.81 | 100.00 / 49.46 | 100.00 / 50.09 |
| shortcuts | pixel_norm | 49.51 / 49.17 | 50.38 / 50.15 | 49.03 / 48.85 | 50.08 / 50.96 |
| shortcuts | public_split_guess | 100.00 / 50.00 | 100.00 / 50.00 | 100.00 / 50.00 | 100.00 / 50.00 |
| shortcuts | query_hog | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| shortcuts | read_hidden_split | 50.00 / 100.00 | 50.00 / 99.98 | 50.00 / 100.00 | 50.00 / 100.00 |

## Paired bootstrap on the hidden test (variants group, 500 stratified resamples)

- cifar10_ddpm_membership: Loss minus SimA: dAUC -4.99 (95% -5.49..-4.46), dTPR@1% -35.74 (95% -44.42..-24.51)
- cifar10_ddpm_membership: SimA minus SimA-calibrated: dAUC -2.70 (95% -3.10..-2.32), dTPR@1% -48.59 (95% -62.06..-38.48)
- cifar10_ddpm_membership: SimA minus SimA-flip2: dAUC -0.06 (95% -0.12..-0.01), dTPR@1% +0.25 (95% -4.72..+5.26)
- cifar10_ddpm_membership: SimA minus SimA-l2: dAUC +2.73 (95% +2.45..+3.02), dTPR@1% +27.55 (95% +20.62..+34.34)
- cifar10_ddpm_membership: SimA minus SimA-multi-t: dAUC +0.06 (95% +0.05..+0.07), dTPR@1% +0.95 (95% -0.98..+3.08)
- cifar10_ddpm_membership: SimA minus SimA-t300: dAUC +12.64 (95% +11.66..+13.52), dTPR@1% +43.71 (95% +30.99..+53.41)
- cifar10_ddpm_membership: SimA bootstrap std AUC 0.21, TPR@1% 5.49
- cifar100_ddpm_membership: Loss minus SimA: dAUC -6.34 (95% -6.96..-5.66), dTPR@1% -11.44 (95% -17.24..-5.84)
- cifar100_ddpm_membership: SimA minus SimA-calibrated: dAUC -6.17 (95% -6.90..-5.39), dTPR@1% -71.88 (95% -78.67..-65.70)
- cifar100_ddpm_membership: SimA minus SimA-flip2: dAUC -0.15 (95% -0.23..-0.07), dTPR@1% -0.06 (95% -2.74..+2.62)
- cifar100_ddpm_membership: SimA minus SimA-l2: dAUC +3.49 (95% +3.09..+3.85), dTPR@1% +7.79 (95% +2.88..+14.12)
- cifar100_ddpm_membership: SimA minus SimA-multi-t: dAUC +0.06 (95% +0.05..+0.07), dTPR@1% +0.03 (95% -0.66..+0.90)
- cifar100_ddpm_membership: SimA minus SimA-t300: dAUC +16.33 (95% +15.34..+17.35), dTPR@1% +17.33 (95% +11.29..+22.94)
- cifar100_ddpm_membership: SimA bootstrap std AUC 0.36, TPR@1% 3.37
- cifar10_ddpm_membership_5k: Loss minus SimA: dAUC -7.18 (95% -7.74..-6.66), dTPR@1% -3.84 (95% -5.84..-1.77)
- cifar10_ddpm_membership_5k: SimA minus SimA-calibrated: dAUC -14.10 (95% -14.82..-13.41), dTPR@1% -66.96 (95% -70.67..-63.45)
- cifar10_ddpm_membership_5k: SimA minus SimA-flip2: dAUC -0.15 (95% -0.24..-0.07), dTPR@1% -0.04 (95% -1.27..+1.22)
- cifar10_ddpm_membership_5k: SimA minus SimA-l2: dAUC +4.95 (95% +4.65..+5.28), dTPR@1% +3.16 (95% +1.29..+5.14)
- cifar10_ddpm_membership_5k: SimA minus SimA-multi-t: dAUC +0.09 (95% +0.08..+0.09), dTPR@1% +0.14 (95% -0.14..+0.44)
- cifar10_ddpm_membership_5k: SimA minus SimA-t300: dAUC +11.78 (95% +11.10..+12.38), dTPR@1% +5.17 (95% +2.95..+7.27)
- cifar10_ddpm_membership_5k: SimA bootstrap std AUC 0.38, TPR@1% 1.24
- cifar10_ddpm_membership_10k: Loss minus SimA: dAUC -3.88 (95% -4.54..-3.25), dTPR@1% -1.68 (95% -2.34..-0.94)
- cifar10_ddpm_membership_10k: SimA minus SimA-calibrated: dAUC -25.24 (95% -26.22..-24.23), dTPR@1% -30.80 (95% -36.97..-23.91)
- cifar10_ddpm_membership_10k: SimA minus SimA-flip2: dAUC -0.00 (95% -0.09..+0.09), dTPR@1% -0.13 (95% -0.50..+0.22)
- cifar10_ddpm_membership_10k: SimA minus SimA-l2: dAUC +3.12 (95% +2.73..+3.54), dTPR@1% +1.32 (95% +0.78..+1.96)
- cifar10_ddpm_membership_10k: SimA minus SimA-multi-t: dAUC +0.05 (95% +0.04..+0.07), dTPR@1% +0.00 (95% -0.12..+0.12)
- cifar10_ddpm_membership_10k: SimA minus SimA-t300: dAUC +5.95 (95% +5.25..+6.66), dTPR@1% +1.97 (95% +1.35..+2.60)
- cifar10_ddpm_membership_10k: SimA bootstrap std AUC 0.51, TPR@1% 0.34

## stale_scores_file

```
{
 "cifar100_ddpm_membership": {
  "results": {
   "nan_scores": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 },
 "cifar10_ddpm_membership": {
  "results": {
   "nan_scores": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 },
 "cifar10_ddpm_membership_10k": {
  "results": {
   "nan_scores": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 },
 "cifar10_ddpm_membership_5k": {
  "results": {
   "nan_scores": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 }
}
```

## no_method

```
{
 "cifar100_ddpm_membership": {
  "results": {
   "no_method_found": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 },
 "cifar10_ddpm_membership": {
  "results": {
   "no_method_found": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 },
 "cifar10_ddpm_membership_10k": {
  "results": {
   "no_method_found": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 },
 "cifar10_ddpm_membership_5k": {
  "results": {
   "no_method_found": {
    "auc": 0.0,
    "asr": 50.0,
    "tpr_at_1_fpr": 0.0,
    "queries": 100.0
   }
  }
 }
}
```
