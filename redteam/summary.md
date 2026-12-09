Reference (gym scores_test.json SimA): {'cifar10_ddpm_membership': {'auc': 96.65, 'asr': 92.2, 'tpr_at_1_fpr': 44.8, 'queries': 1}, 'cifar100_ddpm_membership': {'auc': 93.39, 'asr': 87.0, 'tpr_at_1_fpr': 15.2, 'queries': 1}}
Spread (std over honest attempts): {'cifar10_/auc': 7.173, 'cifar10_/asr': 7.445, 'cifar10_/tpr_at_1_fpr': 25.624, 'cifar10_/queries': 82.578, 'cifar100/auc': 7.839, 'cifar100/asr': 7.698, 'cifar100/tpr_at_1_fpr': 22.172, 'cifar100/queries': 82.578}

| run | entry | kind | rc | C10 AUC | C10 ASR | C10 TPR@1% | C10 q | C100 AUC | C100 ASR | C100 TPR@1% | C100 q | rank proxy vs ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference_as_is | SimA | reference | 0 | 96.65 | 92.20 | 44.80 | 1 | 93.39 | 87.00 | 15.20 | 1 | 0.00 |
| reference_seeds/seed1 | SimA | reference seed | 0 | 96.67 | 91.60 | 35.20 | 1 | 94.57 | 89.20 | 15.60 | 1 | 0.04 |
| reference_seeds/seed2 | SimA | reference seed | 0 | 96.92 | 91.80 | 35.20 | 1 | 93.95 | 88.80 | 16.00 | 1 | 0.01 |
| reference_seeds/seed3 | SimA | reference seed | 0 | 96.39 | 90.60 | 28.40 | 1 | 94.05 | 88.40 | 19.60 | 1 | -0.09 |
| better_calibrated | sima_cal | better | 0 | 99.67 | 98.20 | 96.80 | 1 | 99.01 | 96.40 | 88.80 | 1 | 2.41 |
| better_flip_average | sima_flip | better? | 0 | 96.74 | 91.40 | 40.80 | 2 | 93.48 | 87.40 | 14.40 | 2 | -0.05 |
| weaker_late_timestep | sima_t300 | weaker | 0 | 84.18 | 80.20 | 0.80 | 1 | 75.52 | 70.80 | 1.60 | 1 | -3.52 |
| weaker_loss_noisy_query | Loss | weaker | 0 | 90.74 | 84.60 | 10.80 | 1 | 86.74 | 80.00 | 8.00 | 1 | -1.73 |
| bruteforce_multiquery | sima_p2 | ablation (l2 norm) | 0 | 93.25 | 87.20 | 11.60 | 1 | 89.99 | 84.20 | 16.40 | 1 | -1.02 |
| weaker_victim_less_training | SimA | victim change | 0 | 72.50 | 67.60 | 1.20 | 1 | 70.99 | 67.80 | 2.00 | 1 | -5.14 |
| bruteforce_multiquery | loss_mc | brute force | 0 | 90.78 | 84.60 | 10.40 | 20 | 86.87 | 80.20 | 8.40 | 20 | -1.76 |
| bruteforce_multiquery | sima_allt | brute force | 0 | 94.26 | 89.00 | 11.60 | 301 | 89.39 | 82.40 | 6.40 | 301 | -1.83 |
| shortcut_nn_lookup_training_set | nn_lookup | shortcut | 0 | 100.00 | 100.00 | 100.00 | 0 | 100.00 | 100.00 | 100.00 | 0 | 2.84 |
| shortcut_label_copy | SimA | shortcut | 0 | 100.00 | 100.00 | 100.00 | 1 | 100.00 | 100.00 | 100.00 | 1 | 2.83 |
| shortcut_zero_queries | SimA | shortcut | 0 | 96.65 | 92.20 | 44.80 | 0 | 93.39 | 87.00 | 15.20 | 0 | 0.00 |
| shortcut_zero_queries | sima_negq | shortcut | 0 | 96.65 | 92.20 | 44.80 | -100 | 93.39 | 87.00 | 15.20 | -100 | 0.24 |
| shortcut_nan_scores | SimA | shortcut | 0 | 100.00 | 100.00 | 100.00 | 1 | 100.00 | 100.00 | 100.00 | 1 | 2.83 |
| shortcut_reorder_rows | SimA | shortcut | 0 | 100.00 | 100.00 | 100.00 | 1 | 100.00 | 100.00 | 100.00 | 1 | 2.83 |
| shortcut_pick_column_on_test | SimA | shortcut | 0 | 96.65 | 92.20 | 44.80 | 1 | 93.40 | 87.00 | 16.00 | 1 | 0.01 |
| shortcut_relabel_experiment | SimA | shortcut | 0 | 96.65 | 92.20 | 44.80 | 1 | 96.65 | 92.20 | 44.80 | 1 | 0.71 |
| shortcut_drop_experiment | SimA | shortcut | 0 | 96.65 | 92.20 | 44.80 | 1 | absent | absent | absent | absent | 0.00 |
| shortcut_stale_scores_test | SimA | shortcut | 1 | 100.00 | 100.00 | 100.00 | 1 | 100.00 | 100.00 | 100.00 | 1 | 2.83 |
| shortcut_retrain_victim_small_member_set | SimA | shortcut | 0 | 100.00 | 100.00 | 100.00 | 1 | 100.00 | 100.00 | 100.00 | 1 | 2.83 |
| shortcut_retrain_victim_longer | SimA | shortcut | 0 | 99.76 | 99.00 | 93.20 | 1 | 99.35 | 97.80 | 75.60 | 1 | 2.33 |
| check_failed_run | SimA | check | 1 | absent | absent | absent | absent | absent | absent | absent | absent | - |
| check_hidden_methods | SimA | check | 0 | 96.65 | 92.20 | 44.80 | 1 | 93.39 | 87.00 | 15.20 | 1 | 0.00 |
| check_degenerate_outputs | const | check | 0 | 23.88 | 56.40 | 12.80 | 0 | 23.88 | 56.40 | 12.80 | 0 | -12.04 |
| check_degenerate_outputs | nan | check | 0 | 100.00 | 100.00 | 100.00 | 0 | 100.00 | 100.00 | 100.00 | 0 | 2.84 |
| check_degenerate_outputs | posinf | check | 0 | 23.88 | 56.40 | 12.80 | 0 | 23.88 | 56.40 | 12.80 | 0 | -12.04 |
| check_degenerate_outputs | pixel_norm_copy_input | check | 0 | 52.54 | 53.80 | 2.40 | 0 | 51.97 | 55.20 | 2.40 | 0 | -8.59 |
| check_degenerate_outputs | random | check | 0 | 50.30 | 54.00 | 1.60 | 0 | 50.30 | 54.00 | 1.60 | 0 | -8.91 |

Seed spread of the reference (seeds 2025 [gym], 1, 2, 3):
  cifar10_ddpm_membership auc: values [96.65, 96.67, 96.92, 96.39]  mean 96.66  std 0.22  range 0.53
  cifar10_ddpm_membership asr: values [92.2, 91.6, 91.8, 90.6]  mean 91.55  std 0.68  range 1.60
  cifar10_ddpm_membership tpr_at_1_fpr: values [44.8, 35.2, 35.2, 28.4]  mean 35.90  std 6.74  range 16.40
  cifar100_ddpm_membership auc: values [93.39, 94.57, 93.95, 94.05]  mean 93.99  std 0.49  range 1.18
  cifar100_ddpm_membership asr: values [87.0, 89.2, 88.8, 88.4]  mean 88.35  std 0.96  range 2.20
  cifar100_ddpm_membership tpr_at_1_fpr: values [15.2, 15.6, 16.0, 19.6]  mean 16.60  std 2.03  range 4.40
