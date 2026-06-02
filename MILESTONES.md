# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-02 12:40] - none
- Read the paper and identified the core SimA computation: one-query predicted-noise norm membership scoring over early diffusion timesteps.
- Implemented a runnable CIFAR-10 DDPM target, SimA scoring, one-query Loss baseline scoring, and method-agnostic evaluator.
- Prepared the first GPU job; no method run has completed yet, so the milestone remains `none`.

### [2026-06-02 13:25] - method_runs
- First GPU job completed successfully and wrote `outputs/cifar10_ddpm/attack_scores.npz` plus `scoring/scores.json`.
- SimA ran end-to-end on a trained CIFAR-10 DDPM target and outperformed the one-query Loss baseline, but only weakly: SimA AUC 56.72 versus Loss AUC 52.09.
- This is not yet a strong core-claim reproduction, so the next job attacks EMA weights and increases training/model scale.

### [2026-06-02 14:40] - method_runs
- EMA-weight run on a 1k/1k scaled CIFAR-10 target completed successfully with SimA AUC 100.00 and one query.
- The run is too saturated for a final core-claim benchmark because the one-query Loss baseline also reached AUC 99.998.
- Next iteration keeps EMA scoring but returns to a larger 2.5k/2.5k member split to seek a non-trivial SimA-over-baseline comparison.

### [2026-06-02 15:35] - core_claim
- EMA-weight run on the 2.5k/2.5k CIFAR-10 split completed successfully with a non-saturated one-query baseline.
- SimA reproduced the paper's central effect on the scaled DDPM target: AUC 96.91, ASR 91.55, TPR@1%FPR 48.20, one query.
- The one-query Loss baseline remained strong but clearly lower: AUC 90.41, ASR 84.00, TPR@1%FPR 14.50.

## Stop Justification
- Reached `core_claim` with a reusable environment, validated scores, method code, baseline scoring, documentation, and final reproduction script. Full paper-scale CIFAR-10 and ImageNet/LDM experiments remain out of scope because the released checkpoints/splits are unavailable and the reproduced scaled setting already demonstrates the central claim.
