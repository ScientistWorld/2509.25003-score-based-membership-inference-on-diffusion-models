# Progress

## What Works

- Paper analysis complete for the core score-based membership inference claim.
- Packaged a CIFAR-10 DDPM reproduction path that trains an epsilon-parameterized diffusion model on a member split and emits membership score artifacts.
- Evaluation code is method-agnostic and reads `outputs/cifar10_ddpm/attack_scores.npz`.
- The first GPU job executed the actual SimA computation end-to-end and produced reusable scores.

## Results

- First scaled CIFAR-10 DDPM run, 2.5k members / 2.5k non-members, 12k training steps, 512 evaluation members and 512 non-members:
  - SimA: AUC 56.72, ASR 55.66, TPR@1%FPR 2.34, best timestep 80, one query.
  - Loss baseline: AUC 52.09, ASR 53.42, TPR@1%FPR 1.56, best timestep 150, one query.
- EMA run, 1k members / 1k non-members, 40k training steps, 1k evaluation members and 1k non-members:
  - SimA: AUC 100.00, ASR 100.00, TPR@1%FPR 100.00, one query.
  - Loss baseline: AUC 99.998, ASR 99.85, TPR@1%FPR 100.00, one query.
- Paper Table 1 reports CIFAR-10 DDPM SimA AUC 90.45 and Loss AUC 84.73 on the full released target. The first scaled run verifies execution and a small SimA advantage but is too weak; the 1k/1k EMA run is too saturated because the baseline is also essentially perfect. Neither is a good stopping point for `core_claim`.

## Remaining

- Run the next GPU job with EMA checkpoint scoring, 2.5k members / 2.5k non-members, 40k training steps, and a wider target model.
- Inspect whether SimA separates members from non-members while avoiding a saturated one-query Loss baseline.
- If the attack remains weak, diagnose training loss/checkpoint behavior and either continue training from checkpoint or adjust scale while preserving the DDPM and SimA procedure.

## Issues

- The upstream SimA repository does not include public DDPM checkpoints or split files; its DDPM download links are blank and several scripts use private absolute paths.
- Full ImageNet Guided Diffusion and LDM experiments are heavier than needed for a first faithful reproduction.

## Deviations from Paper

- Paper Table 1 uses full 25k/25k CIFAR-10 splits and published DDPM checkpoints/splits. This workspace trains a smaller DDPM target on a deterministic 2.5k/2.5k CIFAR-10 split for the first job because the released checkpoint/split link is unavailable. The algorithm is unchanged: epsilon-parameterized DDPM training on members, then SimA predicted-noise norm membership scoring over early timesteps.
- The first job evaluates 512 members and 512 non-members to keep attack scoring fast. The split and procedure remain balanced and non-overlapping.
- The 1k/1k EMA job intentionally increased memorization to verify the attack path, but it made the baseline too strong for a meaningful final benchmark.
- The next job keeps the stronger model and EMA attack while returning to the 2.5k/2.5k split to reduce saturation. This changes only data/model scale, not the training or attack procedure.
