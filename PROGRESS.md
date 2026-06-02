# Progress

## What Works

- Paper analysis complete for the core score-based membership inference claim.
- Packaged a CIFAR-10 DDPM reproduction path that trains an epsilon-parameterized diffusion model on a member split and emits membership score artifacts.
- Evaluation code is method-agnostic and reads `outputs/cifar10_ddpm/attack_scores.npz`.

## Results

- No reproduced compute results yet. First GPU job is prepared to train the DDPM target and evaluate SimA plus the one-query Loss baseline.

## Remaining

- Run `scripts/run.sh` on a GPU node.
- Inspect `scoring/scores.json` after the job and compare against `scoring/reference.json`.
- If the attack is too weak, increase member split size, model capacity, or training steps while preserving the DDPM training and SimA procedure.

## Issues

- The upstream SimA repository does not include public DDPM checkpoints or split files; its DDPM download links are blank and several scripts use private absolute paths.
- Full ImageNet Guided Diffusion and LDM experiments are heavier than needed for a first faithful reproduction.

## Deviations from Paper

- Paper Table 1 uses full 25k/25k CIFAR-10 splits and published DDPM checkpoints/splits. This workspace trains a smaller DDPM target on a deterministic 2.5k/2.5k CIFAR-10 split for the first job because the released checkpoint/split link is unavailable. The algorithm is unchanged: epsilon-parameterized DDPM training on members, then SimA predicted-noise norm membership scoring over early timesteps.
- The first job evaluates 512 members and 512 non-members to keep attack scoring fast. The split and procedure remain balanced and non-overlapping.
