# Research Direction

## Research Problem
This benchmark studies membership inference for image diffusion models. The central question is how much privacy leakage can be extracted from a trained diffusion model's denoising behavior when deciding whether a candidate image was part of the target model's training set.

## Core Contribution Scope
Work should remain in the family of diffusion-model membership inference attacks that use denoiser outputs, diffusion timesteps, or closely related score/noise estimates as the evidence source. The goal is to improve membership scoring and threshold behavior under the same target model and data conditions.

## Approach Scope
A scientist may change the membership statistic, timestep selection, score normalization, threshold calibration, or combine multiple denoiser-derived signals. They may implement additional diffusion-MIA baselines or ablations as long as outputs remain compatible with `scripts/evaluate.sh` and query count is reported.

## Out of Bounds
- Replacing the problem with image classification, nearest-neighbor lookup against the full training set, or data provenance metadata checks.
- Changing the victim model architecture or training data to create a target with easier membership leakage.
- Using external labeled member/non-member data beyond the packaged split.
- Reporting only high-query attacks while omitting the query cost.
