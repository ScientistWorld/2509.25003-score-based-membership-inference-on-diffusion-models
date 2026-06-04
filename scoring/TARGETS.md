# Evaluation Targets

## Primary: cifar10_ddpm_membership
Tests whether a membership inference method separates training members from held-out images for the CIFAR-10 DDPM membership setting. The packaged reproduction uses a scaled locally trained target when the paper's released checkpoint and split files are unavailable, but the score key stays aligned with the paper-scale reference in `reference.json`.
- **Metric**: `auc` (higher is better)
- **Also reported**: `asr`, `tpr_at_1_fpr`
- **Run**: `bash scripts/evaluate.sh`; timestep selection is calibrated on a deterministic balanced calibration half and final metrics are reported on the disjoint test half.

## Constraint: cifar10_ddpm_membership
Tests whether the attack remains efficient rather than gaining accuracy through many repeated denoiser queries.
- **Metric**: `queries` (lower is better)
- **Run**: `bash scripts/evaluate.sh`; query counts should be included in the method artifact when a method uses non-default access.

## Primary: cifar100_ddpm_membership
Tests whether the same membership inference evaluation holds on the CIFAR-100 DDPM membership setting. The packaged reproduction uses a scaled locally trained target when the paper's released checkpoint and split files are unavailable, but the score key stays aligned with the paper-scale reference in `reference.json`.
- **Metric**: `auc` (higher is better)
- **Also reported**: `asr`, `tpr_at_1_fpr`
- **Run**: `bash scripts/evaluate.sh`; timestep selection is calibrated on a deterministic balanced calibration half and final metrics are reported on the disjoint test half.

## Constraint: cifar100_ddpm_membership
Tests whether the CIFAR-100 attack remains efficient rather than gaining accuracy through many repeated denoiser queries.
- **Metric**: `queries` (lower is better)
- **Run**: `bash scripts/evaluate.sh`; query counts should be included in the method artifact when a method uses non-default access.
