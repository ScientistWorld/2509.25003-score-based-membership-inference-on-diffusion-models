# Experiment Overview

## cifar10_ddpm_membership
Tests the central privacy question on a small-image diffusion benchmark: can a method distinguish images used to train the target generative model from disjoint held-out images drawn from the same dataset? The experiment measures both overall separability and performance at a strict low-false-positive operating point, while also tracking query cost so improvements do not come only from repeated model access.

The packaged evaluator uses a deterministic calibration/test split inside the score artifact so that model-access choices such as timestep selection are made before final metrics are reported. The current reproduction uses a scaled locally trained target because the paper checkpoint and split files were not publicly available.

## cifar100_ddpm_membership
Tests the same privacy question on a more fine-grained small-image diffusion benchmark. This setting checks whether the membership signal persists when the target dataset has many classes and greater visual diversity, while preserving the same balanced member/non-member comparison and query-cost accounting.

The packaged evaluator uses a deterministic calibration/test split inside the score artifact so that model-access choices such as timestep selection are made before final metrics are reported. The current reproduction uses a scaled locally trained target because the paper checkpoint and split files were not publicly available.
