# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The claimed milestone is justified: the implementation trains an epsilon-parameterized DDPM target, writes method-produced membership score artifacts, and evaluates the paper's reported CIFAR-10 and CIFAR-100 DDPM membership experiments with SimA and the one-query Loss baseline.

Validation passed with `python validate.py --compare`. The reproduced SimA scores are above the one-query Loss baseline on both scored experiments:

- `cifar10_ddpm_membership`: SimA AUC 96.67 vs Loss AUC 90.82.
- `cifar100_ddpm_membership`: SimA AUC 93.78 vs Loss AUC 86.38.

## Issues Found

- **Minor: generated artifacts were tracked.** Old `jobs/`, `trajectory/`, and `.nv/ComputeCache` files were present in git tracking even though they are generated logs/cache artifacts and should not ship with the gym.
- **Known limitation: scaled target training.** The paper's released DDPM checkpoints and split files were not available through the upstream repository, so the reproduction uses locally trained scaled CIFAR targets. This is already documented in `PROGRESS.md`, `TARGETS.md`, and experiment metadata.

No critical issues were found in method correctness, scoring, problem/solution separation, download portability, or train/test evaluation wiring.

## Fixes Applied

- Removed generated `jobs/`, `trajectory/`, and `.nv/ComputeCache` files from git tracking.
- Added `.nv/` to `.gitignore` so CUDA cache files stay untracked.
- Verified both CIFAR download URLs with `curl -I -L --max-time 15`; both resolved with HTTP 200.
- Re-ran `bash -n` over scripts and `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. The method-agnostic files describe the membership-inference task, fixed data/model conditions, metrics, constraints, and direction without leaking the paper's scoring statistic. Evaluation code reads score artifacts and does not import from `method/`; train/test evaluators are wired separately and score the same discovered method keys.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled locally trained CIFAR DDPM targets replace unavailable released paper checkpoints and splits.
