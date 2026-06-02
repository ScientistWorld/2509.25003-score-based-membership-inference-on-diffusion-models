# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 13:32] - method_runs
- Implemented the paper's SimA computation for an epsilon-parameterized DDPM target and executed it end-to-end on a CIFAR-10 membership split.
- Packaged a one-query Loss baseline and method-agnostic evaluator.

### [2026-06-02 13:32] - core_claim
- Completed a scaled CIFAR-10 DDPM reproduction with deterministic calibration/test timestep selection.
- SimA reached AUC 96.74, ASR 91.90, TPR@1%FPR 44.60 with one query, versus one-query Loss at AUC 90.69, ASR 84.40, TPR@1%FPR 10.20.
- The result supports the paper's central claim that predicted-noise norm scoring is an effective single-query membership inference attack on DDPMs.
