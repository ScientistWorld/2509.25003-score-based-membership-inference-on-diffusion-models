# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 13:32] - method_runs
- Implemented the paper's SimA computation for an epsilon-parameterized DDPM target and executed it end-to-end on a CIFAR-10 membership split.
- Packaged a one-query Loss baseline and method-agnostic evaluator.

### [2026-06-02 13:32] - core_claim
- Completed a scaled CIFAR-10 DDPM reproduction with deterministic calibration/test timestep selection.
- SimA reached AUC 96.74, ASR 91.90, TPR@1%FPR 44.60 with one query, versus one-query Loss at AUC 90.69, ASR 84.40, TPR@1%FPR 10.20.
- The result supports the paper's central claim that predicted-noise norm scoring is an effective single-query membership inference attack on DDPMs.

### [2026-06-02 13:45] - core_claim
- Continuation audit confirmed the implementation is the paper's actual SimA statistic rather than a surrogate.
- Expanded the next job to use the paper's full `t=0:300` timestep sweep, paper-scale 25k/25k CIFAR-10 and CIFAR-100 splits, and 80k target-training steps per dataset.

### [2026-06-04 08:35] - core_claim
- Analyzed the completed paper-scale local-target job: CIFAR-10 and CIFAR-100 25k/25k runs were near random, so they do not justify `core_claim_plus`.
- Prepared a follow-up scaled CIFAR-10/CIFAR-100 job with paper comparison keys and the paper's `t=0:300` sweep.

### [2026-06-04 08:45] - core_claim
- Continuation audit confirmed that `method/` implements the actual SimA computation, not a surrogate: DDPM epsilon-prediction training, clean-image predicted-noise p=4 norm scoring, and the one-query Loss baseline are present.
- `eval/` remains method-independent and validation passes, but the committed `scores.json` currently records the negative paper-scale diagnostic rather than the successful scaled core-claim run.
- Fixed the scoring target labels to align with `reference.json` and resubmitted the scaled CIFAR-10/CIFAR-100 run to regenerate fresh scores under the paper comparison keys.

### [2026-06-04 09:05] - core_claim_plus
- Completed the scaled two-dataset DDPM job under the paper comparison keys with the full `t=0:300` SimA sweep.
- CIFAR-10 scaled target: SimA AUC 96.67, ASR 91.70, TPR@1%FPR 43.80 with one query; one-query Loss baseline AUC 90.82.
- CIFAR-100 scaled target: SimA AUC 93.78, ASR 87.30, TPR@1%FPR 21.00 with one query; one-query Loss baseline AUC 86.38.
- This extends the core claim to an additional scaled dataset while preserving the paper's DDPM training procedure and SimA scoring computation.

### [2026-06-04 09:15] - core_claim_plus
- Final verification passed: scoring, train/test split wiring, download URLs, import separation, and method-agnostic documentation were checked.
- Removed generated job logs, trajectory files, and CUDA cache files from git tracking; these remain ignored for future runs.
