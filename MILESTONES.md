# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 13:23] - core_claim
- Reproduced the central CIFAR-10 DDPM membership inference claim on a scaled but non-trivial balanced split.
- The actual SimA statistic runs end-to-end: query the epsilon-parameterized DDPM at clean candidate images, compute the predicted-noise norm across early timesteps, and threshold lower norms as member evidence.
- Final reproduced scores after calibration/test evaluation: SimA AUC 96.74 / ASR 91.90 / TPR@1%FPR 44.60 with one query; one-query Loss baseline AUC 90.69 / ASR 84.40 / TPR@1%FPR 10.20.
- `python validate.py --compare` passes, including method/eval separation checks.

### [2026-06-02 13:35] - core_claim
- Audited the continued workspace and confirmed `method/` implements the actual DDPM epsilon-training and SimA predicted-noise norm attack, not a surrogate.
- Fixed oracle timestep selection by selecting timesteps on a deterministic calibration half and reporting final scores on the held-out test half.
- Updated query-count handling so method artifacts can provide explicit query counts, while preserving the one-query SimA/Loss defaults for existing artifacts.

### [2026-06-02 13:20] - method_runs
- Implemented and executed DDPM training, SimA score generation, Loss baseline score generation, and method-agnostic evaluation.
- Packaged scripts, environment files, scoring targets, and documentation for reuse.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require broader target families or additional datasets beyond the core CIFAR-10 DDPM result.
