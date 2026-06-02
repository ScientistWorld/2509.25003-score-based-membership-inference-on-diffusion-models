# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 13:23] - core_claim
- Reproduced the central CIFAR-10 DDPM membership inference claim on a scaled but non-trivial balanced split.
- The actual SimA statistic runs end-to-end: query the epsilon-parameterized DDPM at clean candidate images, compute the predicted-noise norm across early timesteps, and threshold lower norms as member evidence.
- Final reproduced scores: SimA AUC 96.91 / ASR 91.55 / TPR@1%FPR 48.20 with one query; one-query Loss baseline AUC 90.41 / ASR 84.00 / TPR@1%FPR 14.50.
- `python validate.py --compare` passes, including method/eval separation checks.

### [2026-06-02 13:20] - method_runs
- Implemented and executed DDPM training, SimA score generation, Loss baseline score generation, and method-agnostic evaluation.
- Packaged scripts, environment files, scoring targets, and documentation for reuse.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require broader target families or additional datasets beyond the core CIFAR-10 DDPM result.
