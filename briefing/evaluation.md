# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **AUC**: area under the ROC curve for member vs non-member classification. Higher is better.
- **ASR**: best balanced attack success rate over all score thresholds, computed as `max_tau 0.5 * (TPR(tau) + 1 - FPR(tau))`. Higher is better.
- **TPR@1%FPR**: maximum true-positive rate achieved while false-positive rate is at most 1%. Higher is better.
- **Queries**: denoiser/model calls per candidate image. Lower is better and is treated as an efficiency constraint.

## Baselines and Targets

The paper-scale reference targets are the CIFAR-10 and CIFAR-100 DDPM membership experiments from Table 1. Reported reference values are stored in `scoring/reference.json` for SimA and diffusion-MIA baselines PIA, SecMI_stat, and Loss. The packaged reproduction uses the same experiment keys for comparability, while run metadata and progress notes document when local target training replaces unavailable released checkpoints/splits at a smaller scale. A random or uninformative attack should be near 50% AUC/ASR and near 1% TPR@1%FPR on balanced splits.

## Evaluation Protocol

Evaluate on balanced splits of CIFAR training images: a member subset used to fit the target DDPM and a disjoint held-out subset from the same source distribution. Candidate methods write per-image membership scores to an `attack_scores.npz` artifact with labels, timestep-indexed score arrays, an experiment name, and query counts when available. Run `bash scripts/evaluate.sh <artifact>` to compute threshold metrics and write `scoring/scores.json`.

The evaluator deterministically splits the score artifact into balanced calibration and held-out test halves. It selects the reporting timestep on calibration AUC, then reports AUC, ASR, and TPR@1%FPR only on the disjoint test half. This avoids using final test labels to choose the timestep.

For fair comparison, keep the dataset, split seed, image resolution, target model family, and member/non-member evaluation counts fixed unless explicitly reporting a scaled variant. Evaluation code must read method outputs and must not regenerate the attack internally.
