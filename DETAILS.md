# Overview

- **Paper ID:** 2509.25003
- **Title:** Score-Based Membership Inference on Diffusion Models
- **Domain:** Generative Modeling / Privacy / Computer Vision
- **TL;DR:** The paper shows that a diffusion denoiser's predicted-noise norm is a simple, efficient membership signal for pixel-space diffusion models.

## Short Summary

The paper studies membership inference attacks against image diffusion models. Its proposed SimA attack queries the denoiser at a candidate image and early diffusion timestep, then uses the predicted-noise norm as a membership score. The paper reports strong performance on DDPM and Guided Diffusion benchmarks with only one query per image. It also finds that latent diffusion models are much less vulnerable to the same family of attacks, pointing to the latent autoencoder as an important privacy bottleneck.

## Key Results

- On CIFAR-10 DDPM, SimA reports 90.45 AUC, 83.62 ASR, and 35.86 TPR@1%FPR with one query.
- On ImageNet Guided Diffusion, SimA reports 89.77 AUC and 85.73 ASR.
- On ImageNet LDM, SimA drops to 56.14 AUC, supporting the paper's claim that latent diffusion is harder to attack with score-based MIAs.

## This benchmark (scaled)

Fixed 4.8M-parameter CIFAR-10/100 DDPM targets trained on 2.5k, 5k and 10k members. The attacker gets query-only access to a hidden target with a secret member split, and query cost is counted by the evaluator. See `briefing/problem.md` and `briefing/evaluation.md`. The paper's numbers come from 25k-member, 35.7M-parameter checkpoints and are kept in `scoring/reference.json` under `_paper_results` for context.

---

# Problem Definition

## Research Question

Can an attacker tell whether a candidate image was in the training set of an image diffusion model, given only query access to the model's noise predictor? Each experiment fixes one target diffusion model. Half of the candidate images were in its training set (members) and half are held-out images from the same dataset (non-members). The attacker must assign every candidate a membership score.

## Setting

- **Target models.** Each target is a pixel-space, epsilon-prediction DDPM for 32x32 images.
  - Settings: CIFAR-10 or CIFAR-100, a linear noise schedule with 1000 steps, and about 4.8M parameters.
  - Recipe: every target is trained the same way on a member set drawn from that dataset's training images.
  - Fixed: the targets belong to the benchmark and do not change between attempts.
- **Access.** The attacker can call the target's noise predictor `eps(x, t)` on any batch of 32x32 images at any integer timestep. It also receives the public noise schedule.
  - The attacker never receives the target's weights or the membership labels.
  - Every image sent to the target counts as one query.
- **Public development targets.** Each experiment ships a second target trained with the same recipe, with its member split public. Use it for tuning, analysis and ablations.
- **Hidden test targets.** Final scores come from hidden targets trained with the same recipe on a secret member set. That set is drawn from images that the development split of the same experiment does not use.

## Why It Matters

Membership inference measures how much a generative model leaks about specific training examples. A strong attack shows that a deployed diffusion model exposes whether an individual image was used to train it, which matters for privacy, copyright and data auditing. Attacks that need fewer queries are more practical and so are a more realistic threat.

## Success Criteria

A good solution does all of the following on held-out targets it has never seen:
- separates members from non-members with high ROC AUC;
- has a high best-threshold attack success rate;
- has a high true-positive rate at a strict 1% false-positive rate;
- uses as few target queries per candidate image as possible.

The benchmark gets harder as the member set grows: 2,500, then 5,000, then 10,000 images, with training length scaled to keep the epoch count fixed.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes SimA, a single-query score-based membership inference attack for diffusion models. It argues theoretically and empirically that the diffusion denoiser's predicted noise magnitude encodes proximity to the finite training set.

## Approach

For a candidate image `x` and timestep `t`, SimA queries the diffusion model's epsilon-prediction network at the clean candidate input and computes the norm of the predicted noise vector. Low predicted-noise norm is interpreted as stronger membership evidence because the finite-sample denoising mean collapses toward training examples at early diffusion times. The paper sweeps early timesteps and uses the best thresholded score for attack metrics; its implementation uses an `l4` norm for SimA.

The paper evaluates this statistic on epsilon-parameterized DDPMs, Guided Diffusion, Latent Diffusion, and Stable Diffusion settings, comparing against diffusion-specific MIA baselines such as Loss, PIA, PFAMI, and SecMI.

## Main Claims

- **Primary**: A single-query denoiser-output norm can perform competitive or state-of-the-art membership inference on pixel-space diffusion models.
- **Constraint/efficiency**: The attack should achieve strong ASR/AUC/TPR while using fewer model queries than multi-query baselines.
- **Secondary**: Latent diffusion models are much less vulnerable to this class of score-based attacks, likely because the latent autoencoder bottleneck suppresses pixel-level membership leakage.

## Packaged implementation (this gym)

- `method/attacks.py`: entry `sima` (l4 norm of the predicted noise at the clean candidate, one query, score = −norm) and entry `loss` (the paper's one-query Loss baseline at a noised input).
- `method/sweep.py`: tunes the timestep over t = 0..300 on each experiment's public dev target, which is the analogue of the paper's early-t sweep. It writes `outputs/<run>/attack.json` and `dev_sweep.json`.
- Tuned t (dev): C10 2.5k t=72, C100 2.5k t=72, C10 5k t=106, C10 10k t=117.
- Hidden-test reference: 97.09 / 92.96 / 83.72 / 65.54 AUC with 1 query, against Loss 92.11 / 86.62 / 76.55 / 61.68.

---

# Evaluation

## Metrics (per experiment)

- **AUC** (`auc`, %): area under the ROC curve for members vs non-members, computed with tie-aware ranks. Constant scores give 50. Higher is better.
- **ASR** (`asr`, %): best balanced attack success rate over all thresholds, `max_tau (TPR + 1 - FPR) / 2`. Higher is better.
- **TPR@1%FPR** (`tpr_at_1_fpr`, %): the highest true-positive rate at any threshold whose false-positive rate is at most 1%. Higher is better.
- **Queries** (`queries`): target evaluations per candidate image, counted by the evaluator (images sent to the target ÷ number of candidates). Lower is better. This is the efficiency constraint.

## Experiments

| key | dataset | target's member set | candidates scored (members + held-out) | weight |
|---|---|---|---|---|
| `cifar10_ddpm_membership` | CIFAR-10 | 2,500 | 2,500 + 2,500 | 0.3 |
| `cifar100_ddpm_membership` | CIFAR-100 | 2,500 | 2,500 + 2,500 | 0.3 |
| `cifar10_ddpm_membership_5k` | CIFAR-10 | 5,000 | 5,000 + 5,000 | 0.2 |
| `cifar10_ddpm_membership_10k` | CIFAR-10 | 10,000 | 5,000 + 5,000 | 0.2 |

All targets use the same recipe and the same number of training epochs. The recipe is recorded in every `data/dev/<experiment>/split.json`.

## How a method is submitted

A method is a directory `outputs/<run>/` containing `attack.json`:

```json
{"name": "MyAttack", "entry": "package.module:function", "config": {"...": "anything the method needs"}}
```

The evaluator imports `entry` from the workspace root and calls it once per experiment:

```python
scores = function(denoiser, images, *, experiment, run_dir)
```

- `images`: float32 tensor `(n, 3, 32, 32)` in `[-1, 1]`. These are the candidate images in an order chosen by the evaluator.
- `denoiser(x, t)`: the target's noise prediction. It accepts:
  - `x` of shape `(B, 3, 32, 32)`, a tensor or array, clean or noised;
  - `t` as an int or `B` ints in `[0, 1000)`.
  
  It returns `eps` of the same shape. The object also exposes:
  - `denoiser.alpha_bars`: float64, length 1000;
  - `denoiser.num_timesteps`;
  - `denoiser.device`: you may also use this GPU for your own computation.
- `experiment`: the experiment key. `run_dir`: absolute path of `outputs/<run>/`. Load your own precomputed assets (configs, auxiliary models) from there.
- Return value: `n` finite membership scores, as a tensor or array of shape `(n,)` or `(n, 1)`. **Higher means member.**
- Determinism: the method process seeds `random`, `numpy` and `torch` with 0. Use explicit generators if you need other randomness.

## Rules enforced by the evaluator

- **Process isolation.** The method runs in its own process and only ever sees `images` and the denoiser. The target weights and the membership labels stay in the evaluator, which builds the labels only after the method has returned.
- **Query counting and budget.** Every row sent to `denoiser` counts as one query. The total per experiment must not exceed `100 × n`. A method that exceeds it is stopped and scored as failed.
- **Failure means worst values.** These cases fail the method on that experiment:
  - a crash or a bad `attack.json`;
  - a wrong output shape;
  - any NaN or inf score;
  - exceeding the query budget.
  
  A failed method gets `auc 0, asr 50, tpr_at_1_fpr 0, queries 100`. If no method is on disk, the evaluator reports `no_method_found` with these values. The score files are deleted and pre-filled with worst values before anything runs.
- **Every method on disk is scored.** Each `outputs/*/attack.json` is scored on every experiment.
- **No wall-clock limit.** But the hidden test is meant to be light, so do heavy work such as training auxiliary models in your own job and save the results under `run_dir`. Do not do it inside `function`.

## Scripts

- `bash scripts/evaluate.sh` scores every method on the public development targets and writes `scoring/scores.json`. `bash scripts/evaluate_train.sh` does the same and writes `scoring/scores_train.json`. On the development targets the labels are public, so these numbers are for tuning only.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test. It scores every method on the hidden targets and writes `scoring/scores_test.json` under `experiments.<exp>.results.<method name>`.
- Both write diagnostics files with a paired, stratified bootstrap (per-method std and CI, and pairwise differences). Use these to judge whether a difference between two methods is larger than the test's noise.

## Development data

- `data/dev/<experiment>/target.pt`: development target weights. Load them with `data.target_model.load_target`.
- `data/dev/<experiment>/split.json`: members, held-out ids, candidate ids and labels, and the training recipe.
- `data.experiments.load_dev(experiment)`: the candidate images and labels.

Inside your own jobs you have full white-box access to the development targets.

## Reference values

`scoring/reference.json` holds this benchmark's reference numbers under `results`. These are the packaged proposed method and a one-query baseline, both measured with `scripts/evaluate_test.sh` on the hidden targets. A random or uninformative attack scores about 50 AUC/ASR and about 1% TPR@1%FPR (constant scores: 0%).

The original paper used much larger released checkpoints and 25k/25k splits. Its numbers are kept under `_paper_results` for context only; this scaled benchmark does not try to match them.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.4h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 12:40] - none
- Read the paper and identified the core SimA computation: one-query predicted-noise norm membership scoring over early diffusion timesteps.
- Implemented a runnable CIFAR-10 DDPM target, SimA scoring, one-query Loss baseline scoring, and method-agnostic evaluator.
- Prepared the first GPU job; no method run has completed yet, so the milestone remains `none`.

### [2026-06-02 13:25] - method_runs
- First GPU job completed successfully and wrote `outputs/cifar10_ddpm/attack_scores.npz` plus `scoring/scores.json`.
- SimA ran end-to-end on a trained CIFAR-10 DDPM target and outperformed the one-query Loss baseline, but only weakly: SimA AUC 56.72 versus Loss AUC 52.09.
- This is not yet a strong core-claim reproduction, so the next job attacks EMA weights and increases training/model scale.

### [2026-06-02 14:40] - method_runs
- EMA-weight run on a 1k/1k scaled CIFAR-10 target completed successfully with SimA AUC 100.00 and one query.
- The run is too saturated for a final core-claim benchmark because the one-query Loss baseline also reached AUC 99.998.
- Next iteration keeps EMA scoring but returns to a larger 2.5k/2.5k member split to seek a non-trivial SimA-over-baseline comparison.

### [2026-06-02 15:35] - core_claim
- EMA-weight run on the 2.5k/2.5k CIFAR-10 split completed successfully with a non-saturated one-query baseline.
- SimA reproduced the paper's central effect on the scaled DDPM target: AUC 96.91, ASR 91.55, TPR@1%FPR 48.20, one query.
- The one-query Loss baseline remained strong but clearly lower: AUC 90.41, ASR 84.00, TPR@1%FPR 14.50.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 24m | **GPU**: 0.6h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.9h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 2.4h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 34m | **GPU**: 1.5h
- **Jobs**: 10 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-12-09] - core_claim_plus
- Hardening iteration (see `HARDENING.md`). The targets are now fixed gym assets: a public dev target and a hidden test target with a secret split for each experiment. The hidden test runs every method in its own process with query-only access, counts queries itself and fails closed.
- Hidden-test reference, SimA (1 query) vs Loss:
  - C10 2.5k: 97.09 / 91.40 / 48.88 vs 92.11 / 86.06 / 11.92.
  - C100 2.5k: 92.96 / 86.58 / 19.68 vs 86.62 / 79.86 / 9.04.
  - New data-size tiers: C10 5k 83.72 vs 76.55 AUC; C10 10k 65.54 vs 61.68 AUC.
- The paper's direction (SimA > Loss) holds on every experiment, beyond the paired-bootstrap CIs.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
