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
