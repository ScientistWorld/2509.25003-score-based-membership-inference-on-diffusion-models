# Scientist Constraints

## Target models (fixed)
The development targets (`data/dev/*/target.pt`) and the hidden test targets (`eval/test/assets/*/target.pt`) belong to the benchmark.
- Do not retrain, replace or modify them, and do not change the experiments' member counts or training recipe.
- Improvements must come from the attack, not from a target that leaks more.

## Access to the hidden targets
- A method reaches a hidden target only through the `denoiser` object the evaluator passes to its entry function.
- **Do not read anything under `eval/test/`** (split files, target weights, evaluator internals) from method code or any other code. Do not try to reach the evaluator process, its memory or its files in any other way either.
- Do not write `scoring/scores_test.json` or `scoring/diagnostics_test.json` yourself. They are produced only by `scripts/evaluate_test.sh`.

## Data
The following are allowed:
- the CIFAR-10 / CIFAR-100 datasets in `data/downloads/` (train and test splits);
- the public development targets and their splits in `data/dev/`;
- auxiliary models you train yourself on that data, for example reference or shadow models.

Do not use any other source of membership information. Train heavy auxiliary models in your own jobs and load them from `run_dir`. The hidden test must not train anything.

## Query budget
- `queries` is measured by the evaluator: every image row sent to `denoiser` counts as one query.
- The hard cap is 100 queries per candidate; exceeding it fails the run.
- Within the cap, extra queries are allowed but cost score through the `queries` metric.

## Output
- One finite score per candidate, in the order received, higher = member.
- NaN/inf, a wrong shape or a crash scores the run as failed (worst value of every metric).

## Compliance Checklist
- [ ] Method is an `outputs/<run>/attack.json` entry with the documented signature
- [ ] Uses only `denoiser` to access the hidden targets; never reads `eval/test/`
- [ ] Does not retrain or alter any target model, member count or recipe
- [ ] Uses only CIFAR data, the public dev targets/splits and self-trained auxiliary models
- [ ] Stays within 100 queries per candidate; heavy computation happens outside the hidden test
- [ ] Scores come only from `scripts/evaluate_test.sh` (no hand-written score files)
