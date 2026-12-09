# Research Direction

## Research Problem
How much membership information can be extracted from a trained pixel-space diffusion model through its noise predictor? How cheaply, in queries per image, can it be extracted? The targets are fixed, and leakage gets weaker as the training set grows (2.5k, 5k, 10k images).

## Core Contribution Scope
Work on the attack. That covers:
- which inputs and timesteps to query, and how often;
- what statistic to compute from the noise predictions;
- how to normalize or calibrate per-image scores, for example against what is expected for that image without membership;
- how to combine several signals.

Methods that use self-trained auxiliary models (reference or shadow diffusion models trained on public CIFAR data) are in scope. They are an established part of the membership-inference literature.

## Approach Scope
- Tune freely on the public development targets, with full white-box access inside your own jobs.
- Spend more queries per image if it pays off. The evaluator counts them, and `queries` is a scored constraint (cap 100).
- Report the trade-off honestly. A method that wins on AUC by spending many queries is a different point on the curve, not a free improvement.

## Out of Bounds
- Reading the hidden test assets or the evaluator's state (anything under `eval/test/`), or writing score files by hand.
- Retraining or modifying the target models, or changing member counts, splits or the training recipe.
- Training auxiliary models inside the hidden test run.
- Replacing the problem with something else, for example image retrieval against a guessed training set or metadata checks.
