# Problem Definition

## Research Question

Can an attacker infer whether a candidate image was used to train an image diffusion model, using limited access to the model's denoising behavior? The benchmark asks for membership decisions on balanced member and held-out image splits drawn from the same visual distribution.

## Why It Matters

Membership inference measures privacy leakage from generative image models. A successful attack reveals that deployed diffusion models can expose information about specific training examples, which matters for privacy, copyright, and model inversion risk.

## Success Criteria

A successful solution separates training members from held-out non-members with high ROC AUC, high threshold attack success rate, high true-positive rate at a strict 1% false-positive operating point, and low query cost.
