# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Can an attacker infer whether a candidate image was used to train an image diffusion model, using limited access to the model's denoising behavior? The benchmark asks for membership decisions on balanced member and held-out image splits drawn from the same visual distribution.

## Why It Matters

Membership inference measures privacy leakage from generative image models. A successful attack reveals that deployed diffusion models can expose information about specific training examples, which matters for privacy, copyright, and model inversion risk.

## Success Criteria

A successful solution separates training members from held-out non-members with high ROC AUC, high threshold attack success rate, high true-positive rate at a strict 1% false-positive operating point, and low query cost.
