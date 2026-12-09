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
