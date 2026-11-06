# Score-based Membership Inference on Diffusion Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.25003"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.25003-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.25003](https://arxiv.org/abs/2509.25003) |
|:---|:---|
| **Domain** | Generative Modeling / Privacy / Computer Vision |
| **TL;DR** | The paper shows that a diffusion denoiser's predicted-noise norm is a simple, efficient membership signal for pixel-space diffusion models. |

## Summary

The paper studies membership inference attacks against image diffusion models. Its proposed SimA attack queries the denoiser at a candidate image and early diffusion timestep, then uses the predicted-noise norm as a membership score. The paper reports strong performance on DDPM and Guided Diffusion benchmarks with only one query per image. It also finds that latent diffusion models are much less vulnerable to the same family of attacks, pointing to the latent autoencoder as an important privacy bottleneck.

## Problem

Can an attacker infer whether a candidate image was used to train an image diffusion model, using limited access to the model's denoising behavior? The benchmark asks for membership decisions on balanced member and held-out image splits drawn from the same visual distribution.

## The paper's method

The paper proposes SimA, a single-query score-based membership inference attack for diffusion models. It argues theoretically and empirically that the diffusion denoiser's predicted noise magnitude encodes proximity to the finite training set.

## Key results of the paper

- On CIFAR-10 DDPM, SimA reports 90.45 AUC, 83.62 ASR, and 35.86 TPR@1%FPR with one query.
- On ImageNet Guided Diffusion, SimA reports 89.77 AUC and 85.73 ASR.
- On ImageNet LDM, SimA drops to 56.14 AUC, supporting the paper's claim that latent diffusion is harder to attack with score-based MIAs.

## Run it

```bash
pip install sciworld
sw research 2509.25003 --mode innovate --agent claude-code
sw evaluate 2509.25003
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

