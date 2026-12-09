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
