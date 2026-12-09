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
