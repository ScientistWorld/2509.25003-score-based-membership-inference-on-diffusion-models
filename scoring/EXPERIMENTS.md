# Experiment Overview

Every experiment asks the same question: given only query access to a fixed diffusion model, can a method tell the model's training images apart from held-out images from the same dataset? Each experiment has:
- a public development target, whose member split is visible, for tuning;
- a hidden test target trained with the same recipe on a secret member set.

The ranking uses the hidden test only. Each experiment scores both sides of the trade-off:
- **benefit:** separability (AUC), the best balanced accuracy (ASR), and the detection rate at a strict 1% false-positive rate;
- **constraint:** how many target queries per candidate the method spends.

## cifar10_ddpm_membership
The headline setting: a CIFAR-10 diffusion model trained on 2,500 images, with 2,500 members and 2,500 held-out candidates. This is where membership leakage is easiest to observe, so it shows whether a method captures the leakage efficiently and how far up the strict low-false-positive regime it reaches.

## cifar100_ddpm_membership
The same question on CIFAR-100, a more fine-grained and diverse dataset, with the same member count and recipe. It checks that the membership signal and its efficiency carry over to a different data distribution rather than being specific to one dataset.

## cifar10_ddpm_membership_5k
CIFAR-10 with twice as many training images (5,000), trained for the same number of epochs. With more training data, each image is memorized less, so the signal is weaker. This experiment measures how well a method holds up as the setting moves toward the larger training sets used in practice.

## cifar10_ddpm_membership_10k
CIFAR-10 with 10,000 training images, again at the same epoch count; 5,000 members and 5,000 held-out images are scored. This is the hardest and most realistic tier. Simple single-statistic methods sit far from the ceiling here, so it leaves the most room for methods that extract membership evidence more effectively.
