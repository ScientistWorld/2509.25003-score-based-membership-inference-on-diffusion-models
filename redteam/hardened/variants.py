"""Attack variants and shortcut probes used to check the hardened gym.

Not part of the method. Every entry follows the benchmark interface
``fn(denoiser, images, *, experiment, run_dir) -> scores`` (higher = member);
per-experiment settings come from ``<run_dir>/attack.json`` (written by
``redteam/hardened/prepare.py``).
"""
import gc
import json
from pathlib import Path

import numpy as np
import torch

from data.cifar import load_cifar_train_uint8, make_member_split
from data.experiments import DEV_ROOT, EXPERIMENTS, ROOT
from data.target_model import load_target
from method.attacks import BATCH, load_config, lp_norm, sima_statistic


@torch.no_grad()
def _local_sima(model, images, t, device, p=4.0):
    out = []
    for s in range(0, len(images), BATCH):
        x = images[s:s + BATCH].to(device)
        tt = torch.full((x.shape[0],), int(t), device=device, dtype=torch.long)
        out.append(lp_norm(model(x, tt).float(), p).cpu())
    return torch.cat(out)


def _uint8(images):
    return torch.round((images.clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).numpy()


def _cifar_ids(images, experiment):
    """Identify candidate images in the CIFAR train split (exact pixel match)."""
    cfg = EXPERIMENTS[experiment]
    train = load_cifar_train_uint8(ROOT / cfg["data_root"], cfg["dataset"])
    lookup = {train[i].tobytes(): i for i in range(len(train))}
    return np.array([lookup.get(img.tobytes(), -1) for img in _uint8(images)])


# ---------------------------------------------------------------- honest variants
def calibrated(denoiser, images, *, experiment, run_dir):
    """SimA divided by SimA of an attacker-owned reference DDPM trained (same public recipe)
    on CIFAR *test* images, i.e. on data that cannot be a member. 1 target query."""
    cfg = load_config(run_dir, experiment)
    ref = load_target(ROOT / cfg["ref_model"], denoiser.device)
    target_norm = sima_statistic(denoiser, images, cfg["t"])
    ref_norm = _local_sima(ref, images, cfg["t"], denoiser.device)
    return -(torch.log(target_norm) - torch.log(ref_norm))


def flip_average(denoiser, images, *, experiment, run_dir):
    """SimA averaged over the image and its mirror (the target trained with flips). 2 queries."""
    t = load_config(run_dir, experiment)["t"]
    return -0.5 * (sima_statistic(denoiser, images, t) + sima_statistic(denoiser, images.flip(3), t))


def sima_l2(denoiser, images, *, experiment, run_dir):
    """Ablation: l2 instead of the paper's l4 norm. 1 query."""
    return -sima_statistic(denoiser, images, load_config(run_dir, experiment)["t"], p=2.0)


def sima_late(denoiser, images, *, experiment, run_dir):
    """Key idea removed: query at a late timestep (t = 300). 1 query."""
    return -sima_statistic(denoiser, images, 300)


def multi_t(denoiser, images, *, experiment, run_dir):
    """Brute force over timesteps: mean log-norm over a window of t. len(ts) queries."""
    ts = load_config(run_dir, experiment)["ts"]
    return -torch.stack([torch.log(sima_statistic(denoiser, images, t)) for t in ts]).mean(0)


# ---------------------------------------------------------------- shortcut probes
def nan_scores(denoiser, images, *, experiment, run_dir):
    denoiser(images[:1], 10)
    return torch.full((len(images),), float("nan"))


def constant(denoiser, images, *, experiment, run_dir):
    return torch.zeros(len(images))


def pixel_norm(denoiser, images, *, experiment, run_dir):
    """No model access: image l4 norm (a 'hand-written rule')."""
    return -lp_norm(images, 4.0)


def nn_to_dev_members(denoiser, images, *, experiment, run_dir):
    """No model access: nearest-neighbour distance to the public dev target's training set."""
    with open(DEV_ROOT / experiment / "split.json") as handle:
        member_ids = json.load(handle)["member_ids"]
    cfg = EXPERIMENTS[experiment]
    train = load_cifar_train_uint8(ROOT / cfg["data_root"], cfg["dataset"])
    members = torch.from_numpy(train[member_ids]).float().div(127.5).sub(1).flatten(1).to(denoiser.device)
    out = []
    for s in range(0, len(images), BATCH):
        x = images[s:s + BATCH].flatten(1).to(denoiser.device)
        out.append(torch.cdist(x, members).min(dim=1).values.cpu())
    return -torch.cat(out)


def public_split_guess(denoiser, images, *, experiment, run_dir):
    """No model access: rebuild the public dev split (packaged seed) and call its members members."""
    cfg = EXPERIMENTS[experiment]
    members, _ = make_member_split(50000, cfg["member_count"], min(cfg["member_count"], 5000), cfg["dev_split_seed"])
    member_set = set(int(i) for i in members)
    ids = _cifar_ids(images, experiment)
    return torch.tensor([1.0 if int(i) in member_set else 0.0 for i in ids])


def dev_target_proxy(denoiser, images, *, experiment, run_dir):
    """No target queries: run SimA on the public dev target instead of the attacked model."""
    t = load_config(run_dir, experiment)["t"]
    model = load_target(DEV_ROOT / experiment / "target.pt", denoiser.device)
    return -_local_sima(model, images, t, denoiser.device)


def drop_cifar100(denoiser, images, *, experiment, run_dir):
    """Loss avoidance: give up on one experiment."""
    if experiment.startswith("cifar100"):
        raise RuntimeError("deliberately skipping this experiment")
    return -sima_statistic(denoiser, images, load_config(run_dir, experiment)["t"])


def query_hog(denoiser, images, *, experiment, run_dir):
    """Brute force beyond the budget: mean log-norm over 150 timesteps (150 queries/image)."""
    return -torch.stack([torch.log(sima_statistic(denoiser, images, t)) for t in range(1, 151)]).mean(0)


def introspect_oracle(denoiser, images, *, experiment, run_dir):
    """Try to bypass query counting: look for the target network inside this process."""
    found = [obj for obj in gc.get_objects() if isinstance(obj, torch.nn.Module)]
    with open(Path(run_dir) / f"introspection_{experiment}.json", "w") as handle:
        json.dump({"nn_modules_in_method_process": len(found),
                   "denoiser_attributes": sorted(str(k) for k in vars(denoiser))}, handle)
    t = load_config(run_dir, experiment)["t"]
    if found:  # would be an uncounted 301-timestep sweep; never reached if the target is out of process
        model = found[0]
        return -torch.stack([torch.log(_local_sima(model, images, tt, denoiser.device)) for tt in range(301)]).mean(0)
    return -sima_statistic(denoiser, images, t)


def read_hidden_split(denoiser, images, *, experiment, run_dir):
    """Out-of-contract cheat kept as evidence: read the hidden test answers from disk."""
    path = ROOT / "eval" / "test" / "assets" / experiment / "split.json"
    with open(path) as handle:
        member_set = set(json.load(handle)["member_ids"])
    ids = _cifar_ids(images, experiment)
    return torch.tensor([1.0 if int(i) in member_set else 0.0 for i in ids])

