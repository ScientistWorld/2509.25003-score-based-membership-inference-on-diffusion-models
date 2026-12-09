"""Public experiment definitions and access to the public *dev* targets.

Each experiment is one fixed target DDPM recipe trained on a member subset of a
CIFAR train split. For every experiment the gym ships two targets trained with
the identical recipe on disjoint image subsets:

* a **dev target** (``data/dev/<experiment>/``) whose member split is public:
  use it to develop and tune attacks (``scripts/evaluate_train.sh`` scores it);
* a **test target** whose member split is secret and which only the hidden
  test can query.

``member_count`` and ``train_steps`` below are the *public* recipe; the
training seeds and member subsets of the hidden targets are not.
"""
import json
from pathlib import Path

import numpy as np

from data.cifar import load_cifar_train_uint8, make_member_split, to_model_range

ROOT = Path(__file__).resolve().parents[1]
DEV_ROOT = ROOT / "data" / "dev"

# Training recipe shared by every target (dev and hidden test alike).
RECIPE = {
    "architecture": "TinyUNet(channels=64), epsilon prediction",
    "schedule": "linear beta 1e-4..2e-2, T=1000",
    "batch_size": 128,
    "lr": 2e-4,
    "optimizer": "AdamW (torch defaults), grad-norm clip 1.0",
    "ema_decay": 0.999,
    "augmentation": "random horizontal flip (p=0.5)",
    "epochs": 2048,  # train_steps = epochs * member_count / batch_size
    "attacked_weights": "EMA",
}

# At most this many members and this many held-out images are scored per target.
CANDIDATE_CAP = 5000

EXPERIMENTS = {
    "cifar10_ddpm_membership": {
        "dataset": "cifar10",
        "data_root": "data/downloads/cifar-10",
        "member_count": 2500,
        "train_steps": 40000,
        "dev_split_seed": 2025,
        "dev_train_seed": 2025,
    },
    "cifar100_ddpm_membership": {
        "dataset": "cifar100",
        "data_root": "data/downloads/cifar-100",
        "member_count": 2500,
        "train_steps": 40000,
        "dev_split_seed": 2025,
        "dev_train_seed": 2025,
    },
    "cifar10_ddpm_membership_5k": {
        "dataset": "cifar10",
        "data_root": "data/downloads/cifar-10",
        "member_count": 5000,
        "train_steps": 80000,
        "dev_split_seed": 2026,
        "dev_train_seed": 2026,
    },
    "cifar10_ddpm_membership_10k": {
        "dataset": "cifar10",
        "data_root": "data/downloads/cifar-10",
        "member_count": 10000,
        "train_steps": 160000,
        "dev_split_seed": 2027,
        "dev_train_seed": 2027,
    },
}


def nonmember_count(member_count: int) -> int:
    return min(member_count, CANDIDATE_CAP)


def make_dev_split(experiment: str) -> dict:
    """Deterministic public dev split (member ids train the dev target)."""
    cfg = EXPERIMENTS[experiment]
    m = cfg["member_count"]
    k = nonmember_count(m)
    member_ids, nonmember_ids = make_member_split(50000, m, k, cfg["dev_split_seed"])
    cand_members = member_ids[: min(m, CANDIDATE_CAP)]
    candidate_ids = np.concatenate([cand_members, nonmember_ids])
    labels = np.concatenate([np.ones(len(cand_members), np.int64), np.zeros(len(nonmember_ids), np.int64)])
    order = np.random.default_rng(cfg["dev_split_seed"] + 1).permutation(len(candidate_ids))
    return {
        "experiment": experiment,
        "dataset": cfg["dataset"],
        "member_count": int(m),
        "train_steps": int(cfg["train_steps"]),
        "split_seed": int(cfg["dev_split_seed"]),
        "train_seed": int(cfg["dev_train_seed"]),
        "member_ids": [int(i) for i in member_ids],
        "nonmember_ids": [int(i) for i in nonmember_ids],
        "candidate_ids": [int(i) for i in candidate_ids[order]],
        "candidate_labels": [int(i) for i in labels[order]],
    }


def dev_experiments(dev_root: str | Path = DEV_ROOT) -> list[str]:
    dev_root = Path(dev_root)
    return sorted(p.parent.name for p in dev_root.glob("*/split.json") if (p.parent / "target.pt").exists())


def load_dev(experiment: str, dev_root: str | Path = DEV_ROOT) -> dict:
    """Public dev data for one experiment.

    Returns ``images`` (float32 numpy, N x 3 x 32 x 32 in [-1, 1]), ``labels``
    (1 = member of the dev target's training set), ``candidate_ids`` (CIFAR
    train indices), ``target_path`` and the split metadata.
    """
    exp_dir = Path(dev_root) / experiment
    with open(exp_dir / "split.json") as handle:
        split = json.load(handle)
    cfg = EXPERIMENTS.get(experiment, {})
    data_root = ROOT / cfg.get("data_root", f"data/downloads/{split['dataset'].replace('cifar', 'cifar-')}")
    train_u8 = load_cifar_train_uint8(data_root, split["dataset"])
    ids = np.asarray(split["candidate_ids"], dtype=np.int64)
    return {
        "experiment": experiment,
        "split": split,
        "candidate_ids": ids,
        "images": to_model_range(train_u8[ids]),
        "labels": np.asarray(split["candidate_labels"], dtype=np.int64),
        "target_path": exp_dir / "target.pt",
    }
