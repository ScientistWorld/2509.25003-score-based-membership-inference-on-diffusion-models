import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _candidate_roots(root: str | Path) -> list[Path]:
    root = Path(root)
    return [
        root,
        root / "cifar-10-batches-py",
        root / "cifar-10",
        root / "CIFAR10",
    ]


def find_cifar10_root(root: str | Path) -> Path:
    for candidate in _candidate_roots(root):
        if (candidate / "data_batch_1").exists() and (candidate / "test_batch").exists():
            return candidate
    archive = Path(root) / "cifar-10-python.tar.gz"
    if archive.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(Path(root))
        extracted = Path(root) / "cifar-10-batches-py"
        if (extracted / "data_batch_1").exists():
            return extracted
    raise FileNotFoundError(f"Could not find CIFAR-10 batches under {root}")


def load_cifar10_train(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    cifar_root = find_cifar10_root(root)
    images, labels = [], []
    for idx in range(1, 6):
        with open(cifar_root / f"data_batch_{idx}", "rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        images.append(batch["data"].reshape(-1, 3, 32, 32))
        labels.extend(batch["labels"])
    x = np.concatenate(images, axis=0).astype(np.float32) / 255.0
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def make_member_split(n_total: int, member_count: int, nonmember_count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    needed = member_count + nonmember_count
    if needed > n_total:
        raise ValueError(f"Requested {needed} samples from a dataset with {n_total}")
    return perm[:member_count], perm[member_count:needed]


class CIFAR10ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, indices: np.ndarray, augment: bool = False):
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> torch.Tensor:
        image = torch.from_numpy(self.images[self.indices[item]])
        if self.augment and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image * 2.0 - 1.0
