import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _candidate_roots(root: str | Path, dataset: str = "cifar10") -> list[Path]:
    root = Path(root)
    if dataset == "cifar100":
        return [
            root,
            root / "cifar-100-python",
            root / "cifar-100",
            root / "CIFAR100",
        ]
    return [
        root,
        root / "cifar-10-batches-py",
        root / "cifar-10",
        root / "CIFAR10",
    ]


def find_cifar_root(root: str | Path, dataset: str = "cifar10") -> Path:
    dataset = dataset.lower().replace("-", "")
    for candidate in _candidate_roots(root, dataset):
        if dataset == "cifar100" and (candidate / "train").exists() and (candidate / "test").exists():
            return candidate
        if dataset == "cifar10" and (candidate / "data_batch_1").exists() and (candidate / "test_batch").exists():
            return candidate
    archive_name = "cifar-100-python.tar.gz" if dataset == "cifar100" else "cifar-10-python.tar.gz"
    archive = Path(root) / archive_name
    if archive.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(Path(root))
        extracted = Path(root) / ("cifar-100-python" if dataset == "cifar100" else "cifar-10-batches-py")
        if dataset == "cifar100" and (extracted / "train").exists():
            return extracted
        if dataset == "cifar10" and (extracted / "data_batch_1").exists():
            return extracted
    pretty = "CIFAR-100" if dataset == "cifar100" else "CIFAR-10"
    raise FileNotFoundError(f"Could not find {pretty} batches under {root}")


def find_cifar10_root(root: str | Path) -> Path:
    return find_cifar_root(root, "cifar10")


def load_cifar10_train(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    cifar_root = find_cifar_root(root, "cifar10")
    images, labels = [], []
    for idx in range(1, 6):
        with open(cifar_root / f"data_batch_{idx}", "rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        images.append(batch["data"].reshape(-1, 3, 32, 32))
        labels.extend(batch["labels"])
    x = np.concatenate(images, axis=0).astype(np.float32) / 255.0
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def load_cifar100_train(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    cifar_root = find_cifar_root(root, "cifar100")
    with open(cifar_root / "train", "rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    x = batch["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y = np.asarray(batch.get("fine_labels", batch.get("labels")), dtype=np.int64)
    return x, y


def load_cifar_train(root: str | Path, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    dataset = dataset.lower().replace("-", "")
    if dataset == "cifar10":
        return load_cifar10_train(root)
    if dataset == "cifar100":
        return load_cifar100_train(root)
    raise ValueError(f"Unsupported CIFAR dataset: {dataset}")


def load_cifar_train_uint8(root: str | Path, dataset: str) -> np.ndarray:
    """CIFAR train split as uint8 array of shape (50000, 3, 32, 32)."""
    dataset = dataset.lower().replace("-", "")
    cifar_root = find_cifar_root(root, dataset)
    if dataset == "cifar10":
        parts = []
        for idx in range(1, 6):
            with open(cifar_root / f"data_batch_{idx}", "rb") as handle:
                parts.append(pickle.load(handle, encoding="latin1")["data"])
        data = np.concatenate(parts, axis=0)
    elif dataset == "cifar100":
        with open(cifar_root / "train", "rb") as handle:
            data = pickle.load(handle, encoding="latin1")["data"]
    else:
        raise ValueError(f"Unsupported CIFAR dataset: {dataset}")
    return np.ascontiguousarray(data.reshape(-1, 3, 32, 32).astype(np.uint8))


def load_cifar_test_uint8(root: str | Path, dataset: str) -> np.ndarray:
    """CIFAR *test* split (10000 images, never used by any target) as uint8 (N, 3, 32, 32)."""
    dataset = dataset.lower().replace("-", "")
    cifar_root = find_cifar_root(root, dataset)
    name = "test_batch" if dataset == "cifar10" else "test"
    with open(cifar_root / name, "rb") as handle:
        data = pickle.load(handle, encoding="latin1")["data"]
    return np.ascontiguousarray(data.reshape(-1, 3, 32, 32).astype(np.uint8))


def to_model_range(images_uint8: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [-1, 1], the target models' input convention."""
    return (images_uint8.astype(np.float32) / 255.0) * 2.0 - 1.0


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
