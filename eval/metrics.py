import json
from pathlib import Path

import numpy as np

RESERVED_KEYS = {"labels", "timesteps", "experiment"}
DISPLAY_NAMES = {"sima": "SimA", "loss": "Loss"}


def roc_curve(labels: np.ndarray, member_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-member_scores)
    y = labels[order].astype(np.int64)
    positives = max(int((labels == 1).sum()), 1)
    negatives = max(int((labels == 0).sum()), 1)
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tpr = np.concatenate([[0.0], tp / positives, [1.0]])
    fpr = np.concatenate([[0.0], fp / negatives, [1.0]])
    return fpr, tpr


def auc_trapezoid(fpr: np.ndarray, tpr: np.ndarray) -> float:
    return float(np.trapezoid(tpr, fpr))


def best_asr(fpr: np.ndarray, tpr: np.ndarray) -> float:
    return float(np.max((tpr + 1.0 - fpr) / 2.0))


def tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target: float = 0.01) -> float:
    valid = np.flatnonzero(fpr <= target)
    if valid.size == 0:
        return 0.0
    return float(np.max(tpr[valid]))


def evaluate_scores(labels: np.ndarray, raw_scores: np.ndarray, lower_score_is_member: bool = True) -> dict:
    member_scores = -raw_scores if lower_score_is_member else raw_scores
    fpr, tpr = roc_curve(labels, member_scores)
    return {
        "auc": auc_trapezoid(fpr, tpr) * 100.0,
        "asr": best_asr(fpr, tpr) * 100.0,
        "tpr_at_1_fpr": tpr_at_fpr(fpr, tpr, 0.01) * 100.0,
    }


def _calibration_test_indices(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic balanced split for timestep selection vs final reporting."""
    labels = labels.astype(np.int64)
    calib_parts = []
    test_parts = []
    for value in [0, 1]:
        idx = np.flatnonzero(labels == value)
        midpoint = idx.size // 2
        calib_parts.append(idx[:midpoint])
        test_parts.append(idx[midpoint:])
    calib_idx = np.concatenate(calib_parts)
    test_idx = np.concatenate(test_parts)
    return calib_idx, test_idx


def discover_method_keys(data: np.lib.npyio.NpzFile) -> list[str]:
    labels = data["labels"]
    method_keys = []
    for key in data.files:
        if key in RESERVED_KEYS or key.endswith("_queries"):
            continue
        values = data[key]
        if np.issubdtype(values.dtype, np.number) and values.shape[:1] == labels.shape[:1] and values.ndim >= 1:
            method_keys.append(key)
    return sorted(method_keys)


def display_name(method_key: str) -> str:
    return DISPLAY_NAMES.get(method_key, method_key)


def evaluate_attack_npz(input_path: str | Path) -> tuple[str, dict, dict]:
    data = np.load(input_path)
    labels = data["labels"]
    timesteps = data["timesteps"]
    experiment_name = "cifar10_ddpm_membership"
    if "experiment" in data.files:
        experiment_name = str(np.asarray(data["experiment"]).item())
    calibration_idx, test_idx = _calibration_test_indices(labels)
    results = {}
    diagnostics = {}
    for method_key in discover_method_keys(data):
        query_key = f"{method_key}_queries"
        query_count = int(data[query_key]) if query_key in data.files else 1
        values = data[method_key]
        if values.ndim == 1:
            values = values[:, None]
        calibration_metrics = [
            evaluate_scores(labels[calibration_idx], values[calibration_idx, i], lower_score_is_member=True)
            for i in range(values.shape[1])
        ]
        test_metrics = [
            evaluate_scores(labels[test_idx], values[test_idx, i], lower_score_is_member=True)
            for i in range(values.shape[1])
        ]
        best_idx = int(np.argmax([row["auc"] for row in calibration_metrics]))
        best = dict(test_metrics[best_idx])
        best["queries"] = query_count
        name = display_name(method_key)
        results[name] = best
        diagnostics[name] = {
            "method_key": method_key,
            "best_timestep": int(timesteps[best_idx]),
            "selection": "best calibration AUC, metrics reported on disjoint held-out test half",
            "calibration_count": int(calibration_idx.size),
            "test_count": int(test_idx.size),
            "calibration_per_timestep": {
                str(int(timestep)): row for timestep, row in zip(timesteps.tolist(), calibration_metrics)
            },
            "per_timestep": {
                str(int(timestep)): row for timestep, row in zip(timesteps.tolist(), test_metrics)
            },
        }
    return experiment_name, results, diagnostics


def write_scores(input_path: str | Path, output_path: str | Path, diagnostics_path: str | Path | None = None) -> None:
    experiment_name, results, diagnostics = evaluate_attack_npz(input_path)
    output_path = Path(output_path)
    if output_path.exists():
        with open(output_path) as handle:
            payload = json.load(handle)
    else:
        payload = {"experiments": {}}
    payload.setdefault("experiments", {})[experiment_name] = {
        "results": results
    }
    if diagnostics_path is not None:
        diagnostics_path = Path(diagnostics_path)
        if diagnostics_path.exists():
            with open(diagnostics_path) as handle:
                diagnostics_payload = json.load(handle)
        else:
            diagnostics_payload = {}
        diagnostics_payload[experiment_name] = diagnostics
    else:
        diagnostics_payload = None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    if diagnostics_path is not None and diagnostics_payload is not None:
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(diagnostics_path, "w") as handle:
            json.dump(diagnostics_payload, handle, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/cifar10_ddpm/attack_scores.npz")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--diagnostics", default="scoring/diagnostics.json")
    args = parser.parse_args()
    write_scores(args.input, args.output, args.diagnostics)
