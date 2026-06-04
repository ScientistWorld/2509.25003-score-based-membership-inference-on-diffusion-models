import argparse
import glob
import json
from pathlib import Path

import numpy as np


SLICE = "train"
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


def balanced_half_indices(labels: np.ndarray, slice_name: str) -> np.ndarray:
    labels = labels.astype(np.int64)
    parts = []
    for value in [0, 1]:
        idx = np.flatnonzero(labels == value)
        midpoint = idx.size // 2
        parts.append(idx[:midpoint] if slice_name == "train" else idx[midpoint:])
    return np.sort(np.concatenate(parts))


def calibration_report_indices(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = labels.astype(np.int64)
    calibration_parts = []
    report_parts = []
    for value in [0, 1]:
        idx = np.flatnonzero(labels == value)
        midpoint = idx.size // 2
        calibration_parts.append(idx[:midpoint])
        report_parts.append(idx[midpoint:])
    return np.concatenate(calibration_parts), np.concatenate(report_parts)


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
    timesteps = data["timesteps"] if "timesteps" in data.files else np.arange(1)
    experiment_name = "cifar10_ddpm_membership"
    if "experiment" in data.files:
        experiment_name = str(np.asarray(data["experiment"]).item())

    slice_idx = balanced_half_indices(labels, SLICE)
    sliced_labels = labels[slice_idx]
    calibration_idx, report_idx = calibration_report_indices(sliced_labels)

    results = {}
    diagnostics = {}
    for method_key in discover_method_keys(data):
        query_key = f"{method_key}_queries"
        query_count = int(data[query_key]) if query_key in data.files else 1
        values = data[method_key][slice_idx]
        if values.ndim == 1:
            values = values[:, None]

        calibration_metrics = [
            evaluate_scores(sliced_labels[calibration_idx], values[calibration_idx, i], lower_score_is_member=True)
            for i in range(values.shape[1])
        ]
        report_metrics = [
            evaluate_scores(sliced_labels[report_idx], values[report_idx, i], lower_score_is_member=True)
            for i in range(values.shape[1])
        ]
        best_idx = int(np.argmax([row["auc"] for row in calibration_metrics]))
        best = dict(report_metrics[best_idx])
        best["queries"] = query_count
        name = display_name(method_key)
        results[name] = best
        diagnostics[name] = {
            "slice": SLICE,
            "source": str(input_path),
            "method_key": method_key,
            "selected_column": best_idx,
            "best_timestep": int(timesteps[best_idx]) if best_idx < len(timesteps) else best_idx,
            "selection": "best train-slice calibration AUC, metrics reported on disjoint train-slice report half",
            "slice_count": int(slice_idx.size),
            "calibration_count": int(calibration_idx.size),
            "report_count": int(report_idx.size),
        }
    return experiment_name, results, diagnostics


def expand_inputs(inputs: list[str]) -> list[Path]:
    paths = []
    for item in inputs:
        expanded = [Path(match) for match in glob.glob(item)]
        if not expanded:
            path = Path(item)
            if path.is_dir():
                expanded = sorted(path.glob("*/attack_scores.npz"))
            else:
                expanded = [path]
        paths.extend(expanded)
    existing = sorted(path for path in paths if path.exists())
    if not existing:
        raise FileNotFoundError(f"No attack score artifacts found for inputs: {inputs}")
    return existing


def write_scores(inputs: list[str], output_path: str | Path, diagnostics_path: str | Path | None = None) -> None:
    payload = {"experiments": {}}
    diagnostics_payload = {}
    for input_path in expand_inputs(inputs):
        experiment_name, results, diagnostics = evaluate_attack_npz(input_path)
        experiment = payload["experiments"].setdefault(experiment_name, {"results": {}})
        experiment["results"].update(results)
        diagnostics_payload.setdefault(experiment_name, {"slice": SLICE, "artifacts": {}})
        diagnostics_payload[experiment_name]["artifacts"][str(input_path)] = diagnostics

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)

    if diagnostics_path is not None:
        diagnostics_path = Path(diagnostics_path)
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(diagnostics_path, "w") as handle:
            json.dump(diagnostics_payload, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", default=["outputs/*/attack_scores.npz"])
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--diagnostics", default="scoring/diagnostics_train.json")
    args = parser.parse_args()
    write_scores(args.input, args.output, args.diagnostics)


if __name__ == "__main__":
    main()
