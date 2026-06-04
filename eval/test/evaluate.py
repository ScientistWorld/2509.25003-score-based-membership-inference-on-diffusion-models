import argparse
import glob
import json
from pathlib import Path

import numpy as np


SLICE = "test"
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


def load_method_filter(path: str | Path | None) -> dict[str, set[str]]:
    if path is None:
        return {}
    filter_path = Path(path)
    if not filter_path.exists():
        return {}
    with open(filter_path) as handle:
        payload = json.load(handle)
    filters = {}
    for experiment_name, experiment in payload.get("experiments", {}).items():
        filters[experiment_name] = set(experiment.get("results", {}).keys())
    return filters


def load_train_selections(path: str | Path | None) -> tuple[dict[tuple[str, str, str], int], dict[tuple[str, str], int]]:
    """Read train-slice selected columns keyed by artifact and by unique method."""
    if path is None:
        return {}, {}
    diagnostics_path = Path(path)
    if not diagnostics_path.exists():
        return {}, {}
    with open(diagnostics_path) as handle:
        payload = json.load(handle)

    by_artifact = {}
    candidates: dict[tuple[str, str], set[int]] = {}
    for experiment_name, experiment in payload.items():
        for artifact_path, artifact_diagnostics in experiment.get("artifacts", {}).items():
            for method_name, method_diagnostics in artifact_diagnostics.items():
                if "selected_column" not in method_diagnostics:
                    continue
                selected_column = int(method_diagnostics["selected_column"])
                by_artifact[(experiment_name, artifact_path, method_name)] = selected_column
                candidates.setdefault((experiment_name, method_name), set()).add(selected_column)

    unique_by_method = {
        key: next(iter(values))
        for key, values in candidates.items()
        if len(values) == 1
    }
    return by_artifact, unique_by_method


def selected_column_for_method(
    experiment_name: str,
    input_path: str | Path,
    method_name: str,
    column_count: int,
    selections_by_artifact: dict[tuple[str, str, str], int],
    selections_by_method: dict[tuple[str, str], int],
) -> int:
    if column_count == 1:
        return 0

    artifact_key = (experiment_name, str(input_path), method_name)
    method_key = (experiment_name, method_name)
    if artifact_key in selections_by_artifact:
        selected_column = selections_by_artifact[artifact_key]
    elif method_key in selections_by_method:
        selected_column = selections_by_method[method_key]
    else:
        raise ValueError(
            f"No train-selected column found for {experiment_name}/{method_name} in {input_path}. "
            "Run scripts/evaluate_train.sh first and pass its diagnostics to scripts/evaluate_test.sh."
        )

    if selected_column < 0 or selected_column >= column_count:
        raise ValueError(
            f"Train-selected column {selected_column} is outside the {column_count} columns in "
            f"{experiment_name}/{method_name} from {input_path}."
        )
    return selected_column


def evaluate_attack_npz(
    input_path: str | Path,
    method_filter: dict[str, set[str]],
    selections_by_artifact: dict[tuple[str, str, str], int],
    selections_by_method: dict[tuple[str, str], int],
) -> tuple[str, dict, dict]:
    data = np.load(input_path)
    labels = data["labels"]
    timesteps = data["timesteps"] if "timesteps" in data.files else np.arange(1)
    experiment_name = "cifar10_ddpm_membership"
    if "experiment" in data.files:
        experiment_name = str(np.asarray(data["experiment"]).item())

    allowed_methods = method_filter.get(experiment_name)
    slice_idx = balanced_half_indices(labels, SLICE)
    sliced_labels = labels[slice_idx]
    calibration_idx, report_idx = calibration_report_indices(sliced_labels)

    results = {}
    diagnostics = {}
    for method_key in discover_method_keys(data):
        name = display_name(method_key)
        if allowed_methods is not None and name not in allowed_methods:
            continue
        query_key = f"{method_key}_queries"
        query_count = int(data[query_key]) if query_key in data.files else 1
        values = data[method_key][slice_idx]
        if values.ndim == 1:
            values = values[:, None]

        selected_column = selected_column_for_method(
            experiment_name,
            input_path,
            name,
            values.shape[1],
            selections_by_artifact,
            selections_by_method,
        )
        report_metrics = evaluate_scores(
            sliced_labels[report_idx],
            values[report_idx, selected_column],
            lower_score_is_member=True,
        )
        best = dict(report_metrics)
        best["queries"] = query_count
        results[name] = best
        diagnostics[name] = {
            "slice": SLICE,
            "source": str(input_path),
            "method_key": method_key,
            "selected_column": selected_column,
            "best_timestep": int(timesteps[selected_column]) if selected_column < len(timesteps) else selected_column,
            "selection": "train-slice selected column, metrics reported on held-out test-slice report half",
            "slice_count": int(slice_idx.size),
            "calibration_count": int(calibration_idx.size),
            "report_count": int(report_idx.size),
            "test_calibration_count_unused": int(calibration_idx.size),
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


def write_scores(
    inputs: list[str],
    output_path: str | Path,
    diagnostics_path: str | Path | None = None,
    method_filter_path: str | Path | None = None,
    train_diagnostics_path: str | Path | None = None,
) -> None:
    method_filter = load_method_filter(method_filter_path)
    selections_by_artifact, selections_by_method = load_train_selections(train_diagnostics_path)
    payload = {"experiments": {}}
    diagnostics_payload = {}
    for input_path in expand_inputs(inputs):
        experiment_name, results, diagnostics = evaluate_attack_npz(
            input_path,
            method_filter,
            selections_by_artifact,
            selections_by_method,
        )
        if method_filter and experiment_name not in method_filter:
            continue
        experiment = payload["experiments"].setdefault(experiment_name, {"results": {}})
        experiment["results"].update(results)
        diagnostics_payload.setdefault(experiment_name, {"slice": SLICE, "artifacts": {}})
        diagnostics_payload[experiment_name]["artifacts"][str(input_path)] = diagnostics

    for experiment_name, expected_methods in method_filter.items():
        observed_methods = set(payload["experiments"].get(experiment_name, {}).get("results", {}).keys())
        missing = sorted(expected_methods - observed_methods)
        if missing:
            raise ValueError(
                f"Test slice did not score methods present in train scores for {experiment_name}: {missing}"
            )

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
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--diagnostics", default="scoring/diagnostics_test.json")
    parser.add_argument("--method-filter", default="scoring/scores_train.json")
    parser.add_argument("--train-diagnostics", default="scoring/diagnostics_train.json")
    args = parser.parse_args()
    write_scores(args.input, args.output, args.diagnostics, args.method_filter, args.train_diagnostics)


if __name__ == "__main__":
    main()
