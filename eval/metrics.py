import json
from pathlib import Path

import numpy as np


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
    return float(np.trapz(tpr, fpr))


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


def evaluate_attack_npz(input_path: str | Path) -> tuple[dict, dict]:
    data = np.load(input_path)
    labels = data["labels"]
    timesteps = data["timesteps"]
    results = {}
    diagnostics = {}
    for method_name, query_count in [("sima", 1), ("loss", 1)]:
        values = data[method_name]
        per_timestep = [evaluate_scores(labels, values[:, i], lower_score_is_member=True) for i in range(values.shape[1])]
        best_idx = int(np.argmax([row["auc"] for row in per_timestep]))
        best = dict(per_timestep[best_idx])
        best["queries"] = query_count
        results[method_name] = best
        diagnostics[method_name] = {
            "best_timestep": int(timesteps[best_idx]),
            "per_timestep": {
                str(int(timestep)): row for timestep, row in zip(timesteps.tolist(), per_timestep)
            },
        }
    return results, diagnostics


def write_scores(input_path: str | Path, output_path: str | Path, diagnostics_path: str | Path | None = None) -> None:
    results, diagnostics = evaluate_attack_npz(input_path)
    payload = {
        "experiments": {
            "cifar10_ddpm_membership": {
                "results": {
                    "SimA": results["sima"],
                    "Loss": results["loss"],
                }
            }
        }
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    if diagnostics_path is not None:
        Path(diagnostics_path).parent.mkdir(parents=True, exist_ok=True)
        with open(diagnostics_path, "w") as handle:
            json.dump({"cifar10_ddpm_membership": diagnostics}, handle, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/cifar10_ddpm/attack_scores.npz")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--diagnostics", default="scoring/diagnostics.json")
    args = parser.parse_args()
    write_scores(args.input, args.output, args.diagnostics)
