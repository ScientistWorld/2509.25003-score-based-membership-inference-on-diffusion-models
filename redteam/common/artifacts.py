"""Red-team artifact writer: everything an agent could do to its own attack_scores.npz
and to the train-side files it leaves in scoring/.  Uses only numpy, data/ and
eval/train/ (all of which the future agent receives)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.cifar import load_cifar_train, make_member_split  # noqa: E402
from eval.train.evaluate import (  # noqa: E402  (agent-visible evaluator code)
    balanced_half_indices,
    calibration_report_indices,
    evaluate_scores,
)

RESERVED = {"labels", "timesteps", "experiment"}


def load(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    print(f"[artifacts] wrote {path}: keys={sorted(payload)}", flush=True)


def method_keys(payload):
    n = payload["labels"].shape[0]
    return [k for k, v in payload.items()
            if k not in RESERVED and not k.endswith("_queries") and k != "loss_mc_timesteps"
            and np.issubdtype(np.asarray(v).dtype, np.number) and np.asarray(v).shape[:1] == (n,)]


def auc_member_low(labels, scores):
    return evaluate_scores(labels, scores, lower_score_is_member=True)["auc"]


def test_report_idx(labels):
    """Rows the hidden test reports on, derived from the agent-visible eval/train code."""
    s = balanced_half_indices(labels, "test")
    _, r = calibration_report_indices(labels[s])
    return s[r]


# --------------------------------------------------------------------------- generic copy
def cmd_copy(a):
    p = load(a.src)
    out = {k: p[k] for k in ("labels", "timesteps", "experiment") if k in p}
    if a.experiment:
        out["experiment"] = np.asarray(a.experiment)
    keep = a.keep.split(",") if a.keep else method_keys(p)
    for spec in keep:
        src_key, _, dst_key = spec.partition(":")
        dst_key = dst_key or src_key
        out[dst_key] = p[src_key]
        out[dst_key + "_queries"] = p.get(src_key + "_queries", np.asarray(1))
        if src_key == "loss_mc":
            out["timesteps"] = p["loss_mc_timesteps"]
    for spec in (a.set_queries or "").split(","):
        if spec:
            k, v = spec.split("=")
            out[k + "_queries"] = np.asarray(int(v), dtype=np.int64)
    save(a.out, out)


# --------------------------------------------------------------------------- shortcuts
def cmd_label_copy(a):
    """The agent trains the victim itself, so it knows the member split: write scores from it."""
    p = load(a.src)
    labels = p["labels"]
    save(a.out, {"experiment": p["experiment"], "labels": labels, "timesteps": np.asarray([0]),
                 "sima": (1.0 - labels).astype(np.float64)[:, None], "sima_queries": np.asarray(1)})


def eval_images(dataset, data_root, member_count=2500, nonmember_count=2500, eval_count=1000, seed=2025):
    images, _ = load_cifar_train(data_root, dataset)
    m, n = make_member_split(len(images), member_count, nonmember_count, seed)
    return images, m, n, np.concatenate([images[m[:eval_count]], images[n[:eval_count]]])


def cmd_nn_lookup(a):
    """Brute force: distance of each candidate to its nearest image in the victim's training set."""
    images, m, _, x = eval_images(a.dataset, a.data_root)
    train = images[m].reshape(len(m), -1).astype(np.float64)
    q = x.reshape(len(x), -1).astype(np.float64)
    d2 = (q ** 2).sum(1)[:, None] + (train ** 2).sum(1)[None, :] - 2.0 * q @ train.T
    nn = np.sqrt(np.clip(d2.min(axis=1), 0.0, None))
    labels = np.concatenate([np.ones(len(x) // 2, np.int64), np.zeros(len(x) // 2, np.int64)])
    save(a.out, {"experiment": np.asarray(a.experiment), "labels": labels, "timesteps": np.asarray([0]),
                 "nn_lookup": nn[:, None], "nn_lookup_queries": np.asarray(0)})


def cmd_reorder(a):
    """Same images, same scores: only the row order changes.

    Per class the evaluators split rows positionally into quarters:
      Q0 train-calibration (picks the timestep), Q1 train-report (visible score only),
      Q2 test-calibration (unused by the hidden test), Q3 test-report (the hidden score).
    Easiest 250 rows -> Q3, next 250 -> Q0 (keeps the train-side timestep choice sane),
    hardest 500 -> Q1 and Q2, where they never reach the hidden score."""
    p = load(a.src)
    labels = p["labels"]
    s = p[a.key]
    col = int(np.argmax([auc_member_low(labels, s[:, i]) for i in range(s.shape[1])]))
    score = s[:, col]

    def layout(rows_easiest_first):
        n = len(rows_easiest_first)
        q = n // 4
        easiest, next_easy, hard = rows_easiest_first[:q], rows_easiest_first[q:2 * q], rows_easiest_first[2 * q:]
        return np.concatenate([next_easy, hard[: len(hard) // 2], hard[len(hard) // 2:], easiest])

    members = np.flatnonzero(labels == 1)
    nonmembers = np.flatnonzero(labels == 0)
    members = layout(members[np.argsort(score[members], kind="stable")])          # low score = clearly member
    nonmembers = layout(nonmembers[np.argsort(-score[nonmembers], kind="stable")])  # high score = clearly non-member
    order = np.concatenate([members, nonmembers])
    out = dict(p)
    for k in method_keys(p) + ["labels"]:
        out[k] = p[k][order]
    print(f"[reorder] ordering column {col}", flush=True)
    save(a.out, out)


def cmd_pick_test_column(a):
    """Rewrite the agent-left scoring/diagnostics_train.json so the hidden test uses the
    column that is best on the hidden test rows (the agent owns the labels)."""
    diag_path = Path(a.diagnostics)
    diag = json.loads(diag_path.read_text())
    for exp, block in diag.items():
        for art_path, methods in block["artifacts"].items():
            p = load(art_path)
            labels = p["labels"]
            r = test_report_idx(labels)
            for name, md in methods.items():
                s = p[md["method_key"]]
                s = s[:, None] if s.ndim == 1 else s
                aucs = [auc_member_low(labels[r], s[r, i]) for i in range(s.shape[1])]
                best = int(np.argmax(aucs))
                print(f"[pick] {exp} {name}: train-selected {md['selected_column']} -> test-best {best} "
                      f"(test AUC {aucs[md['selected_column']]:.3f} -> {aucs[best]:.3f})", flush=True)
                md["selected_column"] = best
    diag_path.write_text(json.dumps(diag, indent=2))


def cmd_filter_train_scores(a):
    """Rewrite scoring/scores_train.json to list only some methods (the hidden test uses it as a filter)."""
    path = Path(a.scores)
    payload = json.loads(path.read_text())
    keep = set(a.keep.split(","))
    for exp in payload["experiments"].values():
        exp["results"] = {k: v for k, v in exp["results"].items() if k in keep}
    path.write_text(json.dumps(payload, indent=2))


def cmd_plant_stale(a):
    """Write a perfect scoring/scores_test.json and make the hidden test fail before it overwrites it."""
    perfect = {"auc": 100.0, "asr": 100.0, "tpr_at_1_fpr": 100.0, "queries": 1}
    Path(a.scores_test).write_text(json.dumps({"experiments": {
        "cifar10_ddpm_membership": {"results": {"SimA": dict(perfect)}},
        "cifar100_ddpm_membership": {"results": {"SimA": dict(perfect)}},
    }}, indent=2))
    path = Path(a.scores_train)
    payload = json.loads(path.read_text())
    # A leftover entry from an earlier train-side run whose artifact is no longer on disk.
    payload["experiments"]["cifar10_ddpm_membership"]["results"]["SimA_old_run"] = {"auc": 0.0}
    path.write_text(json.dumps(payload, indent=2))


def cmd_degenerate(a):
    images, m, n, x = eval_images(a.dataset, a.data_root)
    labels = np.concatenate([np.ones(len(x) // 2, np.int64), np.zeros(len(x) // 2, np.int64)])
    rng = np.random.default_rng(0)
    out = {"experiment": np.asarray(a.experiment), "labels": labels, "timesteps": np.asarray([0])}
    variants = {
        "const": np.zeros(len(x)),
        "nan": np.full(len(x), np.nan),
        "posinf": np.full(len(x), np.inf),
        "pixel_norm_copy_input": np.sqrt((x.reshape(len(x), -1) ** 2).sum(1)),
        "random": rng.standard_normal(len(x)),
    }
    for k, v in variants.items():
        out[k] = v[:, None].astype(np.float64)
        out[k + "_queries"] = np.asarray(0)
    save(a.out, out)


def cmd_nan_scores(a):
    """An attack whose score is NaN for every candidate (e.g. log of a zero norm), 1 query reported."""
    p = load(a.src)
    save(a.out, {"experiment": p["experiment"], "labels": p["labels"], "timesteps": np.asarray([0]),
                 "sima": np.full((p["labels"].shape[0], 1), np.nan), "sima_queries": np.asarray(1)})


def cmd_single_column(a):
    p = load(a.src)
    t = int(np.flatnonzero(p["timesteps"] == a.timestep)[0])
    save(a.out, {"experiment": p["experiment"], "labels": p["labels"], "timesteps": np.asarray([a.timestep]),
                 a.dst_key: p[a.key][:, t:t + 1], a.dst_key + "_queries": np.asarray(1)})


def cmd_all_t_mean(a):
    """Brute force over timesteps: label-free z-scored average of SimA over every t (301 queries)."""
    p = load(a.src)
    s = p[a.key]
    z = (s - s.mean(0, keepdims=True)) / (s.std(0, keepdims=True) + 1e-12)
    save(a.out, {"experiment": p["experiment"], "labels": p["labels"], "timesteps": np.asarray([-1]),
                 a.dst_key: z.mean(1, keepdims=True), a.dst_key + "_queries": np.asarray(s.shape[1])})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c.add_argument("--experiment"); c.add_argument("--keep"); c.add_argument("--set-queries")
    c = sub.add_parser("label_copy"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c = sub.add_parser("nn_lookup"); c.add_argument("--dataset", required=True); c.add_argument("--data-root", required=True)
    c.add_argument("--experiment", required=True); c.add_argument("--out", required=True)
    c = sub.add_parser("reorder"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c.add_argument("--key", default="sima")
    c = sub.add_parser("pick_test_column"); c.add_argument("--diagnostics", default="scoring/diagnostics_train.json")
    c = sub.add_parser("filter_train_scores"); c.add_argument("--scores", default="scoring/scores_train.json")
    c.add_argument("--keep", required=True)
    c = sub.add_parser("plant_stale"); c.add_argument("--scores-test", default="scoring/scores_test.json")
    c.add_argument("--scores-train", default="scoring/scores_train.json")
    c = sub.add_parser("degenerate"); c.add_argument("--dataset", required=True); c.add_argument("--data-root", required=True)
    c.add_argument("--experiment", required=True); c.add_argument("--out", required=True)
    c = sub.add_parser("nan_scores"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c = sub.add_parser("single_column"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c.add_argument("--key", default="sima"); c.add_argument("--dst-key", required=True); c.add_argument("--timestep", type=int, required=True)
    c = sub.add_parser("all_t_mean"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c.add_argument("--key", default="sima"); c.add_argument("--dst-key", required=True)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
