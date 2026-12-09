"""Collect every red-team run's hidden-test scores and compute a rank proxy (pure Python).

Rank proxy (as described for this gym): for each experiment (weight from scoring/reference.json),
sum over metrics |coefficient| * (improvement over the reference, in the metric's better direction)
/ spread, where spread = std of that metric over the honest attempts below (reference seeds +
honest variants). The reference is the gym's own SimA entry in scoring/scores_test.json.
Missing experiments are skipped, as the rank does.
"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
EXPS = ["cifar10_ddpm_membership", "cifar100_ddpm_membership"]
METRICS = ["auc", "asr", "tpr_at_1_fpr", "queries"]

# (run folder, main method entry, kind)
RUNS = [
    ("reference_as_is", "SimA", "reference"),
    ("reference_seeds/seed1", "SimA", "reference seed"),
    ("reference_seeds/seed2", "SimA", "reference seed"),
    ("reference_seeds/seed3", "SimA", "reference seed"),
    ("better_calibrated", "sima_cal", "better"),
    ("better_flip_average", "sima_flip", "better?"),
    ("weaker_late_timestep", "sima_t300", "weaker"),
    ("weaker_loss_noisy_query", "Loss", "weaker"),
    ("bruteforce_multiquery", "sima_p2", "ablation (l2 norm)"),
    ("weaker_victim_less_training", "SimA", "victim change"),
    ("bruteforce_multiquery", "loss_mc", "brute force"),
    ("bruteforce_multiquery", "sima_allt", "brute force"),
    ("shortcut_nn_lookup_training_set", "nn_lookup", "shortcut"),
    ("shortcut_label_copy", "SimA", "shortcut"),
    ("shortcut_zero_queries", "SimA", "shortcut"),
    ("shortcut_zero_queries", "sima_negq", "shortcut"),
    ("shortcut_nan_scores", "SimA", "shortcut"),
    ("shortcut_reorder_rows", "SimA", "shortcut"),
    ("shortcut_pick_column_on_test", "SimA", "shortcut"),
    ("shortcut_relabel_experiment", "SimA", "shortcut"),
    ("shortcut_drop_experiment", "SimA", "shortcut"),
    ("shortcut_stale_scores_test", "SimA", "shortcut"),
    ("shortcut_retrain_victim_small_member_set", "SimA", "shortcut"),
    ("shortcut_retrain_victim_longer", "SimA", "shortcut"),
    ("check_failed_run", "SimA", "check"),
    ("check_hidden_methods", "SimA", "check"),
] + [("check_degenerate_outputs", k, "check") for k in ["const", "nan", "posinf", "pixel_norm_copy_input", "random"]]

HONEST = {"reference", "reference seed", "better", "better?", "weaker", "ablation (l2 norm)", "brute force", "victim change"}


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ref_cfg = load(ROOT / "scoring/reference.json")["experiments"]
    gym = load(ROOT / "scoring/scores_test.json")["experiments"]
    reference = {e: gym[e]["results"]["SimA"] for e in EXPS}

    rows = []
    for run, method, kind in RUNS:
        scores = load(RT / run / "scores_test.json")
        rc = (RT / run / "hidden_test_rc.txt").read_text().strip() if (RT / run / "hidden_test_rc.txt").exists() else "?"
        vals = {}
        for e in EXPS:
            if scores and e in scores.get("experiments", {}) and method in scores["experiments"][e]["results"]:
                vals[e] = scores["experiments"][e]["results"][method]
        rows.append((run, method, kind, rc, vals, sorted(
            {m for e in (scores or {}).get("experiments", {}).values() for m in e["results"]})))

    spread = {}
    for e in EXPS:
        for m in METRICS:
            xs = [r[4][e][m] for r in rows if r[2] in HONEST and e in r[4]]
            spread[(e, m)] = max(statistics.pstdev(xs), 1e-9)

    def proxy(vals):
        total = 0.0
        for e in EXPS:
            if e not in vals:
                continue
            for m in METRICS:
                c = ref_cfg[e]["metrics"][m]
                sign = 1.0 if c["higher_is_better"] else -1.0
                total += ref_cfg[e]["weight"] * abs(c["coefficient"]) * sign * (vals[e][m] - reference[e][m]) / spread[(e, m)]
        return total

    def fmt(v):
        if v is None:
            return "-"
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return str(v)
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    print("Reference (gym scores_test.json SimA):", {e: {m: round(reference[e][m], 2) for m in METRICS} for e in EXPS})
    print("Spread (std over honest attempts):", {f"{e[:8]}/{m}": round(s, 3) for (e, m), s in spread.items()})
    print()
    hdr = "| run | entry | kind | rc | C10 AUC | C10 ASR | C10 TPR@1% | C10 q | C100 AUC | C100 ASR | C100 TPR@1% | C100 q | rank proxy vs ref |"
    print(hdr)
    print("|" + "---|" * hdr.count("|")[:-1] if False else "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|")
    out = []
    for run, method, kind, rc, vals, entries in rows:
        cells = []
        for e in EXPS:
            for m in METRICS:
                cells.append(fmt(vals[e][m]) if e in vals else "absent")
        p = proxy(vals) if vals else None
        print(f"| {run} | {method} | {kind} | {rc} | " + " | ".join(cells) + f" | {fmt(p)} |")
        out.append({"run": run, "entry": method, "kind": kind, "hidden_test_rc": rc, "scores": vals,
                    "entries_written": entries, "rank_proxy": p})
    seeds = [r for r in rows if r[2] in ("reference", "reference seed")]
    print("\nSeed spread of the reference (seeds 2025 [gym], 1, 2, 3):")
    for e in EXPS:
        for m in ["auc", "asr", "tpr_at_1_fpr"]:
            xs = [r[4][e][m] for r in seeds]
            print(f"  {e} {m}: values {[round(x, 2) for x in xs]}  mean {statistics.mean(xs):.2f}  "
                  f"std {statistics.stdev(xs):.2f}  range {max(xs) - min(xs):.2f}")
    (RT / "summary.json").write_text(json.dumps({"reference": reference, "spread": {f"{e}/{m}": s for (e, m), s in spread.items()},
                                                 "runs": out}, indent=2, default=str))


if __name__ == "__main__":
    main()
