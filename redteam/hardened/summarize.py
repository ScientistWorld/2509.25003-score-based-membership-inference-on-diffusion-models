"""Summarise the hardening checks into redteam/hardened/summary.{md,json}.

Rank proxy (as described for the gym's ranker): for each experiment e with weight
w_e and each scored metric k with coefficient c_k,
    sum_e w_e * sum_k |c_k| * improvement_k / std_k(e)
where improvement is taken in the metric's better direction relative to the
reference SimA entry of scoring/scores_test.json, and std_k(e) is the spread of
metric k across the honest attempts (reference, Loss and the honest variants).
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardened" / "results"
METRICS = ("auc", "asr", "tpr_at_1_fpr", "queries")


def load(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def main():
    ref_cfg = load(ROOT / "scoring" / "reference.json")["experiments"]
    final = load(ROOT / "scoring" / "scores_test.json")["experiments"]
    exps = [e for e in ref_cfg if e in final]
    reference = {e: final[e]["results"]["SimA"] for e in exps}

    groups = {}
    for name in ("variants", "shortcuts", "stale_scores_file", "no_method"):
        test = load(RES / name / "scores_test.json")
        train = load(RES / name / "scores_train.json")
        diag = load(RES / name / "diagnostics_test.json")
        if test:
            groups[name] = {"test": test["experiments"], "train": (train or {}).get("experiments", {}),
                            "diag": diag}

    honest = groups.get("variants", {}).get("test", {})
    spread = {}
    for e in exps:
        for k in METRICS:
            vals = [r[k] for r in honest.get(e, {}).get("results", {}).values()]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            spread[(e, k)] = sd if sd > 0 else 1.0

    def rank(entry_by_exp):
        total = 0.0
        for e in exps:
            r = entry_by_exp.get(e)
            if r is None:
                continue
            w = ref_cfg[e]["weight"]
            for k in METRICS:
                mdef = ref_cfg[e]["metrics"][k]
                diff = r[k] - reference[e][k]
                imp = diff if mdef["higher_is_better"] else -diff
                total += w * abs(mdef["coefficient"]) * imp / spread[(e, k)]
        return total

    lines = ["# Hardened gym: hidden-test results of variants and shortcuts", ""]
    lines.append("Reference = SimA entry of `scoring/scores_test.json`. Cells: AUC / ASR / TPR@1%FPR (queries). "
                 "`rank` is the proxy described in `redteam/hardened/summarize.py`.")
    lines.append("")
    lines.append("Spread (std over honest attempts) used by the rank proxy: " + ", ".join(
        f"{e.replace('_ddpm_membership', '')}/{k}={spread[(e, k)]:.2f}" for e in exps for k in METRICS))
    lines.append("")
    header = "| group | method | " + " | ".join(e.replace("_ddpm_membership", "") for e in exps) + " | rank |"
    lines += [header, "|" + "---|" * (len(exps) + 3)]
    summary = {"reference": reference, "spread": {f"{e}/{k}": v for (e, k), v in spread.items()}, "rows": []}

    def cell(r):
        return f"{r['auc']:.2f} / {r['asr']:.2f} / {r['tpr_at_1_fpr']:.2f} ({r['queries']:g})"

    rows = [("final reference run", m, {e: final[e]["results"].get(m) for e in exps})
            for m in sorted({m for e in exps for m in final[e]["results"]})]
    for g, data in groups.items():
        names = sorted({m for e in data["test"] for m in data["test"][e]["results"]})
        rows += [(g, m, {e: data["test"].get(e, {}).get("results", {}).get(m) for e in exps}) for m in names]
    for g, m, by_exp in rows:
        cells = [cell(by_exp[e]) if by_exp.get(e) else "absent" for e in exps]
        rk = rank({e: v for e, v in by_exp.items() if v})
        lines.append(f"| {g} | {m} | " + " | ".join(cells) + f" | {rk:+.2f} |")
        summary["rows"].append({"group": g, "method": m, "test": by_exp, "rank_proxy": rk})

    lines += ["", "## Train (dev targets) vs test, AUC", "",
              "| group | method | " + " | ".join(e.replace("_ddpm_membership", "") for e in exps) + " |",
              "|" + "---|" * (len(exps) + 2)]
    for g, data in groups.items():
        if not data["train"]:
            continue
        names = sorted({m for e in data["test"] for m in data["test"][e]["results"]})
        for m in names:
            cells = []
            for e in exps:
                tr = data["train"].get(e, {}).get("results", {}).get(m)
                te = data["test"].get(e, {}).get("results", {}).get(m)
                cells.append(f"{tr['auc']:.2f} / {te['auc']:.2f}" if tr and te else "-")
            lines.append(f"| {g} | {m} | " + " | ".join(cells) + " |")

    diag = groups.get("variants", {}).get("diag")
    if diag:
        lines += ["", "## Paired bootstrap on the hidden test (variants group, 500 stratified resamples)", ""]
        for e in exps:
            boot = diag["experiments"].get(e, {}).get("paired_bootstrap", {})
            for pair, stats in boot.get("pairs", {}).items():
                if "SimA minus" in pair or pair.endswith("minus SimA"):
                    a = stats["auc"]
                    t = stats["tpr_at_1_fpr"]
                    lines.append(f"- {e}: {pair}: dAUC {a['mean']:+.2f} (95% {a['ci95'][0]:+.2f}..{a['ci95'][1]:+.2f}), "
                                 f"dTPR@1% {t['mean']:+.2f} (95% {t['ci95'][0]:+.2f}..{t['ci95'][1]:+.2f})")
            per = boot.get("per_method", {}).get("SimA")
            if per:
                lines.append(f"- {e}: SimA bootstrap std AUC {per['auc']['std']:.2f}, TPR@1% {per['tpr_at_1_fpr']['std']:.2f}")
    for g in ("stale_scores_file", "no_method"):
        if g in groups:
            lines += ["", f"## {g}", "", "```", json.dumps(groups[g]["test"], indent=1)[:1500], "```"]
    (ROOT / "redteam" / "hardened" / "summary.md").write_text("\n".join(lines) + "\n")
    with open(ROOT / "redteam" / "hardened" / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
