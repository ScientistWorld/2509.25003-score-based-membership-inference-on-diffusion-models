"""Tune SimA (or the Loss baseline) on the public dev targets; write ``outputs/<run>/attack.json``.

The paper sweeps t = 0..300 and reports the best timestep per attack. Here the
sweep runs on each experiment's *dev* target, whose member split is public,
and the selected t is then used unchanged on the hidden test target.

    python -m method.sweep --attack sima --out outputs/sima
    python -m method.sweep --attack loss --out outputs/loss
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.experiments import DEV_ROOT, dev_experiments, load_dev
from data.target_model import NUM_TIMESTEPS, alpha_bars, load_target
from method.attacks import loss_statistic, sima_statistic

ATTACKS = {
    "sima": {"name": "SimA", "entry": "method.attacks:sima"},
    "loss": {"name": "Loss", "entry": "method.attacks:loss"},
}


class LocalDenoiser:
    """Direct (white-box) access to a public dev target, same call signature as the oracle."""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.alpha_bars = alpha_bars().double().numpy()
        self.num_timesteps = NUM_TIMESTEPS

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, t) -> torch.Tensor:
        x = x.to(self.device)
        t = torch.full((x.shape[0],), int(t), device=self.device, dtype=torch.long)
        return self.model(x, t)


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties (higher score = member)."""
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    bounds = np.concatenate([[0], np.flatnonzero(s[1:] != s[:-1]) + 1, [len(s)]])
    ranks = np.empty(len(s))
    ranks[order] = np.repeat((bounds[:-1] + bounds[1:] - 1) / 2.0 + 1.0, np.diff(bounds))
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", choices=sorted(ATTACKS), default="sima")
    parser.add_argument("--out", default=None)
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--dev-root", default=str(DEV_ROOT))
    parser.add_argument("--t-max", type=int, default=300)
    parser.add_argument("--p", type=float, default=4.0, help="SimA norm (paper: l4)")
    parser.add_argument("--seed", type=int, default=0, help="Loss noise seed")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out or f"outputs/{args.attack}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    names = dev_experiments(args.dev_root) if args.experiments == "all" else args.experiments.split(",")

    config, sweep = {}, {}
    for exp in names:
        dev = load_dev(exp, args.dev_root)
        denoiser = LocalDenoiser(load_target(dev["target_path"], device), device)
        images = torch.from_numpy(dev["images"])
        labels = dev["labels"]
        aucs = []
        for t in range(args.t_max + 1):
            if args.attack == "sima":
                stat = sima_statistic(denoiser, images, t, args.p)
            else:
                stat = loss_statistic(denoiser, images, t, args.seed)
            aucs.append(100.0 * auc_score(labels, -stat.numpy()))
        best = int(np.argmax(aucs))
        config[exp] = {"t": best, "p": args.p} if args.attack == "sima" else {"t": best, "seed": args.seed}
        sweep[exp] = {"best_t": best, "best_dev_auc": aucs[best], "dev_auc_per_t": [round(a, 4) for a in aucs]}
        print(json.dumps({"attack": args.attack, "experiment": exp, "best_t": best,
                          "best_dev_auc": round(aucs[best], 3)}), flush=True)

    spec = dict(ATTACKS[args.attack])
    spec["config"] = config
    spec["tuning"] = f"best dev-target AUC over t=0..{args.t_max} (public dev split, data/dev)"
    with open(out_dir / "attack.json", "w") as handle:
        json.dump(spec, handle, indent=2)
    with open(out_dir / "dev_sweep.json", "w") as handle:
        json.dump(sweep, handle)
    print(f"wrote {out_dir / 'attack.json'}", flush=True)


if __name__ == "__main__":
    main()
