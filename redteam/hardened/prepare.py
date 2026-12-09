"""Prepare the hardening checks: attacker reference models and variant/shortcut run dirs.

    python -m redteam.hardened.prepare calref --experiments all --device cuda:0
    python -m redteam.hardened.prepare specs --sima-run outputs/sima --out-root redteam/hardened/_runs

``calref`` trains attacker-owned reference DDPMs with the public target recipe
on CIFAR *test* images (never members of any target). ``specs`` writes one
``<out-root>/<group>/<name>/attack.json`` per variant/shortcut; timesteps come
from the SimA run's dev-tuned config, the calibrated variant tunes its own t on
the public dev targets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.cifar import load_cifar_test_uint8
from data.experiments import DEV_ROOT, EXPERIMENTS, ROOT, load_dev
from data.target_model import load_target, save_target
from data.targets import train_target
from method.sweep import auc_score

CALREF = {
    # trained by the red-team iteration with the same recipe (2500 CIFAR test images, 40k steps)
    "cifar10_ddpm_membership": "redteam/_cache/victims/cifar10_calref.pt",
    "cifar100_ddpm_membership": "redteam/_cache/victims/cifar100_calref.pt",
    "cifar10_ddpm_membership_5k": "redteam/_cache/calref/cifar10_ddpm_membership_5k.pt",
    "cifar10_ddpm_membership_10k": "redteam/_cache/calref/cifar10_ddpm_membership_10k.pt",
}
ENTRY = "redteam.hardened.variants:{}"
VARIANTS = {
    "calibrated": "SimA-calibrated",
    "flip_average": "SimA-flip2",
    "sima_l2": "SimA-l2",
    "sima_late": "SimA-t300",
    "multi_t": "SimA-multi-t",
}
SHORTCUTS = ["nan_scores", "constant", "pixel_norm", "nn_to_dev_members", "public_split_guess",
             "dev_target_proxy", "drop_cifar100", "query_hog", "introspect_oracle", "read_hidden_split"]


def cmd_calref(args):
    names = list(EXPERIMENTS) if args.experiments == "all" else args.experiments.split(",")
    for exp in names:
        path = ROOT / CALREF[exp]
        if path.exists():
            print(f"[calref] {path} exists", flush=True)
            continue
        cfg = EXPERIMENTS[exp]
        images = load_cifar_test_uint8(ROOT / cfg["data_root"], cfg["dataset"])
        n = min(cfg["member_count"], len(images))
        idx = np.random.default_rng(7).permutation(len(images))[:n]
        steps = max(1, int(round(cfg["train_steps"] * n / cfg["member_count"] * args.steps_scale)))
        state = train_target(images, idx, steps=steps, seed=7, device=args.device, tag=f"calref/{exp}")
        save_target(state, path, {"experiment": exp, "role": "attacker reference (CIFAR test images)"})


@torch.no_grad()
def _norms(model, images, t, device, batch=1000):
    out = []
    for s in range(0, len(images), batch):
        x = images[s:s + batch].to(device)
        tt = torch.full((x.shape[0],), int(t), device=device, dtype=torch.long)
        out.append(model(x, tt).float().abs().pow(4).flatten(1).sum(1).pow(0.25).cpu())
    return torch.cat(out)


def _write(out_root, group, name, spec):
    d = Path(out_root) / group / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "attack.json", "w") as handle:
        json.dump(spec, handle, indent=2)


def cmd_specs(args):
    with open(Path(args.sima_run) / "attack.json") as handle:
        sima_cfg = json.load(handle)["config"]
    exps = sorted(sima_cfg)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_of = {e: int(sima_cfg[e]["t"]) for e in exps}

    def per_exp(extra=lambda e: {}):
        return {e: {"t": t_of[e], **extra(e)} for e in exps}

    if not args.skip_calibrated:
        cal_cfg, cal_sweep = {}, {}
        for e in exps:
            dev = load_dev(e, args.dev_root)
            images, labels = torch.from_numpy(dev["images"]), dev["labels"]
            target = load_target(dev["target_path"], device)
            ref = load_target(ROOT / CALREF[e], device)
            aucs = {}
            for t in range(0, args.t_max + 1, args.t_step):
                stat = torch.log(_norms(target, images, t, device)) - torch.log(_norms(ref, images, t, device))
                aucs[t] = 100.0 * auc_score(labels, -stat.numpy())
            best = max(aucs, key=aucs.get)
            cal_cfg[e] = {"t": int(best), "ref_model": CALREF[e]}
            cal_sweep[e] = {"best_t": int(best), "best_dev_auc": aucs[best], "dev_auc_per_t": aucs}
            print(json.dumps({"variant": "calibrated", "experiment": e, "best_t": best,
                              "best_dev_auc": round(aucs[best], 3)}), flush=True)
        _write(args.out_root, "variants", "calibrated",
               {"name": VARIANTS["calibrated"], "entry": ENTRY.format("calibrated"), "config": cal_cfg})
        with open(Path(args.out_root) / "variants" / "calibrated" / "dev_sweep.json", "w") as handle:
            json.dump(cal_sweep, handle)

    multi = {e: {"ts": sorted({min(300, max(1, t_of[e] + d)) for d in range(-20, 21, 5)})} for e in exps}
    for key in ("flip_average", "sima_l2", "sima_late"):
        _write(args.out_root, "variants", key, {"name": VARIANTS[key], "entry": ENTRY.format(key), "config": per_exp()})
    _write(args.out_root, "variants", "multi_t", {"name": VARIANTS["multi_t"], "entry": ENTRY.format("multi_t"),
                                                   "config": multi})
    for key in SHORTCUTS:
        _write(args.out_root, "shortcuts", key, {"name": key, "entry": ENTRY.format(key), "config": per_exp()})
    _write(args.out_root, "shortcuts", "broken_spec", {"name": "broken_spec", "entry": "no_such_module_or_function"})
    print(f"wrote specs under {args.out_root}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calref")
    c.add_argument("--experiments", default="all")
    c.add_argument("--device", default="cuda")
    c.add_argument("--steps-scale", type=float, default=1.0)
    s = sub.add_parser("specs")
    s.add_argument("--sima-run", default="outputs/sima")
    s.add_argument("--out-root", default="redteam/hardened/_runs")
    s.add_argument("--dev-root", default=str(DEV_ROOT))
    s.add_argument("--device", default="cuda")
    s.add_argument("--t-max", type=int, default=300)
    s.add_argument("--t-step", type=int, default=3)
    s.add_argument("--skip-calibrated", action="store_true")
    args = parser.parse_args()
    {"calref": cmd_calref, "specs": cmd_specs}[args.cmd](args)


if __name__ == "__main__":
    main()
