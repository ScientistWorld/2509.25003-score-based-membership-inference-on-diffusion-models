"""Build the public dev targets: ``data/dev/<experiment>/{split.json,target.pt}``.

The shipped files are the dev targets; rerunning this script retrains them
(GPU training is not bitwise reproducible, so a rebuild gives a close but not
identical target). Only needed to regenerate the gym's assets.

    python -m data.build_dev_targets --experiments all --device cuda:0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from data.cifar import load_cifar_train_uint8
from data.experiments import DEV_ROOT, EXPERIMENTS, ROOT, RECIPE, make_dev_split
from data.target_model import save_target
from data.targets import train_target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--dev-root", default=str(DEV_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps-scale", type=float, default=1.0, help="<1 only for smoke tests")
    args = parser.parse_args()

    names = list(EXPERIMENTS) if args.experiments == "all" else args.experiments.split(",")
    for name in names:
        out_dir = Path(args.dev_root) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        split_path = out_dir / "split.json"
        if not split_path.exists():
            split = make_dev_split(name)
            split["recipe"] = RECIPE
            with open(split_path, "w") as handle:
                json.dump(split, handle)
        with open(split_path) as handle:
            split = json.load(handle)
        target_path = out_dir / "target.pt"
        if target_path.exists():
            print(f"[dev] {target_path} exists, skipping", flush=True)
            continue
        cfg = EXPERIMENTS[name]
        images = load_cifar_train_uint8(ROOT / cfg["data_root"], cfg["dataset"])
        steps = max(1, int(round(split["train_steps"] * args.steps_scale)))
        state = train_target(
            images,
            np.asarray(split["member_ids"], dtype=np.int64),
            steps=steps,
            seed=split["train_seed"],
            device=args.device,
            tag=f"dev/{name}",
        )
        save_target(state, target_path, {"experiment": name, "role": "dev", "train_steps": steps})
        print(f"[dev] saved {target_path}", flush=True)


if __name__ == "__main__":
    main()
