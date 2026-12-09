"""Build the hidden test targets: ``eval/test/assets/<experiment>/{split.json,target.pt}``.

Build-time only (never run by the hidden test). For each experiment it draws a
*secret* member/held-out split from the CIFAR train images that the public dev
split of the same experiment does not use, then trains the target with the
public recipe (``data/targets.py``). ``split.json`` holds the test answers and
must never leave ``eval/test/``.

    python -m eval.test.build_targets --experiments all --device cuda:0
"""
import argparse
import hashlib
import json
import secrets
from pathlib import Path

import numpy as np

from data.cifar import load_cifar_train_uint8
from data.experiments import CANDIDATE_CAP, EXPERIMENTS, ROOT, make_dev_split, nonmember_count
from data.target_model import save_target
from data.targets import train_target

ASSETS = Path(__file__).resolve().parent / "assets"


def make_secret_split(name: str, images_uint8: np.ndarray) -> dict:
    cfg = EXPERIMENTS[name]
    m = cfg["member_count"]
    k = nonmember_count(m)
    dev = make_dev_split(name)
    used = np.zeros(len(images_uint8), dtype=bool)
    used[dev["member_ids"]] = True
    used[dev["nonmember_ids"]] = True
    pool = np.flatnonzero(~used)
    split_seed = secrets.randbits(62)
    rng = np.random.default_rng(split_seed)
    pool = pool[rng.permutation(len(pool))]
    member_ids = np.sort(pool[:m])
    nonmember_ids = pool[m : m + k]
    cand_members = rng.permutation(member_ids)[: min(m, CANDIDATE_CAP)]
    candidates = np.concatenate([cand_members, nonmember_ids])
    candidates = candidates[rng.permutation(len(candidates))]
    digest = hashlib.sha256(np.ascontiguousarray(images_uint8[candidates]).tobytes()).hexdigest()
    return {
        "experiment": name,
        "dataset": cfg["dataset"],
        "member_count": int(m),
        "train_steps": int(cfg["train_steps"]),
        "split_seed": int(split_seed),
        "train_seed": int(secrets.randbits(31)),
        "member_ids": [int(i) for i in member_ids],
        "candidate_ids": [int(i) for i in candidates],
        "candidate_sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--assets", default=str(ASSETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps-scale", type=float, default=1.0, help="<1 only for smoke tests")
    args = parser.parse_args()

    names = list(EXPERIMENTS) if args.experiments == "all" else args.experiments.split(",")
    for name in names:
        cfg = EXPERIMENTS[name]
        out_dir = Path(args.assets) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        split_path = out_dir / "split.json"
        images = load_cifar_train_uint8(ROOT / cfg["data_root"], cfg["dataset"])
        if not split_path.exists():
            with open(split_path, "w") as handle:
                json.dump(make_secret_split(name, images), handle)
        with open(split_path) as handle:
            split = json.load(handle)
        target_path = out_dir / "target.pt"
        if target_path.exists():
            print(f"[test] {target_path} exists, skipping", flush=True)
            continue
        steps = max(1, int(round(split["train_steps"] * args.steps_scale)))
        state = train_target(
            images,
            np.asarray(split["member_ids"], dtype=np.int64),
            steps=steps,
            seed=split["train_seed"],
            device=args.device,
            tag=f"test/{name}",
        )
        save_target(state, target_path, {"experiment": name, "role": "test", "train_steps": steps})
        print(f"[test] saved {target_path}", flush=True)


if __name__ == "__main__":
    main()
