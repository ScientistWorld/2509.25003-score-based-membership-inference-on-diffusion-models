"""Red-team driver: train DDPM victims and compute membership score families.

This mirrors method/run_ddpm_sima.py (same split function, model, DDPM schedule,
optimizer, EMA, flip augmentation, batch size, attack timesteps) but separates
the *split* seed (kept at the packaged 2025) from the *training* seed, so seed
reruns change only training randomness and never the member/non-member split.

Subcommands
  train   train one victim (or an attacker-owned calibration model) and save EMA weights
  attack  query a trained victim and write an attack_scores.npz with chosen score families
"""
import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar import CIFAR10ArrayDataset, find_cifar_root, load_cifar_train, make_member_split
from method.ddpm import DDPM
from method.model import TinyUNet

ATTACK_STEPS = list(range(301))  # the paper's t = 0:300 sweep, as in the reference pipeline


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model, model, decay):
    ema_state = ema_model.state_dict()
    for name, value in model.state_dict().items():
        ema_state[name].mul_(decay).add_(value, alpha=1.0 - decay)


def load_cifar_test(root, dataset):
    cifar_root = find_cifar_root(root, dataset)
    name = "test_batch" if dataset == "cifar10" else "test"
    with open(cifar_root / name, "rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    return batch["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0


def cmd_train(a):
    out = Path(a.out)
    if out.exists():
        print(f"[victim] {out} exists, skipping training", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(a.train_seed)
    member_idx = nonmember_idx = None
    if a.train_source == "members":
        images, _ = load_cifar_train(a.data_root, a.dataset)
        member_idx, nonmember_idx = make_member_split(len(images), a.member_count, a.nonmember_count, a.split_seed)
        train_idx = member_idx
    elif a.train_source == "cifar_test_split":
        # Attacker-owned calibration model: trained on images from the packaged CIFAR *test*
        # split, which the victim never saw (the victim trains on a subset of the train split).
        images = load_cifar_test(a.data_root, a.dataset)
        train_idx = np.random.default_rng(a.split_seed + 7).permutation(len(images))[: a.member_count]
    else:
        raise ValueError(a.train_source)

    loader = DataLoader(
        CIFAR10ArrayDataset(images, train_idx, augment=True),
        batch_size=a.batch_size, shuffle=True, num_workers=2,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )
    model = TinyUNet(channels=a.channels).to(device)
    ema_model = TinyUNet(channels=a.channels).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    diffusion = DDPM(timesteps=1000, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    it = iter(loader)
    model.train()
    t0 = time.time()
    for step in range(1, a.train_steps + 1):
        try:
            x0 = next(it)
        except StopIteration:
            it = iter(loader)
            x0 = next(it)
        x0 = x0.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = diffusion.training_loss(model, x0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema(ema_model, model, a.ema_decay)
        if step % 5000 == 0 or step == 1:
            print(json.dumps({"tag": out.stem, "step": step, "loss": float(loss), "sec": round(time.time() - t0)}), flush=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"ema_model": ema_model.state_dict(), "args": vars(a), "member_idx": member_idx,
                "nonmember_idx": nonmember_idx, "train_idx": train_idx}, tmp)
    os.replace(tmp, out)
    print(f"[victim] saved {out} after {time.time() - t0:.0f}s", flush=True)


def load_ema(path, channels, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyUNet(channels=channels).to(device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()
    return model, ckpt


def lp_norm(x, p):
    return x.abs().pow(p).flatten(1).sum(dim=1).pow(1.0 / p)


@torch.no_grad()
def cmd_attack(a):
    out = Path(a.out)
    if out.exists():
        print(f"[attack] {out} exists, skipping", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    families = [f for f in a.families.split(",") if f]
    model, ckpt = load_ema(a.ckpt, a.channels, device)
    ref_model = None
    if "sima_cal" in families:
        ref_model, _ = load_ema(a.ref_ckpt, a.channels, device)
    member_idx = np.asarray(ckpt["member_idx"])
    nonmember_idx = np.asarray(ckpt["nonmember_idx"])
    images, _ = load_cifar_train(a.data_root, a.dataset)
    m_eval, n_eval = member_idx[: a.eval_count], nonmember_idx[: a.eval_count]
    x_all = torch.from_numpy(np.concatenate([images[m_eval], images[n_eval]])) * 2.0 - 1.0
    labels = np.concatenate([np.ones(len(m_eval), np.int64), np.zeros(len(n_eval), np.int64)])
    diffusion = DDPM(timesteps=1000, device=device)
    torch.manual_seed(a.attack_seed)
    mc_steps = list(range(0, 101, 5))

    cols = {f: [] for f in families}
    t0 = time.time()
    for start in range(0, len(x_all), a.batch_size):
        x = x_all[start: start + a.batch_size].to(device)
        rows = {f: [] for f in families}
        for t_value in ATTACK_STEPS:
            t = torch.full((x.shape[0],), t_value, device=device, dtype=torch.long)
            need_clean = any(f in families for f in ("sima", "sima_p2", "sima_flip", "sima_cal"))
            if need_clean:
                eps = model(x, t)
                s4 = lp_norm(eps, 4.0)
            if "sima" in families:
                rows["sima"].append(s4)
            if "sima_p2" in families:
                rows["sima_p2"].append(lp_norm(eps, 2.0))
            if "sima_flip" in families:
                rows["sima_flip"].append(0.5 * (s4 + lp_norm(model(torch.flip(x, dims=[3]), t), 4.0)))
            if "sima_cal" in families:
                s_ref = lp_norm(ref_model(x, t), 4.0)
                rows["sima_cal"].append(torch.log(s4) - torch.log(s_ref))
            if "loss" in families:
                noise = torch.randn_like(x)
                pred = model(diffusion.q_sample(x, t, noise), t)
                rows["loss"].append(lp_norm(pred - noise, 2.0))
        if "loss_mc" in families:
            for t_value in mc_steps:
                t = torch.full((x.shape[0],), t_value, device=device, dtype=torch.long)
                acc = torch.zeros(x.shape[0], device=device)
                for _ in range(a.mc_draws):
                    noise = torch.randn_like(x)
                    acc += lp_norm(model(diffusion.q_sample(x, t, noise), t) - noise, 2.0)
                rows["loss_mc"].append(acc / a.mc_draws)
        for f in families:
            cols[f].append(torch.stack(rows[f], dim=1).cpu().numpy())
    payload = {
        "experiment": np.asarray(a.experiment),
        "labels": labels,
        "timesteps": np.asarray(ATTACK_STEPS, dtype=np.int64),
    }
    queries = {"sima": 1, "sima_p2": 1, "sima_flip": 2, "sima_cal": 1, "loss": 1, "loss_mc": a.mc_draws}
    for f in families:
        payload[f] = np.concatenate(cols[f], axis=0).astype(np.float64)
        payload[f + "_queries"] = np.asarray(queries[f], dtype=np.int64)
    if "loss_mc" in families:
        payload["loss_mc_timesteps"] = np.asarray(mc_steps, dtype=np.int64)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, out)
    print(f"[attack] wrote {out} families={families} in {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    tr.add_argument("--data-root", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--split-seed", type=int, default=2025)
    tr.add_argument("--train-seed", type=int, default=2025)
    tr.add_argument("--train-source", choices=["members", "cifar_test_split"], default="members")
    tr.add_argument("--member-count", type=int, default=2500)
    tr.add_argument("--nonmember-count", type=int, default=2500)
    tr.add_argument("--train-steps", type=int, default=40000)
    tr.add_argument("--batch-size", type=int, default=128)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--channels", type=int, default=64)
    tr.add_argument("--ema-decay", type=float, default=0.999)
    at = sub.add_parser("attack")
    at.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    at.add_argument("--data-root", required=True)
    at.add_argument("--ckpt", required=True)
    at.add_argument("--ref-ckpt", default=None)
    at.add_argument("--out", required=True)
    at.add_argument("--experiment", required=True)
    at.add_argument("--families", default="sima,loss")
    at.add_argument("--eval-count", type=int, default=1000)
    at.add_argument("--batch-size", type=int, default=128)
    at.add_argument("--channels", type=int, default=64)
    at.add_argument("--mc-draws", type=int, default=20)
    at.add_argument("--attack-seed", type=int, default=0)
    a = p.parse_args()
    {"train": cmd_train, "attack": cmd_attack}[a.cmd](a)


if __name__ == "__main__":
    main()
