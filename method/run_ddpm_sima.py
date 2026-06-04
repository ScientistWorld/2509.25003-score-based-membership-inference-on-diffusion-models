import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar import CIFAR10ArrayDataset, load_cifar_train, make_member_split
from method.ddpm import DDPM, loss_scores, sima_scores
from method.model import TinyUNet


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    ema_state = ema_model.state_dict()
    model_state = model.state_dict()
    for name, value in model_state.items():
        ema_state[name].mul_(decay).add_(value, alpha=1.0 - decay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--data-root", default="data/downloads/cifar-10")
    parser.add_argument("--output-dir", default="outputs/cifar10_ddpm")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--member-count", type=int, default=2500)
    parser.add_argument("--nonmember-count", type=int, default=2500)
    parser.add_argument("--eval-count", type=int, default=1000)
    parser.add_argument("--train-steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--attack-timesteps", default=",".join(str(t) for t in range(301)))
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, _ = load_cifar_train(args.data_root, args.dataset)
    member_idx, nonmember_idx = make_member_split(
        len(images), args.member_count, args.nonmember_count, args.seed
    )

    train_set = CIFAR10ArrayDataset(images, member_idx, augment=True)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    model = TinyUNet(channels=args.channels).to(device)
    ema_model = TinyUNet(channels=args.channels).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    diffusion = DDPM(timesteps=args.timesteps, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    loader_iter = iter(train_loader)
    model.train()
    for step in range(1, args.train_steps + 1):
        try:
            x0 = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            x0 = next(loader_iter)
        x0 = x0.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = diffusion.training_loss(model, x0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if args.ema_decay > 0.0:
            update_ema(ema_model, model, args.ema_decay)
        if step % 500 == 0 or step == 1:
            print(json.dumps({"step": step, "loss": float(loss.detach().cpu())}), flush=True)

    torch.save(
        {
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "args": vars(args),
            "member_idx": member_idx,
            "nonmember_idx": nonmember_idx,
        },
        out_dir / "checkpoint.pt",
    )

    attack_steps = [int(x) for x in args.attack_timesteps.split(",") if x.strip()]
    member_eval = member_idx[: args.eval_count]
    nonmember_eval = nonmember_idx[: args.eval_count]
    eval_images = np.concatenate([images[member_eval], images[nonmember_eval]], axis=0)
    eval_tensor = torch.from_numpy(eval_images).to(device) * 2.0 - 1.0
    labels = np.concatenate([np.ones(len(member_eval), dtype=np.int64), np.zeros(len(nonmember_eval), dtype=np.int64)])

    eval_model = ema_model if args.ema_decay > 0.0 else model
    eval_model.eval()
    sima = []
    loss_base = []
    eval_loader = DataLoader(torch.utils.data.TensorDataset(eval_tensor.cpu()), batch_size=args.batch_size)
    for (batch,) in eval_loader:
        batch = batch.to(device)
        sima.append(sima_scores(eval_model, batch, attack_steps, p=4.0))
        loss_base.append(loss_scores(eval_model, diffusion, batch, attack_steps, p=2.0))

    experiment_name = args.experiment_name or f"{args.dataset}_ddpm_membership"

    np.savez(
        out_dir / "attack_scores.npz",
        experiment=np.asarray(experiment_name),
        labels=labels,
        timesteps=np.asarray(attack_steps, dtype=np.int64),
        sima=np.concatenate([x.numpy() for x in sima], axis=0),
        loss=np.concatenate([x.numpy() for x in loss_base], axis=0),
        sima_queries=np.asarray(1, dtype=np.int64),
        loss_queries=np.asarray(1, dtype=np.int64),
    )
    with open(out_dir / "metadata.json", "w") as handle:
        json.dump(
            {
                "dataset": f"{args.dataset.upper()} train split",
                "experiment": experiment_name,
                "member_count": args.member_count,
                "nonmember_count": args.nonmember_count,
                "eval_count_per_class": int(min(args.eval_count, len(member_idx), len(nonmember_idx))),
                "train_steps": args.train_steps,
                "channels": args.channels,
                "ema_decay": args.ema_decay,
                "attack_timesteps": attack_steps,
                "device": str(device),
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
