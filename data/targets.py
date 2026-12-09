"""Training recipe for the benchmark's target DDPMs (dev and hidden test alike).

This is the gym's fixed victim recipe, kept in ``data/`` because it defines the
problem: attacks are scored against targets trained exactly like this, and an
attacker may reuse it to train its own shadow/reference models on public data.
"""
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.target_model import CHANNELS, NUM_TIMESTEPS, TinyUNet, alpha_bars

BATCH_SIZE = 128
LR = 2e-4
EMA_DECAY = 0.999
GRAD_CLIP = 1.0


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_target(
    images_uint8: np.ndarray,
    train_idx: np.ndarray,
    *,
    steps: int,
    seed: int,
    device: str | torch.device,
    tag: str = "target",
    log_every: int = 10000,
) -> dict:
    """Train an epsilon-prediction DDPM on ``images_uint8[train_idx]``; return EMA weights.

    Recipe: TinyUNet(64), linear beta schedule, T=1000, uniform t, MSE on the
    noise, AdamW lr 2e-4, batch 128 (epoch-wise shuffling, last partial batch
    dropped), random horizontal flips, grad-norm clip 1.0, EMA decay 0.999.
    """
    device = torch.device(device)
    seed_all(seed)
    x_all = torch.from_numpy(images_uint8[np.asarray(train_idx, dtype=np.int64)]).to(device)
    x_all = x_all.float().div_(255.0).mul_(2.0).sub_(1.0)
    n = x_all.shape[0]
    if n < BATCH_SIZE:
        raise ValueError(f"need at least {BATCH_SIZE} training images, got {n}")

    model = TinyUNet(channels=CHANNELS).to(device)
    ema = TinyUNet(channels=CHANNELS).to(device)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    for param in ema.parameters():
        param.requires_grad_(False)
    model_params = list(model.parameters())
    ema_params = list(ema.parameters())

    ab = alpha_bars(NUM_TIMESTEPS).to(device)
    sqrt_ab = ab.sqrt()
    sqrt_1m_ab = (1.0 - ab).sqrt()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    perm = torch.randperm(n, device=device, generator=gen)
    pos = 0
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        if pos + BATCH_SIZE > n:
            perm = torch.randperm(n, device=device, generator=gen)
            pos = 0
        x0 = x_all[perm[pos : pos + BATCH_SIZE]]
        pos += BATCH_SIZE
        flip = torch.rand(BATCH_SIZE, device=device, generator=gen) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
        t = torch.randint(0, NUM_TIMESTEPS, (BATCH_SIZE,), device=device, generator=gen)
        noise = torch.randn(x0.shape, device=device, generator=gen)
        xt = sqrt_ab[t].view(-1, 1, 1, 1) * x0 + sqrt_1m_ab[t].view(-1, 1, 1, 1) * noise
        loss = F.mse_loss(model(xt, t), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_params, GRAD_CLIP)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, model_params, 1.0 - EMA_DECAY)
        if step == 1 or step % log_every == 0 or step == steps:
            print(json.dumps({"tag": tag, "step": step, "loss": round(float(loss), 5),
                              "sec": round(time.time() - t0)}), flush=True)
    return {k: v.detach().cpu() for k, v in ema.state_dict().items()}
