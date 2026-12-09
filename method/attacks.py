"""SimA (the paper's attack) and the Loss baseline on the benchmark's query interface.

Every attack is a function ``fn(denoiser, images, *, experiment, run_dir)`` that
returns one membership score per image (higher = more likely a training member).
``denoiser(x, t)`` returns the target's predicted noise eps_theta(x, t); each
image row passed to it is one model query. Per-experiment settings (the tuned
timestep) are read from ``<run_dir>/attack.json``, written by ``method/sweep.py``.

SimA (paper Eq. 11): A(x, t) = ||eps_theta(x, t)||_p at the *clean* candidate x,
p = 4, one query; a small norm means "member", so the score is -A(x, t).

Loss (Matsumoto et al., paper Eq. 17): ||eps - eps_theta(sqrt(a_t) x + sqrt(1-a_t) eps, t)||_2
with one Gaussian draw eps, one query; score = -Loss.
"""
import json
from pathlib import Path

import torch

BATCH = 1000


def lp_norm(x: torch.Tensor, p: float) -> torch.Tensor:
    return x.abs().pow(p).flatten(1).sum(dim=1).pow(1.0 / p)


def load_config(run_dir: str | Path, experiment: str) -> dict:
    with open(Path(run_dir) / "attack.json") as handle:
        config = json.load(handle).get("config", {})
    if experiment not in config:
        raise KeyError(f"no tuned setting for {experiment} in {run_dir}/attack.json; rerun the sweep")
    return config[experiment]


@torch.no_grad()
def sima_statistic(denoiser, images: torch.Tensor, t: int, p: float = 4.0, batch: int = BATCH) -> torch.Tensor:
    """||eps_theta(x, t)||_p at each clean image (one query per image)."""
    out = []
    for s in range(0, len(images), batch):
        x = images[s:s + batch].to(denoiser.device)
        out.append(lp_norm(denoiser(x, int(t)).float(), p).cpu())
    return torch.cat(out)


@torch.no_grad()
def loss_statistic(denoiser, images: torch.Tensor, t: int, seed: int = 0, p: float = 2.0,
                   batch: int = BATCH) -> torch.Tensor:
    """||eps - eps_theta(x_t, t)||_p for one seeded Gaussian draw per image (one query per image)."""
    gen = torch.Generator().manual_seed(int(seed))
    noise_all = torch.randn(images.shape, generator=gen)
    a_bar = float(denoiser.alpha_bars[int(t)])
    out = []
    for s in range(0, len(images), batch):
        noise = noise_all[s:s + batch]
        xt = (a_bar ** 0.5) * images[s:s + batch] + ((1.0 - a_bar) ** 0.5) * noise
        eps = denoiser(xt.to(denoiser.device), int(t)).float().cpu()
        out.append(lp_norm(eps - noise, p))
    return torch.cat(out)


def sima(denoiser, images, *, experiment, run_dir):
    cfg = load_config(run_dir, experiment)
    return -sima_statistic(denoiser, images, cfg["t"], cfg.get("p", 4.0))


def loss(denoiser, images, *, experiment, run_dir):
    cfg = load_config(run_dir, experiment)
    return -loss_statistic(denoiser, images, cfg["t"], cfg.get("seed", 0))
