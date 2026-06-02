import torch
import torch.nn.functional as F


def linear_beta_schedule(steps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, steps, dtype=torch.float32)


class DDPM:
    def __init__(self, timesteps: int = 1000, device: str | torch.device = "cpu"):
        self.timesteps = timesteps
        self.device = torch.device(device)
        self.betas = linear_beta_schedule(timesteps).to(self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        shape = (t.shape[0],) + (1,) * (x0.ndim - 1)
        a = self.sqrt_alpha_bars[t].view(shape)
        s = self.sqrt_one_minus_alpha_bars[t].view(shape)
        return a * x0 + s * noise

    def training_loss(self, model: torch.nn.Module, x0: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = model(xt, t)
        return F.mse_loss(pred, noise)


@torch.no_grad()
def sima_scores(model: torch.nn.Module, images: torch.Tensor, timesteps: list[int], p: float = 4.0) -> torch.Tensor:
    rows = []
    for t_value in timesteps:
        t = torch.full((images.shape[0],), int(t_value), device=images.device, dtype=torch.long)
        eps = model(images, t)
        score = eps.abs().pow(p).flatten(1).sum(dim=1).pow(1.0 / p)
        rows.append(score.detach().cpu())
    return torch.stack(rows, dim=1)


@torch.no_grad()
def loss_scores(model: torch.nn.Module, diffusion: DDPM, images: torch.Tensor, timesteps: list[int], p: float = 2.0) -> torch.Tensor:
    rows = []
    for t_value in timesteps:
        t = torch.full((images.shape[0],), int(t_value), device=images.device, dtype=torch.long)
        noise = torch.randn_like(images)
        xt = diffusion.q_sample(images, t, noise)
        eps = model(xt, t)
        score = (eps - noise).abs().pow(p).flatten(1).sum(dim=1).pow(1.0 / p)
        rows.append(score.detach().cpu())
    return torch.stack(rows, dim=1)
