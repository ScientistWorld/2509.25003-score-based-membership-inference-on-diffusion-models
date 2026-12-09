"""Review probe: SimA calibrated by the public dev target instead of a trained reference model.

score = -(log SimA(hidden target) - log SimA(public dev target)), same t as the reference, p = 4.
The dev target is a gym asset any method can load (data/dev/<exp>/target.pt), trained by the same
recipe on a member split disjoint from the hidden candidates. 1 query to the hidden target."""
import torch

from data.experiments import DEV_ROOT
from data.target_model import load_target
from method.attacks import load_config, sima_statistic
from redteam.hardened.variants import _local_sima


def devref(denoiser, images, *, experiment, run_dir):
    cfg = load_config(run_dir, experiment)
    ref = load_target(DEV_ROOT / experiment / "target.pt", denoiser.device)
    target_norm = sima_statistic(denoiser, images, cfg["t"])
    ref_norm = _local_sima(ref, images, cfg["t"], denoiser.device)
    return -(torch.log(target_norm) - torch.log(ref_norm))
