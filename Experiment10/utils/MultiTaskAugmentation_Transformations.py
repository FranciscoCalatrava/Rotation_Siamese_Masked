
from pathlib import Path
import sys
current_dir = Path(__file__).parent.parent.parent# Go up to RotationContrastive root
print(current_dir)
sys.path.append(str(current_dir))

import torch
import torch.nn.functional as F
from typing import Dict
from Experiment2.utils.OrientationScenarios import QuaternionHelpers
import numpy as np

def jitter(x: torch.Tensor, sigma: float = 0.03) -> torch.Tensor:
    """
    Additive Gaussian noise (jitter).
    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    std = x.std(dim=-1, keepdim=True)  # (C, 1)
    noise = sigma * std * torch.randn_like(x)
    return x + noise


def scaling(x: torch.Tensor, min_scale: float = 0.6, max_scale: float = 1.4) -> torch.Tensor:
    """
    Global scaling of the signal.
    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    factor = torch.empty(1, device=x.device).uniform_(min_scale, max_scale)
    return x * factor


def negate(x: torch.Tensor) -> torch.Tensor:
    """
    Random sign flip of the whole signal.
    With prob 0.5 multiplies by -1, otherwise by +1.
    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()

    C,T = x.shape
    # draw one random number in [0, 1]
    r = torch.rand(C, device=x.device)

    # sign = -1 if r > 0.5 else +1
    sign = torch.where(r > 0.5,
                       torch.tensor(-1.0, device=x.device),
                       torch.tensor(1.0, device=x.device))
    

    return x * sign.unsqueeze(-1)


def rotation(x: torch.Tensor) -> torch.Tensor:
    """
    Simple 'rotation' as in Saeed et al.: sign inversion (sensor upside-down).
    x: (C, T)
    """
    quat_helper = QuaternionHelpers()
    R = quat_helper.generate_random_rotation_matrices(batch_size=1, max_angle_deg=180)
    rotated = quat_helper.apply_rotation_to_signal(x.unsqueeze(0).permute(0,2,1), R).squeeze(0)
    rotated = rotated.permute(1,0)  # (C, T)
    return rotated

def time_flip(x: torch.Tensor) -> torch.Tensor:
    """
    Reverse the signal in time.
    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    return torch.flip(x, dims=[-1])


def permute_segments(x: torch.Tensor, n_segments: int = 4) -> torch.Tensor:
    """
    Cut the window into n_segments and randomly permute the segments.
    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()

    C, T = x.shape
    if n_segments <= 1 or n_segments > T:
        return x.clone()

    seg_len = T // n_segments
    main_len = seg_len * n_segments

    # (C, T) -> (C, n_segments, seg_len)
    x_main = x[:, :main_len].view(C, n_segments, seg_len)

    # permute segment index
    idx = torch.randperm(n_segments, device=x.device)
    x_main_perm = x_main[:, idx, :]          # (C, n_segments, seg_len)

    # back to (C, main_len)
    x_perm = x_main_perm.reshape(C, main_len)

    # append leftover tail unchanged
    if main_len < T:
        x_perm = torch.cat([x_perm, x[:, main_len:]], dim=-1)

    return x_perm



def channel_shuffle(x: torch.Tensor) -> torch.Tensor:
    """
    Randomly permute the channel/order dimension.
    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    C, T = x.shape
    perm = torch.randperm(C, device=x.device)
    return x[perm, :]


import torch
import torch.nn.functional as F
import numpy as np

def time_warp(x: torch.Tensor, sigma: float = 0.2, knot: int = 6) -> torch.Tensor:
    """
    Simple time-warp using a random smooth warping curve and 1D interpolation.

    x: (C, T)
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    assert x.dim() == 2, "x must be (C, T)"

    C, T = x.shape
    device = x.device

    # ---- 1) Build a monotonic, random warp in [0, 1] ----
    # We sample random positive increments and normalize them to sum to 1
    # so the control points go from 0 to 1 in a slightly irregular way.
    if knot < 2:
        return x.clone()

    # random increments (knot-1)
    delta = torch.randn(knot - 1, device=device) * sigma
    delta = F.softplus(delta)              # make them positive
    
    delta = delta / delta.sum()            # sum to 1

    # control points: cumulative sum, starting at 0 -> end at 1
    control_points = torch.cat([
        torch.zeros(1, device=device),
        torch.cumsum(delta, dim=0)
    ])  # (knot,)

    # interpolate warp curve to length T: warp(t) in [0, 1], smooth & monotonic
    warp = F.interpolate(
        control_points.view(1, 1, -1),  # (N=1, C=1, L=knot)
        size=T,
        mode="linear",
        align_corners=True,
    ).view(-1)  # (T,)

    # ---- 2) Map warp from [0, 1] -> [0, T-1] (float indices) ----
    idx = warp * (T - 1)  # (T,)

    # ---- 3) 1D linear interpolation along time ----
    idx0 = torch.floor(idx).long()               # left index
    idx1 = torch.clamp(idx0 + 1, max=T - 1)      # right index
    w = (idx - idx0.float()).unsqueeze(0)        # (1, T) weights

    # gather values at neighbors
    x0 = x[:, idx0]   # (C, T)
    x1 = x[:, idx1]   # (C, T)

    x_warp = (1.0 - w) * x0 + w * x1             # (C, T)

    return x_warp
