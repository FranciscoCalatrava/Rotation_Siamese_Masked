import sys
from pathlib import Path
import torch
import torch.nn.functional as F
current_dir = Path(__file__).parent.parent.parent# Go up to RotationContrastive root
print(current_dir)
sys.path.append(str(current_dir))
from typing import Dict
from Experiment2.utils.OrientationScenarios import QuaternionHelpers
import numpy as np
from Experiment2.models.MaskedHarish import HAREncoder, ReconstructionHead
from torch.utils.data import DataLoader
import torch.nn as nn


def create_mask(x, mask_ratio: float = 0.1):
    """
    x: (B, T, C)
    returns:
        mask_timesteps: (B, T) bool, True where timestep is selected
    """
    B, T, C = x.shape
    num_mask = max(1, int(T * mask_ratio))
    mask = torch.zeros(B, T, dtype=torch.bool, device=x.device)

    for b in range(B):
        idx = torch.randperm(T, device=x.device)[:num_mask]
        mask[b, idx] = True
    return mask


def apply_bert_style_corruption(x, mask_timesteps):
    """
    x: (B, T, C)
    mask_timesteps: (B, T) bool

    For each selected timestep:
        80% -> zeros
        10% -> keep original
        10% -> replace with random timestep from same sequence
    """
    B, T, C = x.shape
    x_corrupt = x.clone()

    # indices of all masked positions
    b_idx, t_idx = mask_timesteps.nonzero(as_tuple=True) # Think of this as a matrix. The b_idx tells you the sample the t_idx tells the timestep within that sample.
    n = b_idx.numel()
    if n == 0:
        return x_corrupt  # nothing to do

    probs = torch.rand(n, device=x.device)
    # 80% zeros
    zeros_mask = probs < 0.8
    # 10% keep (do nothing) -> (0.8 <= p < 0.9)
    # 10% random timestep -> (p >= 0.9)
    rand_mask = probs >= 0.9

    # zeros
    x_corrupt[b_idx[zeros_mask], t_idx[zeros_mask]] = 0.0

    # random timestep replacement
    if rand_mask.any():
        b_rand = b_idx[rand_mask]
        t_rand = torch.randint(0, T, (rand_mask.sum(),), device=x.device)
        x_corrupt[b_rand, t_idx[rand_mask]] = x_corrupt[b_rand, t_rand]

    return x_corrupt


def pretrain_epoch(
    encoder: HAREncoder,
    rec_head: ReconstructionHead,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    mask_ratio: float = 0.1,
):
    encoder.train()
    rec_head.train()

    total_loss = 0.0
    criterion = nn.MSELoss(reduction="sum")  # we'll normalize manually

    for x, y, *rest in dataloader:
        # x: (B, T, C) unlabeled
        x = x.to(device)
        x = x.permute(0,2,1)

        mask_t    = create_mask(x, mask_ratio=mask_ratio)   # (B, T)
        x_corrupt = apply_bert_style_corruption(x, mask_t)

        h = encoder(x_corrupt)          # (B, T, d_model)
        x_recon = rec_head(h)           # (B, T, C)

        # compute loss only on masked timesteps
        mask_full = mask_t.unsqueeze(-1).expand_as(x)  # (B, T, C)
        diff = (x_recon - x) * mask_full
        mse = criterion(diff, torch.zeros_like(diff))

        num_masked = mask_full.sum().item()
        if num_masked == 0:
            continue

        loss = mse / num_masked

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    avg_loss = total_loss / len(dataloader.dataset)
    return {'loss':avg_loss}


def eval_pretrain_one_epoch(
    encoder: HAREncoder,
    rec_head: ReconstructionHead,
    dataloader: DataLoader,
    device: torch.device,
    mask_ratio: float = 0.1,
):
    encoder.eval()
    rec_head.eval()

    total_loss = 0.0
    criterion = nn.MSELoss(reduction="sum")  # we'll normalize manually

    for x, y, *rest in dataloader:
        # x: (B, T, C) unlabeled
        x = x.to(device)
        x = x.permute(0,2,1)

        mask_t = create_mask(x, mask_ratio=mask_ratio)   # (B, T)
        x_corrupt = apply_bert_style_corruption(x, mask_t)

        h = encoder(x_corrupt)          # (B, T, d_model)
        x_recon = rec_head(h)           # (B, T, C)

        # compute loss only on masked timesteps
        mask_full = mask_t.unsqueeze(-1).expand_as(x)  # (B, T, C)
        diff = (x_recon - x) * mask_full
        mse = criterion(diff, torch.zeros_like(diff))

        num_masked = mask_full.sum().item()
        if num_masked == 0:
            continue

        loss = mse / num_masked


        total_loss += loss.item() * x.size(0)

    avg_loss = total_loss / len(dataloader.dataset)
    return {'loss':avg_loss}
