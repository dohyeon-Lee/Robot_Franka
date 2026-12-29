"""The diffusion head of Live Imitation (arXiv 2612.16126): observation -> the next H actions.

Actions use joint z-scores or Cartesian step fractions, gripper last. Needs only torch and
numpy, because the simulation uses this file too.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HORIZON, EXECUTE = 5, 4    # Predicted steps, and how many of them run before the next prediction
LEVELS = 10                # Noise levels, all used again when sampling
CANDIDATES = 8
MIN_UPDATES = 500          # Simulation warm-up. Real robot threshold lives in policy.py.
LARGEST_CHANGE = 1.0       # Of the residual between two steps; prefer a candidate without such a jerk


def noise_schedule(levels=LEVELS):
    """Variance preserving: how much of the clean action is left at each level"""
    t = np.arange(1, levels + 1)
    betas = 1 - np.exp(-0.1 / levels - 0.5 * (10.0 - 0.1) * (2 * t - 1) / levels ** 2)
    return torch.tensor(np.cumprod(1 - betas), dtype=torch.float32)


def linear(inputs, outputs, init):
    layer = nn.Linear(inputs, outputs)
    init(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def lecun_normal(weight):
    """Truncated at two standard deviations, as in flax"""
    std = math.sqrt(1 / nn.init._calculate_correct_fan(weight, "fan_in")) / 0.87962566103423978
    nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.wide = linear(width, 4 * width, lecun_normal)
        self.back = linear(4 * width, width, lecun_normal)

    def forward(self, x):
        return x + self.back(F.silu(self.wide(self.norm(x))))


class Denoiser(nn.Module):
    """(observation, noisy actions, noise level) -> the noise in them"""

    def __init__(self, observation_size, action_size, width=512, blocks=3, clean_limit=1.):
        super().__init__()
        self.clean_limit = clean_limit
        self.shape = (HORIZON, action_size)
        self.fourier = nn.Parameter(torch.randn(64) * 0.2)
        self.level = nn.Sequential(linear(128, 256, nn.init.xavier_uniform_), nn.SiLU(),
                                   linear(256, 256, nn.init.xavier_uniform_))
        flat = math.prod(self.shape)
        self.input = linear(flat + observation_size + 256, width, nn.init.xavier_uniform_)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.output = linear(width, flat, nn.init.xavier_uniform_)
        self.register_buffer("kept", noise_schedule())

    def forward(self, observation, noisy, level):
        angle = 2 * math.pi * level[:, None].float() * self.fourier
        level = self.level(torch.cat([angle.cos(), angle.sin()], -1))
        x = self.input(torch.cat([noisy.flatten(1), observation, level], -1))
        return self.output(F.silu(self.blocks(x))).unflatten(-1, self.shape)

    def loss(self, observation, actions, human_mask=None):
        """Error of the predicted noise, and the actions that this prediction amounts to"""
        level = torch.randint(LEVELS, (len(actions),), device=actions.device)
        noise, kept = torch.randn_like(actions), self.kept[level, None, None]
        noisy = kept.sqrt() * actions + (1 - kept).sqrt() * noise
        predicted = self(observation, noisy, level)
        clean = ((noisy - (1 - kept).sqrt() * predicted) / kept.sqrt()).clamp(-self.clean_limit, self.clean_limit)
        # Keep the original summed-chunk scale when all steps are active.
        if human_mask is None:
            loss = F.mse_loss(predicted, noise) * math.prod(self.shape)
        else:
            per_step = (predicted - noise).square().sum(dim=-1)
            loss = (per_step * human_mask).sum() * HORIZON / human_mask.sum().clamp_min(1)
        return loss, clean.detach()

    @torch.no_grad()
    def sample(self, observation, count=CANDIDATES):
        """`count` action chunks for one observation (1, n): DDIM with eta 1 over all noise levels"""
        observation = observation.expand(count, -1)
        x = torch.randn(count, *self.shape, device=observation.device)
        for t in reversed(range(LEVELS)):
            kept = self.kept[t]
            predicted = self(observation, x, torch.full((count,), t, device=x.device))
            clean = ((x - (1 - kept).sqrt() * predicted) / kept.sqrt()).clamp(-self.clean_limit, self.clean_limit)
            if t == 0:
                return clean
            noise, before = (x - kept.sqrt() * clean) / (1 - kept).sqrt(), self.kept[t - 1]
            sigma = ((1 - before) / (1 - kept) * (1 - kept / before)).sqrt()
            x = (before.sqrt() * clean + (1 - before - sigma ** 2).clamp(min=0).sqrt() * noise
                 + sigma * torch.randn_like(x))


# The path of the executed steps is projected onto a cubic that starts at the present command.
def cubic(steps):
    powers = np.arange(1, steps + 1, dtype=float)[:, None] ** [[1, 2, 3]]
    return powers @ np.linalg.pinv(powers)


CUBIC = {steps: cubic(steps) for steps in range(1, HORIZON + 1)}


def choose(candidates, last, execute=EXECUTE, *, bounded=False):
    """(count, H, actions) -> the `execute` steps to run: smooth motion, the gripper as predicted.

    last: motion of the step before. The first candidate that continues it without a jerk, otherwise
    the one with the smallest jerk.
    """
    plans = np.array(candidates[:, :execute], dtype=float)
    path = np.einsum("ij,kjd->kid", CUBIC[execute], plans[..., :-1].cumsum(1))
    plans[..., :-1] = np.diff(path, axis=1, prepend=0)
    if bounded:
        np.clip(plans, -1., 1., out=plans)
    before = np.broadcast_to(last, (len(plans), 1, plans.shape[-1] - 1))
    change = np.abs(np.diff(np.concatenate([before, plans[..., :-1]], 1), axis=1)).max((1, 2))
    fine = np.flatnonzero(change <= LARGEST_CHANGE)
    return plans[fine[0] if len(fine) else change.argmin()]
