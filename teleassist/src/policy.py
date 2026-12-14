"""The residual policy (not trained yet) and the exploration noise added to it."""
import numpy as np
import torch
from torch import nn

from observation import STATE_SIZE
from residual import limit_norm
from vision import FEATURE_SIZE, ImageEncoder

NOISE_HOLD_STEPS = (3, 8)     # Friction hides noise that changes direction at every step


class Actor(nn.Module):
    """Image feature + state history -> residual in [-1, 1] per axis. Starts at exactly zero."""

    def __init__(self, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_SIZE + STATE_SIZE, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.output = nn.Linear(hidden, 3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, feature, state):
        return torch.tanh(self.output(self.layers(torch.cat([feature, state], dim=-1))))


class Policy:
    """Encoder and actor on one device: numpy in, metres out."""

    def __init__(self, device, max_step_m):
        self.device = device
        self.max_step_m = max_step_m
        self.encoder = ImageEncoder().to(device)
        self.actor = Actor().to(device).eval()

    @torch.inference_mode()
    def __call__(self, grey, state):
        feature = self.encoder(torch.from_numpy(grey).to(self.device)[None])
        action = self.actor(feature, torch.from_numpy(state).to(self.device)[None])
        return limit_norm(action[0].cpu().numpy().astype(float) * self.max_step_m, self.max_step_m)


class ExplorationNoise:
    """Moves towards a new random point near zero every few steps.

    Each move keeps one direction, and the noise adds up to the current point only,
    so it cannot slowly push the robot away from GELLO.
    """

    def __init__(self, size_m, max_step_m, seed=None):
        self.size_m = size_m
        self.max_step_m = max_step_m
        self.random = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.position = np.zeros(3)
        self.target = np.zeros(3)
        self.remaining = 0

    def step(self):
        if self.size_m == 0:
            return np.zeros(3)
        if self.remaining == 0:
            self.target = self.random.normal(0, self.size_m, 3)
            self.remaining = self.random.integers(NOISE_HOLD_STEPS[0], NOISE_HOLD_STEPS[1] + 1)
        step = limit_norm((self.target - self.position) / self.remaining, self.max_step_m)
        self.position = self.position + step
        self.remaining -= 1
        return step


def choose_device():
    """The GPU when this torch build can really run on it, otherwise the CPU."""
    try:
        torch.nn.functional.conv2d(torch.ones(1, 1, 8, 8, device="cuda"), torch.ones(1, 1, 3, 3, device="cuda"))
        return "cuda"
    except (RuntimeError, AssertionError):
        torch.set_num_threads(4)    # Leave the other cores to the robot and the cameras
        return "cpu"
