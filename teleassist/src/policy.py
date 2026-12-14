"""The residual policy and the exploration noise added to it."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experience import FEATURE_SIZE
from observation import STATE_SIZE
from residual import limit_norm
from vision import ImageEncoder

NOISE_HOLD_STEPS = (3, 8)     # Friction hides noise that changes direction at every step


ACTION_LIMIT = 1 / math.sqrt(3)    # Per axis, so that all three together are at most one full step
LOG_STD_RANGE = (-5.0, 0.0)
ACTOR_FILE = "actor.pt"


class Actor(nn.Module):
    """Image feature + state history -> residual as a fraction of the largest step.

    Starts at exactly zero. The standard deviation is only used for learning.
    """

    def __init__(self, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_SIZE + STATE_SIZE, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.output = nn.Linear(hidden, 6)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def distribution(self, feature, state):
        mean, log_std = self.output(self.layers(torch.cat([feature, state], dim=-1))).chunk(2, dim=-1)
        low, high = LOG_STD_RANGE
        return torch.distributions.Normal(mean, (low + (high - low) * torch.sigmoid(log_std)).exp())

    def forward(self, feature, state):
        return ACTION_LIMIT * torch.tanh(self.distribution(feature, state).mean)

    def sample(self, feature, state):
        """A random action and its log probability (before the constant ACTION_LIMIT)."""
        distribution = self.distribution(feature, state)
        raw = distribution.rsample()
        log_prob = distribution.log_prob(raw) - 2 * (math.log(2) - raw - nn.functional.softplus(-2 * raw))
        return ACTION_LIMIT * torch.tanh(raw), log_prob.sum(-1)


class Policy:
    """Encoder and actor on one device: numpy in, metres out."""

    def __init__(self, device, config):
        self.device = device
        self.config = config
        self.max_step_m = config["residual"]["max_step_mm"] / 1000
        self.encoder = ImageEncoder().to(device)
        self.actor = Actor().to(device).eval()
        self.weights_path = Path(config["learning"]["folder"]) / ACTOR_FILE
        self.weights_time = None
        self.updates = 0    # 0: not trained, the output is exactly zero

    @torch.inference_mode()
    def __call__(self, grey, state):
        """Residual in metres and the image feature."""
        feature = self.encoder(torch.from_numpy(grey).to(self.device)[None])
        action = self.actor(feature, torch.from_numpy(state).to(self.device)[None])
        return action[0].cpu().numpy().astype(float) * self.max_step_m, feature[0].cpu().numpy()

    def reload(self):
        """Use the learner's newest weights, if there are any."""
        if not self.weights_path.is_file() or self.weights_path.stat().st_mtime_ns == self.weights_time:
            return
        self.weights_time = self.weights_path.stat().st_mtime_ns
        saved = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        check_settings(saved, self.config)
        self.actor.load_state_dict(saved["actor"])
        self.updates = saved["updates"]


def check_settings(saved, config):
    """The residual limits stay the same during one learning run."""
    if saved["residual"] != config["residual"]:
        raise ValueError(f"학습할 때의 residual 설정은 {saved['residual']}입니다. "
                         "config.yaml을 되돌리거나 learning.name을 새로 정하세요.")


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
