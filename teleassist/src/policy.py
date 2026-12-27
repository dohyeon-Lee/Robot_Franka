"""The residual policy and the exploration noise added to it."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experience import FEATURE_SIZE
from observation import STATE_SIZE, largest_step
from residual import limit_norm
from vision import ImageEncoder

NOISE_HOLD_STEPS = (3, 8)     # Friction hides noise that changes direction at every step
NOISE_DEG_PER_MM = 0.4
ACTION_SIZE = 7               # Translation 3, rotation 3, gripper 1
LOG_STD_RANGE = (-5.0, 0.0)
ACTOR_FILE = "actor.pt"


class Actor(nn.Module):
    """Image feature + state history -> residual as a fraction of the largest step, and the gripper.

    Starts at exactly zero. The standard deviation is only used by RL.
    """

    def __init__(self, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_SIZE + STATE_SIZE, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.output = nn.Linear(hidden, 2 * ACTION_SIZE)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def distribution(self, feature, state):
        mean, log_std = self.output(self.layers(torch.cat([feature, state], dim=-1))).chunk(2, dim=-1)
        low, high = LOG_STD_RANGE
        return torch.distributions.Normal(mean, (low + (high - low) * torch.sigmoid(log_std)).exp())

    def forward(self, feature, state):
        return torch.tanh(self.distribution(feature, state).mean)

    def sample(self, feature, state):
        """A random action and its log probability."""
        distribution = self.distribution(feature, state)
        raw = distribution.rsample()
        log_prob = distribution.log_prob(raw) - 2 * (math.log(2) - raw - nn.functional.softplus(-2 * raw))
        return torch.tanh(raw), log_prob.sum(-1)


class Policy:
    """Encoder and actor on one device: numpy in, metres and radians out."""

    def __init__(self, device, config):
        self.device = device
        self.config = config
        self.scale = np.append(largest_step(config), 1.0)
        self.encoder = ImageEncoder().to(device)
        self.actor = Actor().to(device).eval()
        self.weights_path = Path(config["learning"]["folder"]) / ACTOR_FILE
        self.weights_time = None
        self.updates = 0    # 0: not trained, the output is exactly zero

    @torch.inference_mode()
    def __call__(self, grey, state):
        """Residual (6) with the gripper (-1 open to 1 closed), and the image feature."""
        feature = self.encoder(torch.from_numpy(grey).to(self.device)[None])
        action = self.actor(feature, torch.from_numpy(state).to(self.device)[None])
        return action[0].cpu().numpy().astype(float) * self.scale, feature[0].cpu().numpy()

    def reload(self):
        """Use the learner's newest weights, if there are any."""
        if not self.weights_path.is_file() or self.weights_path.stat().st_mtime_ns == self.weights_time:
            return
        self.weights_time = self.weights_path.stat().st_mtime_ns
        saved = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        check_settings(saved, self.config)
        self.actor.load_state_dict(saved["actor"])
        self.updates = saved["updates"]


def step_limits(config):
    """What the actor's output means; stays the same during one learning run."""
    return {name: config["residual"][name] for name in ("max_step_mm", "max_step_deg")}


def check_settings(saved, config):
    if saved["residual"] != step_limits(config):
        raise ValueError(f"학습할 때의 residual 설정은 {saved['residual']}입니다. "
                         "config.yaml을 되돌리거나 learning.name을 새로 정하세요.")


class ExplorationNoise:
    """Moves towards a new random point near zero every few steps.

    Each move keeps one direction, and the noise adds up to the current point only,
    so it cannot slowly push the robot away from GELLO.
    """

    def __init__(self, size_mm, max_step, seed=None):
        self.size = np.array([size_mm / 1000] * 3 + [np.radians(NOISE_DEG_PER_MM * size_mm)] * 3)
        self.max_step = max_step
        self.random = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.position = np.zeros(6)
        self.target = np.zeros(6)
        self.remaining = 0

    def step(self):
        if self.remaining == 0:
            self.target = self.random.normal(0, 1, 6) * self.size
            self.remaining = self.random.integers(NOISE_HOLD_STEPS[0], NOISE_HOLD_STEPS[1] + 1)
        step = (self.target - self.position) / self.remaining
        step = np.concatenate([limit_norm(step[:3], self.max_step[0]), limit_norm(step[3:], self.max_step[3])])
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
