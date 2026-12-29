"""The residual policy and the exploration noise added to it."""
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experience import filenames
from wrist_image import WIDTH, HEIGHT
from observation import motion_scale, action_space, state_size, output_size
from residual import limit_norm
from vision import ImageEncoder

NOISE_HOLD_STEPS = (3, 8)     # Friction hides noise that changes direction at every step
NOISE_DEG_PER_MM = 0.4
FEATURE_SIZE = 512
LIVE_FOLDER = Path("/dev/shm")    # In memory: the learner publishes many times per second


class Actor(nn.Module):
    """Image feature + state and action history -> residual as a fraction of the largest step, and the gripper.

    Starts at exactly zero.
    """

    def __init__(self, hidden=256, config=None):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_SIZE + state_size(config), hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.output = nn.Linear(hidden, output_size(config))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def raw(self, feature, state):
        """The output before tanh"""
        return self.output(self.layers(torch.cat([feature, state], dim=-1)))

    def forward(self, feature, state):
        return torch.tanh(self.raw(feature, state))


def build_model(device, config=None):
    """Both processes use identical parameter order and memory layout.

    Bind parameters to one storage before Adam is created. Live updates then
    require just one host-to-device copy. BN statistics never change.
    """
    encoder = ImageEncoder().to(device, memory_format=torch.channels_last)
    actor = Actor(config=config).to(device)
    params = [*encoder.parameters(), *actor.parameters()]
    flat = torch.empty(sum(p.numel() for p in params), device=device)
    offset = 0
    with torch.no_grad():
        for p in params:
            view = flat.as_strided(p.shape, p.stride(), offset)
            view.copy_(p)
            p.set_(view)
            offset += p.numel()
    return encoder, actor, flat


def live_file(session):
    """The newest weights while the learner of this session runs."""
    return LIVE_FOLDER / f"teleassist_{Path(session).name}.pt"


class Policy:
    """Encoder and actor on one device: numpy in, metres and radians out."""

    def __init__(self, device, config, live=None):
        """live: file in which a running learner publishes, if there is one."""
        self.device = device
        self.config = config
        self.scale = np.append(motion_scale(config)[:output_size(config)-1], 1.0)
        self.encoder, self.actor, self.flat = build_model(device, config)
        self.encoder.requires_grad_(False)
        self.actor.eval().requires_grad_(False)
        self.saved = Path(config["learning"]["folder"]) / filenames(config)[1]
        self.live = live
        self.loaded = None           # File and time of the weights in use
        self.published = None        # When the learner of this session made them
        self.updates = 0    # 0: not trained, the output is exactly zero

    @torch.inference_mode()
    def __call__(self, rgb, state):
        """The residual of the next step in physical units, and the gripper intent."""
        feature = self.encoder(torch.from_numpy(rgb).to(self.device)[None])
        action = self.actor(feature, torch.from_numpy(state).to(self.device)[None])
        output = action[0].cpu().numpy().astype(float) * self.scale
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite policy output")
        return output

    def reload(self):
        """Use the newest weights, if there are any."""
        path = self.live if self.live is not None and self.live.is_file() else self.saved
        try:
            version = path, path.stat().st_mtime_ns
            if version == self.loaded:
                return
            weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except FileNotFoundError:    # Nothing learned yet, or the learner has just finished
            return
        check_settings(weights, self.config)
        if weights["flat"].shape != self.flat.shape:
            raise ValueError("Invalid RGB policy parameter count")
        self.flat.copy_(weights["flat"])
        self.loaded, self.updates = version, weights["updates"]
        self.published = weights["t"] if path == self.live else None

    def weights_age_ms(self):
        return None if self.published is None else (time.monotonic() - self.published) * 1000


def fixed_settings(config):
    """What the actor's input and output mean and what it imitates; stays the same during one learning run."""
    learning = config["learning"]
    extra = {} if action_space(config) == "eef" else {"action_space": action_space(config)}
    if action_space(config) == "joint":
        extra["max_joint_step_deg"] = config["residual"]["max_joint_step_deg"]
    return {**extra, "correction_steps": list(learning["correction_steps"]), "present_first": learning["present_first"],
            "vision": f"resnet18_rgb_{WIDTH}x{HEIGHT}_v1", "state_size": state_size(config),
            **{name: config["residual"][name] for name in ("max_step_mm", "max_step_deg")}}


def check_settings(saved, config):
    if saved.get("settings") != fixed_settings(config):
        raise ValueError(f"저장된 학습은 지금과 정답 방식, policy 입력 또는 residual 한도가 다릅니다: {saved.get('settings', '이전 형식')}. "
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
