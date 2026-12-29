"""The residual policy (model and sampling after Live Imitation) and the exploration noise added to it."""
from pathlib import Path
import time

import numpy as np
import torch

from diffusion import EXECUTE, HORIZON, Denoiser, choose
from experience import filenames
from joint_norm import CALIBRATION_STEPS, validate_stats
from wrist_image import WIDTH, HEIGHT
from observation import motion_scale, action_space, state_size, output_size
from residual import limit_norm
from vision import FEATURE_SIZE, ImageEncoder

MIN_UPDATES = 300          # Real robot only. Simulation uses diffusion.MIN_UPDATES.
NOISE_HOLD_STEPS = (3, 8)     # Friction hides noise that changes direction at every step
NOISE_DEG_PER_MM = 0.4
LIVE_FOLDER = Path("/dev/shm")    # In memory: the learner publishes many times per second


def build_model(device, config=None):
    """Both processes use identical parameter order and memory layout.

    Bind parameters to one storage before Adam is created. Live updates then
    require just one host-to-device copy.
    """
    encoder = ImageEncoder().to(device, memory_format=torch.channels_last)
    actor = Denoiser(FEATURE_SIZE + state_size(config), output_size(config),
                     clean_limit=8. if action_space(config) == "joint" else 1.).to(device)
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
        self.norm = None
        self.saved = Path(config["learning"]["folder"]) / filenames(config)[1]
        self.live = live
        self.loaded = None           # File and time of the weights in use
        self.published = None        # When the learner of this session made them
        self.updates = 0    # Below MIN_UPDATES the output is exactly zero

    @torch.inference_mode()
    def __call__(self, rgb, state, last=None):
        """The residual (physical units) and the gripper intent of each of the next EXECUTE steps.

        last: the output of the step before, if there was one."""
        if self.norm is not None:
            state = (state - self.norm[0]) / self.norm[1]
        feature = self.encoder(torch.from_numpy(rgb).to(self.device)[None])
        observation = torch.cat([feature, torch.from_numpy(state).to(self.device)[None]], -1)
        candidates = self.actor.sample(observation).cpu().numpy()
        if self.norm is not None:
            # Convert back to physical deltas before smoothing and checking step limits.
            candidates = (candidates * self.norm[3] + self.norm[2]) / self.scale
        if not np.isfinite(candidates).all():
            raise FloatingPointError("Non-finite policy output")
        before = np.zeros(len(self.scale) - 1) if last is None else last[:-1] / self.scale[:-1]
        plan = choose(candidates, before, bounded=self.norm is not None) * self.scale
        return plan if self.updates >= MIN_UPDATES else np.zeros_like(plan)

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
        if action_space(self.config) == "joint":
            self.norm = validate_stats(weights.get("joint_norm"))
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
        extra["joint_target"] = "same_step_human_plus_applied_without_noise"
        extra["joint_target_limit"] = "zscore_execution_only"
        extra["normalization_steps"] = CALIBRATION_STEPS
    else:
        extra.update({key: config["residual"][key] for key in ("max_step_mm", "max_step_deg")})
    if learning.get("human_only"):
        extra["human_only"] = {"loss": "correction_mask", "steering": dict(config["steering"])}
    return {**extra, "correction_steps": list(learning["correction_steps"]), "present_first": learning["present_first"],
            "vision": f"resnet34_groupnorm_rgb_{WIDTH}x{HEIGHT}",
            "head": f"diffusion_{HORIZON}_{EXECUTE}", "state_size": state_size(config)}


def check_settings(saved, config):
    settings = saved.get("settings")
    if action_space(config) == "joint" and isinstance(settings, dict):
        # Older z-score weights also recorded Cartesian execution settings.
        settings = {k: v for k, v in settings.items() if k not in ("max_step_mm", "max_step_deg")}
    if settings != fixed_settings(config):
        raise ValueError(f"저장된 학습은 지금과 정답 방식, policy 입력 또는 residual 한도가 다릅니다: {saved.get('settings', '이전 형식')}. "
                         "config.yaml을 되돌리거나 learning.name을 새로 정하세요.")


class JointExplorationNoise:
    """Interpolate to zero-centred joint offsets using feedback after the shared limits."""

    def __init__(self, sigma_deg, max_step, hold=NOISE_HOLD_STEPS, seed=None):
        self.sigma = np.radians(sigma_deg)
        self.max_step = max_step
        self.low, self.high = hold
        self.random = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.remaining = 0
        self.returning = False

    def step(self, offset, returning=False):
        # Never integrate a request that the assist node may have clipped or dropped.
        if returning and not self.returning:
            self.remaining = self.low
        if not returning and (self.returning or self.remaining == 0):
            self.target = self.random.normal(0, self.sigma, 7)
            self.remaining = int(self.random.integers(self.low, self.high + 1))
        self.returning = returning
        difference = -offset if returning else self.target - offset
        change = limit_norm(difference / max(1, self.remaining), self.max_step)
        self.remaining = max(0, self.remaining - 1)
        return change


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
