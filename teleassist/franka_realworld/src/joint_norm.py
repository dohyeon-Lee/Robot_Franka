"""Frozen statistics for joint imitation. Fit each human transition once, before training."""
import numpy as np
import torch

from observation import HUMAN
from steering import human_moved

CALIBRATION_STEPS = 512
POSITION_FLOOR = 0.1  # rad, as in Live Imitation
DELTA_FLOOR = np.radians(0.1)  # rad per step, not absolute positions


class JointNorm:
    def __init__(self, device, limits):
        self.device = device
        self.limits = limits
        self.samples = np.empty((CALIBRATION_STEPS, 14), dtype=np.float64)
        self.count = 0
        self.previous = None
        self.stats = None

    def observe(self, rows, session):
        if self.stats is not None or not len(rows):
            return
        mask = human_moved(rows["eef_human"], rows["pull"], self.limits) | (rows["changed_by"] == HUMAN)
        # The action at step i belongs to the observation at i-1.
        if self.previous is not None and self.previous[0] == session:
            rows = np.concatenate(([self.previous[1]], rows))
            mask = np.r_[False, mask]
        self.previous = session, rows[-1].copy()
        i = np.flatnonzero(mask[1:] & (np.diff(rows["step"]) == 1))[:CALIBRATION_STEPS-self.count]
        actions = rows["human"][i+1] + (rows["residual"][i+1] - rows["noise"][i+1])
        self.samples[self.count:self.count+len(i)] = np.hstack([rows["state"][i, :7], actions])
        self.count += len(i)
        if self.count == CALIBRATION_STEPS:
            mean, std = self.samples.mean(0), self.samples.std(0)
            # Opening and binary gripper labels retain their existing units.
            self.load([np.r_[mean[:7], 0.], np.r_[np.maximum(std[:7], POSITION_FLOOR), 1.],
                       np.r_[mean[7:], 0.], np.r_[np.maximum(std[7:], DELTA_FLOOR), 1.]])

    def load(self, saved):
        values = validate_stats(saved)
        self.stats = values.tolist()
        self.count = CALIBRATION_STEPS
        self.q_mean, self.q_std, self.a_mean, self.a_std = torch.as_tensor(values, device=self.device)

    def normalize(self, batch):
        if self.stats is None:
            raise RuntimeError("Missing joint normalization")
        batch["state"] = (batch["state"] - self.q_mean) / self.q_std
        batch["wanted"] = (batch["wanted"] - self.a_mean) / self.a_std


def validate_stats(saved):
    values = np.asarray(saved, dtype=np.float32)
    if (values.shape != (4, 8) or not np.isfinite(values).all() or
            (values[[1, 3]] <= 0).any() or not np.array_equal(values[:, 7], [0, 1, 0, 1])):
        raise ValueError("Invalid joint normalization in checkpoint")
    return values
