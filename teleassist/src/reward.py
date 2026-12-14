"""Reward: the human should rarely have to move, and never against the residual.

    r = -(human moved) - opposition_weight * (opposition)

Step i+1 applies the residual that was decided from observation i. The human motion
that can follow it starts at step i+2.
"""
from dataclasses import dataclass

import numpy as np

LOOKAHEAD = 5    # Steps of human motion compared with the residual; the robot needs about 2.4


@dataclass
class RewardSettings:
    moving_m: float             # Human motion per step that counts as steering
    opposition_weight: float
    max_step_m: float

    @classmethod
    def from_config(cls, config):
        return cls(config["reward"]["moving_mm"] / 1000, config["reward"]["opposition_weight"],
                   config["residual"]["max_step_mm"] / 1000)


def human_moved(rows, settings):
    """Per step: did the human move the arm or change the gripper?"""
    moving = np.linalg.norm(rows["human_motion"], axis=1) > settings.moving_m
    moving[1:] |= np.diff(rows["gripper"]) != 0
    return moving


def opposition(residual, human_after, settings):
    """0 when the human goes along or stays still, 1 for a full-size residual that is reverted."""
    size, human = np.linalg.norm(residual, axis=1), np.linalg.norm(human_after, axis=1)
    cosine = np.sum(residual * human_after, axis=1) / np.maximum(size * human, 1e-12)
    return np.where(human > settings.moving_m, size / settings.max_step_m * np.maximum(0, -cosine), 0.0)


def label(rows, settings):
    """Moved, opposition and reward for a decision at each row, and which rows can be used.

    A row is usable when the following LOOKAHEAD + 1 rows belong to the same run.
    """
    count = len(rows)
    moved, opposed = np.zeros(count), np.zeros(count)
    usable = np.zeros(count, bool)
    decisions = np.arange(count - LOOKAHEAD - 1)
    if len(decisions):
        breaks = np.concatenate([[0], np.cumsum(np.diff(rows["step"]) != 1)])
        usable[decisions] = breaks[decisions + LOOKAHEAD + 1] == breaks[decisions]
        human_after = np.mean([rows["human_motion"][decisions + 2 + k] for k in range(LOOKAHEAD)], axis=0)
        moved[decisions] = human_moved(rows, settings)[decisions + 2]
        opposed[decisions] = opposition(rows["residual"][decisions + 1], human_after, settings)
    return {"moved": moved, "opposition": opposed,
            "reward": -moved - settings.opposition_weight * opposed, "usable": usable}
