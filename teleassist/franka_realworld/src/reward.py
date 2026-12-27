"""Reward: the human should rarely have to move, and never against the residual.

    r = -(human moved) - opposition_weight * (opposition)

Step i+1 applies the residual that was decided from observation i. The human motion
that can follow it starts at step i+2. Translation and rotation are judged separately
and the worse one counts. Imitation does not use the reward; it is logged to see progress.
"""
from dataclasses import dataclass

import numpy as np

from observation import largest_step

LOOKAHEAD = 5    # Steps of human motion compared with the residual; the robot needs about 2.4
PARTS = (slice(0, 3), slice(3, 6))


@dataclass
class RewardSettings:
    moving: tuple               # Human motion per step that counts as steering: metres, radians
    opposition_weight: float
    max_step: np.ndarray

    @classmethod
    def from_config(cls, config):
        reward = config["reward"]
        return cls((reward["moving_mm"] / 1000, np.radians(reward["moving_deg"])),
                   reward["opposition_weight"], largest_step(config))


def human_moved(human, pull, moving):
    """Per step: did the human move the arm or pull the trigger?"""
    too_far = [np.linalg.norm(human[:, part], axis=1) > limit for part, limit in zip(PARTS, moving)]
    return too_far[0] | too_far[1] | (np.ravel(pull) > 0)


def opposition(residual, human_after, settings):
    """0 when the human goes along or stays still, 1 for a full-size residual that is reverted."""
    result = np.zeros(len(residual))
    for part, limit in zip(PARTS, settings.moving):
        size, human = np.linalg.norm(residual[:, part], axis=1), np.linalg.norm(human_after[:, part], axis=1)
        against = -np.sum(residual[:, part] * human_after[:, part], axis=1) / np.maximum(human, 1e-12)
        result = np.maximum(result, np.where(human > limit, against / settings.max_step[part][0], 0.0))
    return result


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
        human_after = np.mean([rows["human"][decisions + 2 + k] for k in range(LOOKAHEAD)], axis=0)
        moved[decisions] = human_moved(rows["human"], rows["pull"], settings.moving)[decisions + 2]
        opposed[decisions] = opposition(rows["residual"][decisions + 1], human_after, settings)
    return {"moved": moved, "opposition": opposed,
            "reward": -moved - settings.opposition_weight * opposed, "usable": usable}
