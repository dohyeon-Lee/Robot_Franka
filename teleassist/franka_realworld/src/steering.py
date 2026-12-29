"""When does the human count as steering? Shared by reporting and the diffusion loss mask."""
import numpy as np

PARTS = (slice(0, 3), slice(3, 6))


def steering_limits(config):
    """Human motion per step that counts as steering: metres, radians"""
    return config["steering"]["moving_mm"] / 1000, np.radians(config["steering"]["moving_deg"])


def human_moved(human, pull, limits):
    """Per step: did the human move the arm or pull the trigger?"""
    too_far = [np.linalg.norm(human[:, part], axis=1) > limit for part, limit in zip(PARTS, limits)]
    return too_far[0] | too_far[1] | (np.ravel(pull) > 0)
