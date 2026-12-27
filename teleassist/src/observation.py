"""What happens at every control step: one message, and the policy state built from it.

Motions are (dx, dy, dz, rotation vector) in metres and radians, in the hand frame.
"""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

OBSERVATION_TOPIC = "/teleassist/observation"
FIELDS = {
    "step": 1,          # Counts from 0 in every following session
    "joints": 8,        # Measured, with gripper
    "command": 8,       # Last sent to the robot, with gripper
    "ee_pose": 6,       # Measured flange: x, y, z, rx, ry, rz
    "offset": 3,        # Accumulated residual in the base frame; for the display, not for the policy
    "turn": 3,          # The same for the rotation
    "human": 6,         # Motion by the human since the previous step
    "pull": 1,          # 1 when the human pulled the trigger
    "residual": 6,      # Motion by the policy and its noise, really applied at this step
    "noise": 6,         # The part of it that was exploration noise
    "total": 6,         # Human and residual together
    "closed": 1,        # Gripper command after this step: 1 closed, 0 open
    "changed_by": 1,    # Who changed the gripper at this step: 0 nobody, 1 human, 2 policy
}
HUMAN, POLICY = 1, 2

ACTION_TOPIC = "/teleassist/residual"
ACTION_FIELDS = {"residual": 6, "gripper": 1, "noise": 6}    # From the policy; it does not include the noise

HISTORY_BLOCKS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 10), (10, 15), (15, 30)]    # Steps back
HISTORY_STEPS = 30            # 2 s: longer ago only as averages
TRACKING_SCALE_RAD = 0.05     # Typical size of command minus measured
STATE_SIZE = 24 + 7 * len(HISTORY_BLOCKS)


def pack(fields=FIELDS, **values):
    return np.concatenate([np.atleast_1d(values[name]) for name in fields]).astype(float).tolist()


def unpack(data, fields=FIELDS):
    parts = np.split(np.array(data), np.cumsum(list(fields.values()))[:-1])
    return dict(zip(fields, parts))


def largest_step(config):
    """The limit of one residual for each of its six numbers."""
    residual = config["residual"]
    return np.array([residual["max_step_mm"] / 1000] * 3 + [np.radians(residual["max_step_deg"])] * 3)


class StateHistory:
    """The present arm state and the executed motion of the last 2 s, roughly unit-scale.

    What the human did is not marked as such: later another controller gives those signals.
    """

    def __init__(self, arm, max_step):
        self.arm = arm
        self.max_step = max_step
        self.reset()

    def reset(self):
        self.motions = deque([np.zeros(7)] * HISTORY_STEPS, maxlen=HISTORY_STEPS)    # Newest first

    def add(self, observation):
        joints, command = observation["joints"], observation["command"]
        center, half_range = (self.arm.upper + self.arm.lower) / 2, (self.arm.upper - self.arm.lower) / 2
        rotation = Rotation.from_euler("xyz", observation["ee_pose"][3:]).as_matrix()
        self.motions.appendleft(np.append(observation["total"] / self.max_step, 2 * observation["closed"] - 1))
        motions = np.array(self.motions)
        return np.concatenate([
            (joints[:7] - center) / half_range, joints[7:8],
            # How far the robot lags behind its command: small corrections get lost in friction.
            (command[:7] - joints[:7]) / TRACKING_SCALE_RAD,
            observation["ee_pose"][:3], rotation[:, :2].ravel(),
            *(motions[start:end].mean(axis=0) for start, end in HISTORY_BLOCKS),
        ]).astype(np.float32)
