"""What the policy sees: one message per control step, and the short history built from it."""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

OBSERVATION_TOPIC = "/teleassist/observation"
FIELDS = {
    "step": 1,        # Counts from 0 in every following session
    "joints": 8,      # Measured, with gripper
    "command": 8,     # Sent to the robot (q_gello + b), with gripper
    "ee_pose": 6,     # x, y, z, rx, ry, rz
    "b": 7,           # Accumulated joint offset
    "offset": 3,      # The same offset as end-effector metres
}

HISTORY = 5
TRACKING_SCALE_RAD = 0.05     # Typical size of command minus measured
JOINT_OFFSET_SCALE_RAD = 0.2
STATE_SIZE = HISTORY * 16 + 19


def pack(**values):
    return np.concatenate([np.atleast_1d(values[name]) for name in FIELDS]).astype(float).tolist()


def unpack(data):
    parts = np.split(np.array(data), np.cumsum(list(FIELDS.values()))[:-1])
    return dict(zip(FIELDS, parts))


class StateHistory:
    """The last few measured states and executed commands, as one roughly unit-scale vector."""

    def __init__(self, arm, max_offset_m):
        self.arm = arm
        self.max_offset_m = max_offset_m
        self.frames = deque(maxlen=HISTORY)

    def reset(self):
        self.frames.clear()

    def add(self, observation):
        joints, command = observation["joints"], observation["command"]
        center, half_range = (self.arm.upper + self.arm.lower) / 2, (self.arm.upper - self.arm.lower) / 2
        frame = np.concatenate([
            (joints[:7] - center) / half_range, joints[7:],
            # How far the robot lags behind its command: small corrections get lost in friction.
            (command[:7] - joints[:7]) / TRACKING_SCALE_RAD, command[7:],
        ])
        self.frames.append(frame)
        while len(self.frames) < HISTORY:    # A new session starts as if it had been still
            self.frames.append(frame)
        rotation = Rotation.from_euler("xyz", observation["ee_pose"][3:]).as_matrix()
        return np.concatenate([
            *self.frames,
            observation["ee_pose"][:3], rotation[:, :2].ravel(),
            observation["b"] / JOINT_OFFSET_SCALE_RAD, observation["offset"] / self.max_offset_m,
        ]).astype(np.float32)
