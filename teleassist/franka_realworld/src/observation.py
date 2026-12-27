"""What happens at every control step: one message, and the policy state built from it.

Motions are (dx, dy, dz, rotation vector) in metres and radians, in the hand frame.
"""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

OBSERVATION_TOPIC = "/teleassist/observation"
FIELDS = {
    "step": 1,          # Counts from 0 in every following session
    "joints": 8,        # Measured, with gripper (0 open, 1 closed)
    "target": 6,        # Commanded hand after this step, GELLO with the accumulated residual: position, rotation vector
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

HISTORY = 8                                   # Steps, 0.5 s
POSITION_SCALE, ROTATION_SCALE = 0.02, 0.1    # 2 cm and about 6 degrees become 1
HAND_CENTER, HAND_RANGE = np.array([0.5, 0.0, 0.25]), 0.2    # Usual hand positions in the base frame, metres
IDENTITY = np.eye(3)[:, :2]
STATE_SIZE = 9 + 2 * HISTORY * 10


def pack(fields=FIELDS, **values):
    return np.concatenate([np.atleast_1d(values[name]) for name in fields]).astype(float).tolist()


def unpack(data, fields=FIELDS):
    parts = np.split(np.array(data), np.cumsum(list(fields.values()))[:-1])
    return dict(zip(fields, parts))


def largest_step(config):
    """The limit of one residual for each of its six numbers."""
    residual = config["residual"]
    return np.array([residual["max_step_mm"] / 1000] * 3 + [np.radians(residual["max_step_deg"])] * 3)


def relative(position, matrix, hand, hand_matrix):
    """A pose seen from the hand: position 3 and rotation 6, all zero when the two are equal."""
    turn = hand_matrix.T @ matrix
    return np.concatenate([hand_matrix.T @ (position - hand) / POSITION_SCALE,
                           (turn[:, :2] - IDENTITY).ravel() / ROTATION_SCALE])


class StateHistory:
    """What the policy sees besides the camera; the same as in sim/train/src/observation.py.

        measured hand (base frame): position 3 + rotation 6          9
        measured history: 8 steps x (pose 9 + finger opening 1)     80
        target history:   8 steps x (pose 9 + gripper command 1)    80

    Both histories start with the present step and are seen from the current measured hand, so the
    step-to-step change of the target is the commanded motion (human and residual together) and its
    newest entry is how far the robot lags. What the human did is not marked as such: later another
    controller gives those signals.
    """

    def __init__(self, arm):
        self.arm = arm
        self.reset()

    def reset(self):
        self.measured, self.target = deque(maxlen=HISTORY), deque(maxlen=HISTORY)

    def add(self, observation):
        """Call once per step. Returns the state (STATE_SIZE)."""
        joints, target = observation["joints"], observation["target"]
        hand, hand_matrix = self.arm.hand(joints[:7])
        measured = hand, hand_matrix, 1 - joints[7]
        commanded = target[:3], Rotation.from_rotvec(target[3:]).as_matrix(), 2 * observation["closed"][0] - 1
        # At the start of a following session the past is the present, repeated.
        for _ in range(1 if self.measured else HISTORY):
            self.measured.appendleft(measured)
            self.target.appendleft(commanded)
        history = [np.append(relative(position, matrix, hand, hand_matrix), gripper)
                   for position, matrix, gripper in (*self.measured, *self.target)]
        return np.concatenate([(hand - HAND_CENTER) / HAND_RANGE, hand_matrix[:, :2].ravel(),
                               *history]).astype(np.float32)
