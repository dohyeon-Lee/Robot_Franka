"""What the policy sees: the camera, the measured hand, and the last 8 measured and target hands.

    camera feature                                   FEATURE_SIZE
    measured hand (base frame): position 3 + rotation 6          9
    measured history: 8 steps x (pose 9 + finger opening 1)     80
    target history:   8 steps x (pose 9 + gripper command 1)    80

The target is GELLO plus the accumulated residual. Both histories start with the present step
and are seen from the current measured hand, so the step-to-step change of the target is the
commanded motion (human and residual together) and its newest entry is how far the robot lags.
"""
from collections import deque

import numpy as np

from world import FEATURE_SIZE

HISTORY = 8
POSITION_SCALE, ROTATION_SCALE = 0.02, 0.1    # 2 cm and about 6 degrees become 1
IDENTITY = np.eye(3)[:, :2]


def relative(position, matrix, hand, hand_matrix):
    """A pose seen from the hand: position 3 and rotation 6, all zero when the two are equal."""
    turn = hand_matrix.T @ matrix
    return np.concatenate([hand_matrix.T @ (position - hand) / POSITION_SCALE,
                           (turn[:, :2] - IDENTITY).ravel() / ROTATION_SCALE])


class Observer:
    size = FEATURE_SIZE + 9 + 2 * HISTORY * 10

    def __init__(self, world):
        self.clear(world)

    def clear(self, world):
        """At the start of an episode the past is the present, repeated."""
        self.measured, self.target = deque(maxlen=HISTORY), deque(maxlen=HISTORY)
        for _ in range(HISTORY):
            self.add(world)

    def add(self, world):
        """Call once after every world step."""
        self.measured.appendleft((world.position, world.matrix, world.opening))
        position, matrix = world.target()
        self.target.appendleft((position, matrix, 1.0 if world.closed else -1.0))

    def vector(self, world):
        hand, hand_matrix = world.position, world.matrix
        history = [np.append(relative(position, matrix, hand, hand_matrix), gripper)
                   for position, matrix, gripper in (*self.measured, *self.target)]
        return np.concatenate([world.feature(), hand / 0.2, hand_matrix[:, :2].ravel(),
                               *history]).astype(np.float32)
