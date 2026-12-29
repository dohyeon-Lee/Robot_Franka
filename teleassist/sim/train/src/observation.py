"""What the policy sees: the camera, the last 8 measured hands and the last 8 actual actions.

    camera feature                                      FEATURE_SIZE
    measured hand (base frame): position 3 + rotation 6             9
    state history:   8 steps x (pose 9 + finger opening 1)         80
    action history:  8 steps x (motion 6 + gripper command 1)      56

An actual action is the motion of one step, human and residual together (with the exploration
noise that was applied), in the hand frame and as a fraction of the largest residual step.
Both histories start with the newest step: the present hand and the motion that led to it.

state_history 1: only the present hand 9 and finger opening 1, with the action history unchanged.
history 1: that and only the last action 7.
"""
from collections import deque

import numpy as np

from world import FEATURE_SIZE, MAX_STEP

POSITION_SCALE, ROTATION_SCALE = 0.02, 0.1    # 2 cm and about 6 degrees become 1
IDENTITY = np.eye(3)[:, :2]


def relative(position, matrix, hand, hand_matrix):
    """A pose seen from the hand: position 3 and rotation 6, all zero when the two are equal."""
    turn = hand_matrix.T @ matrix
    return np.concatenate([hand_matrix.T @ (position - hand) / POSITION_SCALE,
                           (turn[:, :2] - IDENTITY).ravel() / ROTATION_SCALE])


def observation_size(history, state_history=None):
    """history: steps of both histories; state_history: steps of the state alone, if different."""
    states = state_history or history
    # The newest pose of the state history is always zero; without older ones it is left out.
    return FEATURE_SIZE + 9 + (10 * states if states > 1 else 1) + 7 * history


class Observer:
    def __init__(self, world, history, state_history=None):
        self.history, self.states = history, state_history or history
        self.clear(world)

    def clear(self, world):
        """At the start of an episode the hand has not moved: the present pose, repeated, and zero motion."""
        self.measured, self.actions = deque(maxlen=self.states), deque(maxlen=self.history)
        still = {"total": np.zeros(6), "closed": 1.0 if world.closed else -1.0}
        for _ in range(self.history):
            self.add(world, still)

    def add(self, world, result):
        """Call once after every world step, with what it returned."""
        self.measured.appendleft((world.position, world.matrix, world.opening))
        self.actions.appendleft(np.append(result["total"] / MAX_STEP, result["closed"]))

    def vector(self, world):
        hand, hand_matrix = world.position, world.matrix
        states = [np.append(relative(position, matrix, hand, hand_matrix), opening)
                  for position, matrix, opening in self.measured] if self.states > 1 else [[world.opening]]
        return np.concatenate([world.feature(), hand / 0.2, hand_matrix[:, :2].ravel(),
                               *states, *self.actions]).astype(np.float32)
