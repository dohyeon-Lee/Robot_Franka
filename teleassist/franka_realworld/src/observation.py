"""What happens at every control step: one message, and the policy state built from it.

Cartesian motions are in the hand frame. Joint mode also carries seven joint deltas in radians.
"""
from collections import deque

import numpy as np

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

HAND_CENTER, HAND_RANGE = np.array([0.5, 0.0, 0.25]), 0.2    # Usual hand positions in the base frame, metres
POSITION_SCALE, ROTATION_SCALE = 0.02, 0.1    # Earlier poses seen from the hand: 2 cm and about 6 degrees become 1
HISTORY = 8            # Steps, 0.5 s: covers the robot's delay of 2 to 3 steps
STATE_SIZE = 9 + HISTORY * (9 + 1) + HISTORY * 7    # Measured hand; earlier hands and openings; commanded motions and gripper


def pack(fields=FIELDS, **values):
    return np.concatenate([np.atleast_1d(values[name]) for name in fields]).astype(float).tolist()


def unpack(data, fields=FIELDS):
    if fields is FIELDS and len(data) == sum(JOINT_FIELDS.values()):
        fields = JOINT_FIELDS
    parts = np.split(np.array(data), np.cumsum(list(fields.values()))[:-1])
    return dict(zip(fields, parts))


def largest_step(config):
    """The limit of one residual for each of its six numbers."""
    residual = config["residual"]
    return np.array([residual["max_step_mm"] / 1000] * 3 + [np.radians(residual["max_step_deg"])] * 3)


def relative(position, rotation, hand, hand_rotation):
    """A pose seen from the hand: position 3 and rotation 6, all zero when the two are equal."""
    turn = hand_rotation.T @ rotation
    return np.concatenate([hand_rotation.T @ (position - hand) / POSITION_SCALE,
                           (turn - np.eye(3))[:, :2].ravel() / ROTATION_SCALE])


class StateHistory:
    """The policy state from the last HISTORY observations, newest first. The same as in sim/train/src/observation.py.

    At t, total is the completed target change t-1 -> t, not a future label. It keeps the
    applied noise; only replay removes that from the targets.
    """

    def __init__(self, arm, max_step):
        self.arm = arm
        self.max_step = max_step
        self.hands, self.actions = deque(maxlen=HISTORY), deque(maxlen=HISTORY)
        self.previous_step = None

    def add(self, observation):
        """Call once for every observation, also for those without an image."""
        step = int(observation["step"][0])
        joints = observation["joints"]
        hand, hand_rotation = self.arm.hand(joints[:7])
        opening = 1.0 - joints[7]
        command = 2.0 * observation["closed"] - 1.0
        if self.previous_step is None or step != self.previous_step + 1:
            # Nothing is known about earlier steps: as if the hand had been still here.
            self.hands.extend([(hand, hand_rotation, opening)] * HISTORY)
            self.actions.extend([np.append(np.zeros(6), command)] * HISTORY)
        self.previous_step = step
        motion = observation["total"] / self.max_step if step else np.zeros(6)
        self.hands.appendleft((hand, hand_rotation, opening))
        self.actions.appendleft(np.append(motion, command))
        states = [np.append(relative(position, rotation, hand, hand_rotation), opened)
                  for position, rotation, opened in self.hands]
        return np.concatenate([(hand - HAND_CENTER) / HAND_RANGE, hand_rotation[:, :2].ravel(),
                               *states, *self.actions]).astype(np.float32)


def action_space(config):
    return (config or {}).get("action_space", "eef")


def state_size(config):
    return 8 + HISTORY * 8 if action_space(config) == "joint" else STATE_SIZE


def model_tag(config):
    """Namespace for datasets and models. Old joint files contain 135-D states."""
    space = action_space(config)
    return f"joint_state{state_size(config)}" if space == "joint" else space


def motion_scale(config):
    """Full motion stored in replay, including GELLO rotation in xyz mode."""
    if action_space(config) == "joint":
        return np.full(7, np.radians(config["residual"]["max_joint_step_deg"]))
    return largest_step(config)


def output_size(config):
    return {"joint": 8, "xyz": 4, "eef": 7}[action_space(config)]


JOINT_ACTION = {"residual": 7, "gripper": 1, "noise": 7}
JOINT_FIELDS = {**FIELDS, "joint_human": 7, "joint_residual": 7, "joint_total": 7,
                "joint_noise": 7, "joint_offset": 7, "sent_offset": 7}


class JointHistory:
    """Current measured joints and opening, then eight target deltas and grip commands, newest first."""
    def __init__(self, scale):
        self.scale = scale
        self.actions = deque(maxlen=HISTORY)
        self.previous_step = None

    def add(self, observation):
        step = int(observation["step"][0])
        q = observation["joints"][:7]
        opened = 1.0 - observation["joints"][7]
        grip = 2.0 * observation["closed"] - 1.0
        delta = observation["joint_total"] / self.scale
        if self.previous_step is None or step != self.previous_step + 1:
            delta = np.zeros(7)
            self.actions.extend([np.append(delta, grip)] * HISTORY)
        self.previous_step = step
        self.actions.appendleft(np.append(delta, grip))
        return np.concatenate([q, [opened], *self.actions]).astype(np.float32)
