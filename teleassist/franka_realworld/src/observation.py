"""What happens at every control step: one message, and the policy state built from it.

Motions are (dx, dy, dz, rotation vector) in metres and radians, in the hand frame.
"""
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
STATE_SIZE = 10 + 7    # Measured pose and opening, then last commanded motion and gripper


def pack(fields=FIELDS, **values):
    return np.concatenate([np.atleast_1d(values[name]) for name in fields]).astype(float).tolist()


def unpack(data, fields=FIELDS):
    parts = np.split(np.array(data), np.cumsum(list(fields.values()))[:-1])
    return dict(zip(fields, parts))


def largest_step(config):
    """The limit of one residual for each of its six numbers."""
    residual = config["residual"]
    return np.array([residual["max_step_mm"] / 1000] * 3 + [np.radians(residual["max_step_deg"])] * 3)


def current_state(arm, observation, max_step):
    """At t, total is the completed target change t-1 -> t, not a future label.

    Keep the applied noise here. Only replay removes it from future targets.
    The first observation has no preceding movement.
    """
    joints = observation["joints"]
    position, rotation = arm.hand(joints[:7])
    motion = observation["total"] / max_step if observation["step"][0] else np.zeros(6)
    command = 2.0 * observation["closed"] - 1.0
    return np.concatenate([(position - HAND_CENTER) / HAND_RANGE,
                           rotation[:, :2].ravel(), [1.0 - joints[7]],
                           motion, command]).astype(np.float32)
