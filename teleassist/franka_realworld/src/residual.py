"""The accumulated residual: where the robot hand should be, seen from the GELLO hand.

    position = GELLO position + offset          (base frame)
    rotation = GELLO rotation @ turn            (hand frame)

so a human motion keeps its direction however far the residual has moved the hand.
The joint command is solved from the GELLO joints, and is exactly those joints when
nothing has been accumulated.
"""
import numpy as np
from scipy.spatial.transform import Rotation

DAMPING = 0.01                          # Keeps joint steps small near singular poses
MAX_ITERATIONS = 20
MAX_JOINT_SPEED = 1.5                   # rad/s, of the joint offset only
MAX_JOINT_OFFSET = 1.0                  # rad
REACHED = (0.002, np.radians(1))        # A residual that the arm cannot follow this closely is refused


class HandOffset:
    """All residuals are (dx, dy, dz, rotation vector) in the frame of the commanded hand."""

    def __init__(self, arm, max_step_m, max_step_rad, workspace):
        self.arm = arm
        self.max_step = (max_step_m, max_step_rad)
        self.low, self.high = np.array(workspace, float).T
        self.reset()

    def reset(self):
        self.position, self.turn = np.zeros(3), np.eye(3)
        self.b = np.zeros(7)            # Joint offset that is being sent now

    def target(self, q_gello):
        """Commanded hand position and rotation."""
        position, rotation = self.arm.hand(q_gello)
        return position + self.position, rotation @ self.turn

    def step(self, residual, q_gello):
        """Accumulate one residual. Returns the part that was applied."""
        move = limit_norm(residual[:3], self.max_step[0])
        turn = limit_norm(residual[3:], self.max_step[1])
        if not move.any() and not turn.any():
            return np.zeros(6)
        hand, rotation = self.arm.hand(q_gello)
        # The residual never leaves the workspace; a human who is outside is not pulled back.
        low = np.minimum(self.low, hand + self.position)
        high = np.maximum(self.high, hand + self.position)
        moved = np.clip(hand + self.position + rotation @ self.turn @ move, low, high) - hand
        turned = self.turn @ Rotation.from_rotvec(turn).as_matrix()

        for position, rotated in ((moved, turned), (moved, self.turn), (self.position, turned)):
            if self.reachable(q_gello, position, rotated):
                break
        else:
            return np.zeros(6)
        applied = np.concatenate([(rotation @ self.turn).T @ (position - self.position),
                                  rotation_vector(self.turn.T @ rotated)])
        self.position, self.turn = position, rotated
        return applied

    def command(self, q_gello, seconds):
        """Joints to send, `seconds` after the previous command. The human part is never limited."""
        change = self.solve(q_gello, self.position, self.turn) - q_gello - self.b
        self.b = self.b + change * min(1.0, MAX_JOINT_SPEED * seconds / max(np.abs(change).max(), 1e-12))
        return self.within_joint_limits(q_gello + self.b, q_gello)

    # --- Inverse kinematics ---

    def solve(self, q_gello, position, turn):
        """Always starts at the GELLO joints, so the result depends on nothing that happened before."""
        q = np.array(q_gello, float)
        for _ in range(MAX_ITERATIONS):
            error = self.error(q, q_gello, position, turn)
            if np.abs(error).max() < 1e-5:
                break
            jacobian = self.arm.jacobian(q, self.arm.hand(q)[0])
            q = q + jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + DAMPING**2 * np.eye(6), error)
        return self.within_joint_limits(q, q_gello)

    def error(self, q, q_gello, position, turn):
        gello_position, gello_rotation = self.arm.hand(q_gello)
        hand, rotation = self.arm.hand(q)
        return np.concatenate([gello_position + position - hand,
                               rotation_vector(gello_rotation @ turn @ rotation.T)])

    def reachable(self, q_gello, position, turn):
        """Close enough, or at least on the way back from a pose that is out of reach."""
        q, now = self.solve(q_gello, position, turn), self.solve(q_gello, self.position, self.turn)
        offset, offset_now = np.abs(q - q_gello).max(), np.abs(now - q_gello).max()
        if offset > max(MAX_JOINT_OFFSET, offset_now):
            return False
        miss = self.miss(q, q_gello, position, turn)
        return miss <= max(1.0, self.miss(now, q_gello, self.position, self.turn))

    def miss(self, q, q_gello, position, turn):
        """Remaining error; 1 is the largest one that counts as reached."""
        error = self.error(q, q_gello, position, turn)
        return max(np.linalg.norm(error[:3]) / REACHED[0], np.linalg.norm(error[3:]) / REACHED[1])

    def within_joint_limits(self, q, q_gello):
        return np.clip(q, np.minimum(self.arm.lower, q_gello), np.maximum(self.arm.upper, q_gello))


def rotation_vector(matrix):
    return Rotation.from_matrix(matrix).as_rotvec()


def limit_norm(vector, limit):
    norm = np.linalg.norm(vector)
    return vector if norm <= limit else vector * (limit / norm)
