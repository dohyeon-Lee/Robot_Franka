"""The joint offset b in  q_cmd = q_gello + b."""
import numpy as np

DAMPING = 0.01                # Keeps joint steps small near singular poses.
MAX_JOINT_STEP_RAD = 0.03     # Per control step.
MAX_JOINT_OFFSET_RAD = 0.2    # Same size as the existing start-alignment limit.


class ResidualOffset:
    """Keeps an end-effector displacement from the GELLO pose, realised as a joint offset b.

    The same b is a different displacement in another arm pose, so b is corrected at
    every step. Otherwise the displacement drifts by centimetres while the human moves.
    """

    def __init__(self, arm, max_step_m, max_offset_m):
        self.arm = arm
        self.max_step_m = max_step_m
        self.max_offset_m = max_offset_m
        self.reset()

    def reset(self):
        self.b = np.zeros(7)
        self.displacement = np.zeros(3)    # Metres in the base frame; no rotation.

    def step(self, dx, jacobian):
        """Move by `dx` (metres, base frame). Returns the step actually applied."""
        before = self.displacement

        # Limit the single step, then the total distance from the GELLO pose.
        target = limit_norm(before + limit_norm(dx, self.max_step_m), self.max_offset_m)
        target = before + limit_norm(target - before, self.max_step_m)

        # Solve for the whole displacement, not only dx: this also removes the drift.
        error = np.concatenate([target, np.zeros(3)]) - jacobian @ self.b
        dq = _solve_twist(jacobian, error)
        dq *= min(1.0, MAX_JOINT_STEP_RAD / max(np.abs(dq).max(), 1e-12))
        if np.abs(self.b + dq).max() <= MAX_JOINT_OFFSET_RAD:
            self.b = self.b + dq

        # Remember what b really gives, so a limited step is not made up for later.
        self.displacement = jacobian[:3] @ self.b
        return self.displacement - before

    def command(self, q_gello):
        """Add b without crossing a joint limit; the human command is never reduced."""
        lower = np.minimum(self.arm.lower, q_gello)
        upper = np.maximum(self.arm.upper, q_gello)
        return np.clip(q_gello + self.b, lower, upper)


def _solve_twist(jacobian, twist):
    """Damped least squares: the joint step for a small translation and rotation."""
    damped = jacobian @ jacobian.T + DAMPING**2 * np.eye(6)
    return jacobian.T @ np.linalg.solve(damped, twist)


def limit_norm(vector, limit):
    norm = np.linalg.norm(vector)
    return vector if norm <= limit else vector * (limit / norm)
