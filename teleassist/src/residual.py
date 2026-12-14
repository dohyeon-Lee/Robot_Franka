"""The joint offset b in  q_cmd = q_gello + b."""
import numpy as np

DAMPING = 0.01                # Keeps joint steps small near singular poses.
MAX_JOINT_STEP_RAD = 0.03     # Per control step.
MAX_JOINT_OFFSET_RAD = 0.2    # Same size as the existing start-alignment limit.


class ResidualOffset:
    """Accumulates small end-effector steps into a bounded joint offset."""

    def __init__(self, arm, max_step_m, max_offset_m):
        self.arm = arm
        self.max_step_m = max_step_m
        self.max_offset_m = max_offset_m
        self.reset()

    def reset(self):
        self.b = np.zeros(7)

    def step(self, dx, jacobian):
        """Move by `dx` (metres, base frame). Returns the step actually applied."""
        if not np.any(dx):
            return np.zeros(3)

        # Limit the single step, then the total distance from the GELLO pose.
        offset = self.distance(jacobian)
        target = limit_norm(offset + limit_norm(dx, self.max_step_m), self.max_offset_m)
        dx = limit_norm(target - offset, self.max_step_m)

        dq = _solve_position_step(jacobian, dx)
        dq *= min(1.0, MAX_JOINT_STEP_RAD / max(np.abs(dq).max(), 1e-12))
        if np.abs(self.b + dq).max() > MAX_JOINT_OFFSET_RAD:
            return np.zeros(3)
        self.b = self.b + dq
        return jacobian[:3] @ dq

    def distance(self, jacobian):
        """b as an end-effector displacement in metres (x, y, z)."""
        return jacobian[:3] @ self.b

    def command(self, q_gello):
        """Add b without crossing a joint limit; the human command is never reduced."""
        lower = np.minimum(self.arm.lower, q_gello)
        upper = np.maximum(self.arm.upper, q_gello)
        return np.clip(q_gello + self.b, lower, upper)


def _solve_position_step(jacobian, dx):
    """Damped least squares for a translation that keeps the orientation fixed."""
    twist = np.concatenate([dx, np.zeros(3)])
    damped = jacobian @ jacobian.T + DAMPING**2 * np.eye(6)
    return jacobian.T @ np.linalg.solve(damped, twist)


def limit_norm(vector, limit):
    norm = np.linalg.norm(vector)
    return vector if norm <= limit else vector * (limit / norm)
