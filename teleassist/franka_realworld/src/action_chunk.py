"""Five future actions, three control ticks between predictions."""
import numpy as np

HORIZON = 5
STRIDE = 3
AVERAGE = 3    # Steps averaged into the imitation target of each action
ACTION_SIZE = 7
OVERLAP = HORIZON - STRIDE
# Interior samples of smoothstep. Neither endpoint is repeated.
u = np.arange(1, OVERLAP + 1) / (OVERLAP + 1)
NEW_WEIGHT = (u * u * (3 - 2 * u))[:, None]


class ActionChunk:
    def __init__(self):
        self.reset()

    def reset(self):
        self.plan = None
        self.previous_step = None
        self.index = STRIDE

    def next_action(self, step, predict):
        """An observation at t always produces the command for t+1."""
        if self.previous_step is not None and step != self.previous_step + 1:
            self.reset()
        if self.index == STRIDE:
            plan = np.asarray(predict(), dtype=float).copy()
            if plan.shape != (HORIZON, ACTION_SIZE) or not np.isfinite(plan).all():
                raise ValueError("Invalid action chunk")
            if self.plan is not None:
                # Both slices describe t+1 and t+2. Blend local translation and
                # rotation increments only. Use the newest gripper intent.
                old = self.plan[STRIDE:, :6]
                plan[:OVERLAP, :6] = old + NEW_WEIGHT * (plan[:OVERLAP, :6] - old)
            self.plan = plan
            self.index = 0
        self.previous_step = step
        output = self.plan[self.index].copy()
        self.index += 1
        return output
