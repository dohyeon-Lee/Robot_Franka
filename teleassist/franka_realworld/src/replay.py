"""Replay states on device and a bounded RGB cache in host RAM."""
from functools import lru_cache
import numpy as np
import torch

from action_chunk import AVERAGE, HORIZON
from observation import HUMAN, POLICY
from wrist_image import rgb_image

CAPACITY = 200_000     # Steps, about 3.7 hours at 15 Hz
ROWS_AFTER = HORIZON + AVERAGE - 1    # Rows needed for the targets of one row
UNDO_STEPS = 30        # A human who reverts the gripper within 2 s says that the change was wrong


@lru_cache(maxsize=8192)  # Up to 1.32 GiB on host, independent of GPU capacity
def read_rgb(path):
    return rgb_image(path.read_bytes())


class ReplayBuffer:
    """Keeps the steps in order; row i is imitated from the ROWS_AFTER rows after it."""

    def __init__(self, device, max_step, capacity=CAPACITY):
        self.device = device
        self.max_step = max_step
        self.capacity = capacity
        self.images = []
        self.columns = None                           # name: tensor with `capacity` rows
        self.size = 0
        self.steps = np.zeros(capacity)               # Step number of each row; a jump is a gap
        self.choices = np.zeros(0, int)               # Rows whose next steps are known
        self.policy_change = None                     # Row in which the policy last changed the gripper
        self.total = 0                                # Usable rows ever added

    def __len__(self):
        return len(self.choices)

    def add(self, rows, session, start=0):
        """Append consecutive rows."""
        if self.size + len(rows) > self.capacity:
            self.drop_oldest(max(self.capacity // 4, self.size + len(rows) - self.capacity))
        before = len(self.choices)
        self.images.extend(session / "images" / f"{i:06d}.jpg" for i in range(start, start + len(rows)))
        self.store(rows)
        self.choices = self.usable_rows()
        self.total += len(self.choices) - before

    def usable_rows(self):
        """Rows that are followed by ROWS_AFTER rows without a gap"""
        gaps = np.concatenate([[0], np.cumsum(np.diff(self.steps[:self.size]) != 1)])
        return np.flatnonzero(gaps[ROWS_AFTER:] == gaps[:-ROWS_AFTER])

    def store(self, rows):
        closed = 2 * rows["closed"][:, None] - 1
        intended = rows["total"] - rows["noise"]      # Nobody wanted the exploration noise
        values = {
            "state": rows["state"],
            "intended": np.hstack([intended / self.max_step, closed]),
        }
        if self.columns is None:
            self.columns = {name: torch.zeros(self.capacity, *value.shape[1:], device=self.device)
                            for name, value in values.items()}
        for name, value in values.items():
            self.columns[name][self.size:self.size + len(rows)] = torch.as_tensor(np.asarray(value, np.float32))
        self.steps[self.size:self.size + len(rows)] = rows["step"]
        for index, row in enumerate(rows, self.size):
            self.correct_gripper(index, row)
        self.size += len(rows)

    def correct_gripper(self, index, row):
        """When the human reverts the policy, the steps in between should not be imitated."""
        if index == 0 or row["step"] != self.steps[index - 1] + 1:
            self.policy_change = None
        if row["changed_by"] == POLICY:
            self.policy_change = index
        elif row["changed_by"] == HUMAN:
            if self.policy_change is not None and index - self.policy_change <= UNDO_STEPS:
                self.columns["intended"][self.policy_change:index, 6] = float(2 * row["closed"] - 1)
            self.policy_change = None

    def drop_oldest(self, count):
        for column in self.columns.values():
            column[:self.size - count] = column[count:self.size].clone()
        self.steps[:self.size - count] = self.steps[count:self.size].copy()
        del self.images[:count]
        self.size -= count
        self.choices = self.usable_rows()
        if self.policy_change is not None:
            self.policy_change = max(0, self.policy_change - count)

    def sample(self, batch_size, random):
        indices = random.choice(self.choices, batch_size)
        rgb = np.stack([read_rgb(self.images[i]) for i in indices])
        row = torch.as_tensor(indices, device=self.device)
        return {"wanted": self.targets(row),
                "rgb": torch.from_numpy(rgb).to(self.device), "state": self.columns["state"][row]}

    def targets(self, row):
        """For each action the mean motion of AVERAGE steps from there, and the gripper after them.

        The next step alone is nearly the last action, which the policy sees: in the simulation it
        learned to go on moving instead of stopping at the cup.
        """
        future = row[:, None] + torch.arange(1, ROWS_AFTER + 1, device=self.device)
        steps = self.columns["intended"][future].unfold(1, AVERAGE, 1)    # Batch, HORIZON, 7, AVERAGE
        return torch.cat([steps[:, :, :6].mean(-1), steps[:, :, 6:, -1]], dim=-1)
