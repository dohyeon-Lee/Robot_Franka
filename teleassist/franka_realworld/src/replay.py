"""Replay buffer on the learner's device."""
import numpy as np
import torch

from observation import HUMAN, POLICY

CAPACITY = 200_000     # Steps, about 3.7 hours at 15 Hz (550 MB)
IMITATE_STEPS = 3      # The policy imitates the average motion of the steps after an observation
UNDO_STEPS = 30        # A human who reverts the gripper within 2 s says that the change was wrong


class ReplayBuffer:
    """Keeps the steps in order; row i is imitated from the IMITATE_STEPS rows after it."""

    def __init__(self, device, max_step, capacity=CAPACITY):
        self.device = device
        self.max_step = max_step
        self.capacity = capacity
        self.columns = None                           # name: tensor with `capacity` rows
        self.size = 0
        self.steps = np.zeros(capacity)               # Step number of each row; a jump is a gap
        self.choices = np.zeros(0, int)               # Rows whose next steps are known
        self.policy_change = None                     # Row in which the policy last changed the gripper
        self.total = 0                                # Usable rows ever added

    def __len__(self):
        return len(self.choices)

    def add(self, rows):
        """Append consecutive rows."""
        if self.size + len(rows) > self.capacity:
            self.drop_oldest(max(self.capacity // 4, self.size + len(rows) - self.capacity))
        before = len(self.choices)
        self.store(rows)
        self.choices = self.usable_rows()
        self.total += len(self.choices) - before

    def usable_rows(self):
        """Rows that are followed by IMITATE_STEPS rows without a gap"""
        gaps = np.concatenate([[0], np.cumsum(np.diff(self.steps[:self.size]) != 1)])
        return np.flatnonzero(gaps[IMITATE_STEPS:] == gaps[:-IMITATE_STEPS])

    def store(self, rows):
        closed = 2 * rows["closed"][:, None] - 1
        intended = rows["total"] - rows["noise"]      # Nobody wanted the exploration noise
        values = {
            "feature": rows["feature"], "state": rows["state"],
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
        self.size -= count
        self.choices = self.usable_rows()
        if self.policy_change is not None:
            self.policy_change = max(0, self.policy_change - count)

    def sample(self, batch_size, random):
        row = torch.as_tensor(random.choice(self.choices, batch_size), device=self.device)
        columns = self.columns
        wanted = torch.stack([columns["intended"][row + 1 + k] for k in range(IMITATE_STEPS)])
        return {"wanted": torch.cat([wanted[..., :6].mean(0), wanted[-1, :, 6:]], dim=-1),
                "feature": columns["feature"][row], "state": columns["state"][row]}
