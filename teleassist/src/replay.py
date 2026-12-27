"""Replay buffer on the learner's device."""
import numpy as np
import torch

from observation import HUMAN, POLICY
from reward import LOOKAHEAD, label

CAPACITY = 200_000    # Steps, about 3.7 hours at 15 Hz (500 MB)
IMITATE_STEPS = 3      # The policy imitates the average motion of the steps after an observation
UNDO_STEPS = 30        # A human who reverts the gripper within 2 s says that the change was wrong


class ReplayBuffer:
    """Keeps the steps in order; transition i uses rows i, i+1 and i+2."""

    def __init__(self, device, settings, capacity=CAPACITY):
        self.device = device
        self.settings = settings
        self.capacity = capacity
        self.tail = None                              # Rows whose reward still needs later rows
        self.columns = None                           # name: tensor with `capacity` rows
        self.size = 0
        self.usable = np.zeros(capacity, bool)
        self.choices = np.zeros(0, int)
        self.last_step = None                         # Step number of the newest row
        self.policy_change = None                     # Row in which the policy last changed the gripper
        self.total = 0                                # Usable transitions ever added

    def __len__(self):
        return len(self.choices)

    def add(self, rows):
        """Append consecutive rows. Returns the labels of the transitions that became usable."""
        if self.size + len(rows) > self.capacity:
            self.drop_oldest(max(self.capacity // 4, self.size + len(rows) - self.capacity))
        first = self.size - (0 if self.tail is None else len(self.tail))
        self.store(rows)

        # Label again from the first row that was still waiting for its future.
        waiting = rows if self.tail is None else np.concatenate([self.tail, rows])
        labels = label(waiting, self.settings)
        new = labels["usable"] & ~self.usable[first:self.size]
        index = first + np.flatnonzero(new)
        self.columns["reward"][index] = self.tensor(labels["reward"][new])
        self.usable[index] = True
        self.choices = np.flatnonzero(self.usable)
        self.total += len(index)
        self.tail = waiting[-(LOOKAHEAD + 2):]
        return {name: values[new] for name, values in labels.items()}

    def store(self, rows):
        closed = 2 * rows["closed"][:, None] - 1
        intended = rows["total"] - rows["noise"]      # Nobody wanted the exploration noise
        values = {
            "feature": rows["feature"], "state": rows["state"],
            "human": np.hstack([rows["human"] / self.settings.max_step, rows["pull"][:, None]]),
            "action": np.hstack([rows["residual"] / self.settings.max_step, closed]),
            "intended": np.hstack([intended / self.settings.max_step, closed]),
            "reward": np.zeros(len(rows)),
        }
        if self.columns is None:
            self.columns = {name: torch.zeros(self.capacity, *value.shape[1:], device=self.device)
                            for name, value in values.items()}
        for name, value in values.items():
            self.columns[name][self.size:self.size + len(rows)] = self.tensor(value)
        for index, row in enumerate(rows, self.size):
            self.correct_gripper(index, row)
        self.size += len(rows)

    def correct_gripper(self, index, row):
        """When the human reverts the policy, the steps in between should not be imitated."""
        if self.last_step is None or row["step"] != self.last_step + 1:
            self.policy_change = None
        self.last_step = row["step"]
        if row["changed_by"] == POLICY:
            self.policy_change = index
        elif row["changed_by"] == HUMAN:
            if self.policy_change is not None and index - self.policy_change <= UNDO_STEPS:
                self.columns["intended"][self.policy_change:index, 6] = float(2 * row["closed"] - 1)
            self.policy_change = None

    def drop_oldest(self, count):
        for column in self.columns.values():
            column[:self.size - count] = column[count:self.size].clone()
        self.usable = np.concatenate([self.usable[count:], np.zeros(count, bool)])
        self.size -= count
        if self.policy_change is not None:
            self.policy_change = max(0, self.policy_change - count)

    def sample(self, batch_size, random):
        row = torch.as_tensor(random.choice(self.choices, batch_size), device=self.device)
        columns = self.columns
        wanted = torch.stack([columns["intended"][row + 1 + k] for k in range(IMITATE_STEPS)])
        return {
            "wanted": torch.cat([wanted[..., :6].mean(0), wanted[-1, :, 6:]], dim=-1),
            "feature": columns["feature"][row], "state": columns["state"][row],
            "human": columns["human"][row + 1], "action": columns["action"][row + 1],
            "reward": columns["reward"][row],
            "next_feature": columns["feature"][row + 1], "next_state": columns["state"][row + 1],
            "next_human": columns["human"][row + 2],
        }

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values, np.float32), device=self.device)
