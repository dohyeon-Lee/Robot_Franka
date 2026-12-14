"""Replay buffer on the learner's device."""
import numpy as np
import torch

from reward import LOOKAHEAD, label

CAPACITY = 200_000    # Steps, about 3.7 hours at 15 Hz (500 MB)
HUMAN_SCALE_M = 0.01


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
        values = {
            "feature": rows["feature"], "state": rows["state"],
            "human": rows["human_motion"] / HUMAN_SCALE_M,
            "action": rows["residual"] / self.settings.max_step_m,
            "reward": np.zeros(len(rows)),
        }
        if self.columns is None:
            self.columns = {name: torch.zeros(self.capacity, *value.shape[1:], device=self.device)
                            for name, value in values.items()}
        for name, value in values.items():
            self.columns[name][self.size:self.size + len(rows)] = self.tensor(value)
        self.size += len(rows)

    def drop_oldest(self, count):
        for column in self.columns.values():
            column[:self.size - count] = column[count:self.size].clone()
        self.usable = np.concatenate([self.usable[count:], np.zeros(count, bool)])
        self.size -= count

    def sample(self, batch_size, random):
        row = torch.as_tensor(random.choice(self.choices, batch_size), device=self.device)
        columns = self.columns
        return {
            "feature": columns["feature"][row], "state": columns["state"][row],
            "human": columns["human"][row + 1], "action": columns["action"][row + 1],
            "reward": columns["reward"][row],
            "next_feature": columns["feature"][row + 1], "next_state": columns["state"][row + 1],
            "next_human": columns["human"][row + 2],
        }

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values, np.float32), device=self.device)
