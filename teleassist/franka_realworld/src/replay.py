"""The steps of a learning run, images included, on the device that trains."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from diffusion import HORIZON
from observation import HUMAN, POLICY
from steering import human_moved
from wrist_image import rgb_image

CAPACITY = 200_000     # Steps, about 3.7 hours at 15 Hz. The images then take 10 GB
DEMO_STEPS = 1000      # Only for the optional present_first schedule
GRIPPER_AHEAD = 3      # The gripper target is its state this many steps after the observation
UNDO_STEPS = 30        # A human who reverts the gripper within 2 s says that the change was wrong


def read_rgb(path):
    return rgb_image(path.read_bytes())


class ReplayBuffer:
    """Keeps the steps in order; the target of row i comes from the `rows_after` rows after it.

    correction_steps: first and last step after a residual in which the human corrects it
    present_first: learn the start of the run, where the human drives alone, as a plain demonstration
    """

    def __init__(self, device, max_step, correction_steps, present_first=False, capacity=CAPACITY, motion_dim=None,
                 read=read_rgb, intervention_limits=None):
        self.device, self.read = device, read
        self.max_step = max_step
        self.motion_dim = motion_dim or len(max_step)
        self.first, self.last = correction_steps
        self.rows_after = max(HORIZON + self.last, GRIPPER_AHEAD + HORIZON - 1)
        self.demonstration = DEMO_STEPS if present_first else 0    # Rows at the start with the human alone
        self.min_transitions = self.demonstration or 1
        self.capacity = capacity
        self.images = None                            # Grows by doubling
        self.columns = None                           # name: tensor with `capacity` rows
        self.size = 0
        self.intervention_limits = intervention_limits
        self.human_only = intervention_limits is not None
        self.intervened = np.zeros(capacity, bool)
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
        self.store_images([session / "images" / f"{i:06d}.jpg" for i in range(start, start + len(rows))])
        self.store(rows)
        self.choices = self.usable_rows()
        added = len(self.choices) - before
        self.total += added
        return added

    def usable_rows(self):
        """Rows that are followed by `rows_after` rows without a gap"""
        gaps = np.concatenate([[0], np.cumsum(np.diff(self.steps[:self.size]) != 1)])
        valid = gaps[self.rows_after:] == gaps[:-self.rows_after]
        if self.human_only and len(valid):
            # Observation i predicts actions i+1..i+HORIZON. Later corrections
            # and gripper lookahead affect labels only, never chunk eligibility.
            actions = self.intervened[1:len(valid) + HORIZON]
            valid &= np.lib.stride_tricks.sliding_window_view(actions, HORIZON).any(axis=1)
        return np.flatnonzero(valid)

    def store_images(self, paths):
        with ThreadPoolExecutor(4) as pool:
            new = torch.as_tensor(np.stack(list(pool.map(self.read, paths))), device=self.device)
        end = self.size + len(new)
        if self.images is None or end > len(self.images):
            larger = torch.empty(min(max(1024, 2 * end), self.capacity), *new.shape[1:],
                                 dtype=new.dtype, device=self.device)
            if self.images is not None:
                larger[:self.size] = self.images[:self.size]
            self.images = larger
        self.images[self.size:end] = new

    def store(self, rows):
        closed = 2 * rows["closed"][:, None] - 1
        intended = rows["total"] - rows["noise"]      # Nobody wanted the exploration noise
        values = {
            "state": rows["state"],
            "intended": np.hstack([intended / self.max_step, closed]),
            "residual": (rows["residual"] - rows["noise"]) / self.max_step,
            "human": rows["human"] / self.max_step,
        }
        if self.columns is None:
            self.columns = {name: torch.zeros(self.capacity, *value.shape[1:], device=self.device)
                            for name, value in values.items()}
        for name, value in values.items():
            self.columns[name][self.size:self.size + len(rows)] = torch.as_tensor(np.asarray(value, np.float32))
        dest = slice(self.size, self.size + len(rows))
        self.steps[dest] = rows["step"]
        if self.human_only:
            arm = rows["eef_human"] if "eef_human" in rows.dtype.names else rows["human"]
            self.intervened[dest] = (human_moved(arm, rows["pull"], self.intervention_limits)
                                     | (rows["changed_by"] == HUMAN))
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
                self.columns["intended"][self.policy_change:index, -1] = float(2 * row["closed"] - 1)
            self.policy_change = None

    def drop_oldest(self, count):
        for column in (self.images, *self.columns.values()):
            column[:self.size - count] = column[count:self.size].clone()
        for column in (self.steps, self.intervened):
            column[:self.size - count] = column[count:self.size].copy()
        self.size -= count
        self.demonstration = max(0, self.demonstration - count)
        self.choices = self.usable_rows()
        if self.policy_change is not None:
            self.policy_change = max(0, self.policy_change - count)

    def sample(self, batch_size, random):
        choices = self.choices
        if self.demonstration:    # Only it, until there are as many steps with the policy; then only those
            alone = np.searchsorted(choices, self.demonstration)
            choices = choices[alone:] if not alone or len(choices) - alone >= DEMO_STEPS else choices[:alone]
        indices = random.choice(choices, batch_size)
        row = torch.as_tensor(indices, device=self.device)
        batch = {"wanted": self.targets(row), "rgb": self.images[row], "state": self.columns["state"][row]}
        if self.human_only:
            actions = indices[:, None] + 1 + np.arange(HORIZON)
            batch["human_mask"] = torch.as_tensor(self.intervened[actions], device=self.device)
        return batch

    def targets(self, row):
        """For each of the next HORIZON steps: its residual plus what the human did about it, and the gripper.

        The human sees a residual only after the delay of the robot and reacts later still, so the mean
        human motion of the `correction_steps` after it belongs to it. Masking does not change the target formula.
        """
        action, intended = row[:, None] + 1 + torch.arange(HORIZON, device=self.device), self.columns["intended"]
        later = action[..., None] + torch.arange(self.first, self.last + 1, device=self.device)
        motion = self.columns["residual"][action] + self.columns["human"][later].mean(2)
        alone = row < self.demonstration
        motion = torch.where(alone[:, None, None], intended[action, :-1], motion)
        return torch.cat([motion[..., :self.motion_dim], intended[action - 1 + GRIPPER_AHEAD, -1:]], dim=-1)
