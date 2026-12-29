"""Teleop steps on disk: the policy node appends one row per step, the learner reads them."""
from pathlib import Path

import numpy as np
import yaml

from observation import FIELDS, STATE_SIZE, action_space, model_tag, state_size

ACTOR_FILE = f"actor_diffusion_crop_state{STATE_SIZE}.pt"
CHECKPOINT_FILE = f"learner_diffusion_crop_state{STATE_SIZE}.pt"
ROW = np.dtype([
    ("step", np.float32),                      # A jump means that the steps are not consecutive
    ("state", np.float32, STATE_SIZE),
    *((name, np.float32, FIELDS[name]) for name in ("human", "residual", "noise", "total")),
    *((name, np.float32) for name in ("pull", "closed", "changed_by")),
])
FILE_NAME = f"experience_rgb_crop_state{STATE_SIZE}.f32"    # Rows of another policy input are never mixed in


def filenames(config):
    """Separate center-cropped runs from full-frame runs for every action space."""
    space = model_tag(config)
    if space == "eef":
        space = f"state{STATE_SIZE}"
    if config and config.get("learning", {}).get("human_only"):
        space = "correction_mask_" + space
    return (f"experience_rgb_crop_{space}.f32", f"actor_diffusion_crop_{space}.pt", f"learner_diffusion_crop_{space}.pt")


def row_type(config):
    if action_space(config) != "joint":
        return ROW
    return np.dtype([("step", np.float32), ("state", np.float32, state_size(config)),
                     *((name, np.float32, 7) for name in ("human", "residual", "noise", "total")),
                     ("pull", np.float32), ("closed", np.float32), ("changed_by", np.float32),
                     ("eef_human", np.float32, 6)])


class ExperienceWriter:
    """Write each original wrist JPEG before publishing its matching row."""

    def __init__(self, session, config=None):
        self.dtype = row_type(config)
        self.images = session / "images"
        self.images.mkdir()
        self.file = (session / filenames(config)[0]).open("wb", buffering=0)    # The learner sees each row at once
        self.count = 0

    def add(self, jpeg, **values):
        row = np.zeros((), self.dtype)
        for name in self.dtype.names:
            row[name] = np.reshape(values[name], row[name].shape)
        (self.images / f"{self.count:06d}.jpg").write_bytes(jpeg)
        self.file.write(row.tobytes())
        self.count += 1


def read_experience(path, start=0, config=None):
    """Complete rows from number `start` on; empty when there is nothing new."""
    dtype = row_type(config)
    size = path.stat().st_size if path.is_file() else 0
    count = size // dtype.itemsize - start
    if count <= 0:
        return np.zeros(0, dtype)
    return np.fromfile(path, dtype, count=count, offset=start * dtype.itemsize)


def earlier_sessions(session, name, settings=None):
    """Experience files that were collected for the same learning name, oldest first."""
    files = []
    for path in sorted(Path(session).parent.glob(f"*/{filenames(settings)[0]}")):
        config = yaml.safe_load((path.parent / "config.yaml").read_text())
        if path.parent != Path(session) and config["learning"]["name"] == name:
            files.append(path)
    return files
