"""Teleop steps on disk: the policy node appends one row per step, the learner reads them."""
from pathlib import Path

import numpy as np
import yaml

from observation import FIELDS, STATE_SIZE

ACTOR_FILE = f"actor_rgb_chunk5x3_state{STATE_SIZE}.pt"
CHECKPOINT_FILE = f"learner_rgb_chunk5x3_state{STATE_SIZE}.pt"
ROW = np.dtype([
    ("step", np.float32),                      # A jump means that the steps are not consecutive
    ("state", np.float32, STATE_SIZE),
    *((name, np.float32, FIELDS[name]) for name in ("human", "residual", "noise", "total")),
    *((name, np.float32) for name in ("pull", "closed", "changed_by")),
])
FILE_NAME = f"experience_rgb_chunk5x3_state{STATE_SIZE}.f32"    # Rows of another policy input are never mixed in


class ExperienceWriter:
    """Write each original wrist JPEG before publishing its matching row."""

    def __init__(self, session):
        self.images = session / "images"
        self.images.mkdir()
        self.file = (session / FILE_NAME).open("wb", buffering=0)    # The learner sees each row at once
        self.count = 0

    def add(self, jpeg, **values):
        row = np.zeros((), ROW)
        for name in ROW.names:
            row[name] = np.reshape(values[name], row[name].shape)
        (self.images / f"{self.count:06d}.jpg").write_bytes(jpeg)
        self.file.write(row.tobytes())
        self.count += 1


def read_experience(path, start=0):
    """Complete rows from number `start` on; empty when there is nothing new."""
    size = path.stat().st_size if path.is_file() else 0
    count = size // ROW.itemsize - start
    if count <= 0:
        return np.zeros(0, ROW)
    return np.fromfile(path, ROW, count=count, offset=start * ROW.itemsize)


def earlier_sessions(session, name):
    """Experience files that were collected for the same learning name, oldest first."""
    files = []
    for path in sorted(Path(session).parent.glob(f"*/{FILE_NAME}")):
        config = yaml.safe_load((path.parent / "config.yaml").read_text())
        if path.parent != Path(session) and config["learning"]["name"] == name:
            files.append(path)
    return files
