"""Trains next to teleop: reads new steps from the session, writes weights for the policy node.

Asynchronous, after Live Imitation (arXiv 2612.16126) and the same as in sim/train/src/learn.py: while
new steps keep coming it trains without pause and publishes after every few updates; the policy node
takes the newest weights at every step. Neither waits for the other.

Needs no ROS. Stopping it at any time is safe; the next run continues from the checkpoint.
"""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
import yaml

from experience import CHECKPOINT_FILE, FILE_NAME, earlier_sessions, read_experience
from observation import largest_step
from policy import ACTOR_FILE, check_settings, choose_device, fixed_settings, live_file
from replay import MIN_TRANSITIONS, ReplayBuffer
from steering import human_moved, steering_limits
from training import Trainer

UPDATES_PER_PUBLISH = 5
IDLE_S = 2.0                  # Without new steps for this long (HOME, waiting), do not overfit the old ones
BATCH_SIZE = 64
REPORT_EVERY_S = 2.0
SAVE_EVERY_S = 30.0


def write_atomically(path, write):
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    temporary.replace(path)


class Learner:
    def __init__(self, config, session, device, seed=0):
        torch.manual_seed(seed)
        self.config = config
        self.session = Path(session)
        self.folder = Path(config["learning"]["folder"])
        self.random = np.random.default_rng(seed)
        self.buffer = ReplayBuffer(device, largest_step(config), config["learning"]["correction_steps"],
                                   config["learning"]["present_first"])
        self.trainer = Trainer(device)
        self.rows_read = 0
        self.last_step = -np.inf  # When new steps last arrived
        self.moved = []           # Did the human steer? For the steps since the last report
        self.metrics = {}
        self.restore(device)

    def restore(self, device):
        path = self.folder / CHECKPOINT_FILE
        if path.is_file():
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            check_settings(checkpoint, self.config)
            self.trainer.load_state_dict(checkpoint["trainer"])
        for earlier in earlier_sessions(self.session, self.config["learning"]["name"]):
            rows = read_experience(earlier)
            if len(rows):
                self.buffer.add(rows, earlier.parent)

    def read_new_steps(self):
        rows = read_experience(self.session / FILE_NAME, self.rows_read)
        if len(rows):
            self.buffer.add(rows, self.session, self.rows_read)
            self.rows_read += len(rows)
            self.last_step = time.monotonic()
            self.moved.extend(human_moved(rows["human"], rows["pull"], steering_limits(self.config)))

    def ready(self):
        return len(self.buffer) >= MIN_TRANSITIONS and time.monotonic() - self.last_step < IDLE_S

    def update(self):
        self.metrics = self.trainer.update(self.buffer.sample(BATCH_SIZE, self.random))

    # --- Output ---

    def publish(self, path):
        if not torch.isfinite(self.trainer.flat).all():
            raise FloatingPointError("Non-finite RGB parameters, publication stopped")
        weights = {"flat": self.trainer.flat.cpu(),
                   "updates": self.trainer.updates, "t": time.monotonic(), "settings": fixed_settings(self.config)}
        write_atomically(path, lambda temporary: torch.save(weights, temporary))

    def save(self):
        """For the next run."""
        checkpoint = {"trainer": self.trainer.state_dict(), "settings": fixed_settings(self.config)}
        write_atomically(self.folder / CHECKPOINT_FILE, lambda path: torch.save(checkpoint, path))
        self.publish(self.folder / ACTOR_FILE)

    def status(self):
        if len(self.buffer) < MIN_TRANSITIONS:
            return f"Collecting data · {len(self.buffer)} / {MIN_TRANSITIONS} steps"
        return f"{'Training' if self.ready() else 'Paused (no new data)'} · {self.buffer.total} steps · {self.trainer.updates} updates"

    def report(self):
        """One line per REPORT_EVERY_S for learner.jsonl."""
        record = {"t": time.monotonic(), "steps": self.buffer.total, "updates": self.trainer.updates,
                  "moved": float(np.mean(self.moved)) if self.moved else None}
        record.update({name: float(value) for name, value in self.metrics.items()})
        self.moved = []
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    learner = Learner(yaml.safe_load(args.config.read_text()), args.session, choose_device())

    # Finish the current Adam step before saving. An interrupt during optimizer.step
    # would otherwise persist a mix of old and new parameters.
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    live = live_file(args.session)
    reported = saved = time.monotonic()
    with (args.session / "learner.jsonl").open("w", buffering=1) as log:
        try:
            while not stopping:
                learner.read_new_steps()
                if learner.ready():
                    for _ in range(UPDATES_PER_PUBLISH):
                        if stopping:
                            break
                        learner.update()
                    learner.publish(live)
                else:
                    time.sleep(0.02)
                now = time.monotonic()
                if now - reported > REPORT_EVERY_S:
                    reported = now
                    write_atomically(args.session / "learner.txt", lambda path: path.write_text(learner.status()))
                    log.write(json.dumps(learner.report()) + "\n")
                if now - saved > SAVE_EVERY_S and learner.trainer.updates:
                    saved = now
                    learner.save()
            if learner.trainer.updates:
                learner.save()
        finally:
            live.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
