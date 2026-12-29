"""Trains next to teleop: reads new steps from the session, writes weights for the policy node.

Training and inference run independently. Cap optimizer steps by wall time and publish
each update so the policy can load the latest weights at every control step.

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

from experience import filenames, earlier_sessions, read_experience
from joint_norm import CALIBRATION_STEPS, JointNorm
from observation import action_space, motion_scale, output_size
from policy import MIN_UPDATES, check_settings, choose_device, fixed_settings, live_file
from replay import ReplayBuffer
from steering import human_moved, steering_limits
from training import Trainer

MAX_UPDATES_PER_S = 8
IDLE_S = 2.0                  # Without new steps for this long (HOME, waiting), do not overfit the old ones
BATCH_SIZE = 960              # As in Live Imitation
REPORT_EVERY_S = 2.0
SAVE_EVERY_S = 30.0


def write_atomically(path, write):
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    temporary.replace(path)


class Learner:
    norm = None

    def __init__(self, config, session, device, seed=0):
        torch.manual_seed(seed)
        self.config = config
        self.session = Path(session)
        self.folder = Path(config["learning"]["folder"])
        self.random = np.random.default_rng(seed)
        self.data_file, self.actor_file, self.checkpoint_file = filenames(config)
        limits = steering_limits(config) if config["learning"].get("human_only") else None
        scale = motion_scale(config)
        if action_space(config) == "joint":
            self.norm = JointNorm(device, steering_limits(config))
            scale = np.ones(7)  # Preserve raw radians in replay until the statistics are frozen.
        self.buffer = ReplayBuffer(device, scale, config["learning"]["correction_steps"],
                                   config["learning"]["present_first"], motion_dim=output_size(config) - 1,
                                   intervention_limits=limits, same_step=action_space(config) == "joint")
        self.trainer = Trainer(device, config)
        self.rows_read = 0
        self.paused = False
        self.pause_at = config["learning"].get("pause_at_updates", 0)
        self.next_update = 0.0
        self.last_step = -np.inf  # When new steps last arrived
        self.moved = []           # Did the human steer? For the steps since the last report
        self.metrics = {}
        self.restore(device)

    def restore(self, device):
        path = self.folder / self.checkpoint_file
        if path.is_file():
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            check_settings(checkpoint, self.config)
            if self.norm is not None:
                self.norm.load(checkpoint.get("joint_norm"))
            self.trainer.load_state_dict(checkpoint["trainer"])
        for earlier in earlier_sessions(self.session, self.config["learning"]["name"], self.config):
            rows = read_experience(earlier, config=self.config)
            if len(rows):
                self.buffer.add(rows, earlier.parent)
                if self.norm is not None:
                    self.norm.observe(rows, earlier.parent)

    def read_new_steps(self):
        rows = read_experience(self.session / self.data_file, self.rows_read, self.config)
        if len(rows):
            added = self.buffer.add(rows, self.session, self.rows_read)
            if self.norm is not None:
                self.norm.observe(rows, self.session)
            self.rows_read += len(rows)
            if added or not self.buffer.human_only:
                self.last_step = time.monotonic()
            human = rows["eef_human"] if "eef_human" in rows.dtype.names else rows["human"]
            self.moved.extend(human_moved(human, rows["pull"], steering_limits(self.config)))

    def ready(self):
        if self.norm is not None and self.norm.stats is None:
            return False
        return len(self.buffer) >= self.buffer.min_transitions and time.monotonic() - self.last_step < IDLE_S

    def update(self):
        batch = self.buffer.sample(BATCH_SIZE, self.random)
        if self.norm is not None:
            self.norm.normalize(batch)
        self.metrics = self.trainer.update(batch)

    def sync_pause(self, initial=False):
        """Acknowledge the operator between complete optimizer steps and publications."""
        request = self.session / "pause_learning.request"
        automatic = bool(self.pause_at and self.trainer.updates == self.pause_at)
        if automatic:
            self.pause_at = 0  # Resume must be able to advance past this update.
            request.touch()
        requested = request.exists()
        if not initial and requested == self.paused:
            return
        self.paused = requested
        event = {"t": time.monotonic(), "paused": self.paused, "updates": self.trainer.updates,
                 "automatic": automatic}
        write_atomically(self.session / "learner.txt", lambda path: path.write_text(self.status()))
        write_atomically(self.session / "learning_state.json", lambda path: path.write_text(json.dumps(event)))
        with (self.session / "learning_events.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")

    def train_once(self, live):
        """Return seconds to wait. Never catch up with a burst after a pause or slow update."""
        if self.paused or not self.ready():
            return 0.02
        now = time.monotonic()
        if now >= self.next_update:
            self.next_update = now + 1.0 / MAX_UPDATES_PER_S
            self.update()
            self.publish(live)
            if self.trainer.updates == self.pause_at:
                self.sync_pause()
        return max(0.0, self.next_update - time.monotonic())

    # --- Output ---

    def publish(self, path):
        if not torch.isfinite(self.trainer.flat).all():
            raise FloatingPointError("Non-finite RGB parameters, publication stopped")
        weights = {"flat": self.trainer.flat.cpu(),
                   "updates": self.trainer.updates, "t": time.monotonic(), "settings": fixed_settings(self.config)}
        if self.norm is not None:
            weights["joint_norm"] = self.norm.stats
        write_atomically(path, lambda temporary: torch.save(weights, temporary))

    def save(self):
        """For the next run."""
        checkpoint = {"trainer": self.trainer.state_dict(), "settings": fixed_settings(self.config)}
        if self.norm is not None:
            checkpoint["joint_norm"] = self.norm.stats
        write_atomically(self.folder / self.checkpoint_file, lambda path: torch.save(checkpoint, path))
        self.publish(self.folder / self.actor_file)

    def status(self):
        if self.paused:
            policy = "Policy still active" if self.trainer.updates >= MIN_UPDATES else "Residual still off"
            return f"Learning paused at {self.trainer.updates} updates · {policy} · Data collection enabled"
        if self.norm is not None and self.norm.stats is None:
            return f"Joint normalization · {self.norm.count}/{CALIBRATION_STEPS} human steps · Residual off"
        if self.buffer.human_only and not self.ready():
            return f"Waiting for human input · {self.buffer.total} eligible chunks · {self.trainer.updates} updates"
        if len(self.buffer) < self.buffer.min_transitions:
            if self.buffer.min_transitions == 1:
                return f"Collecting data · waiting for {self.buffer.rows_after + 1} consecutive steps"
            return f"Collecting data · {len(self.buffer)} / {self.buffer.min_transitions} steps"
        if self.trainer.updates < MIN_UPDATES:
            return f"Training · residual starts at {MIN_UPDATES} updates · now {self.trainer.updates}"
        return f"{'Training' if self.ready() else 'Paused (no new data)'} · {self.buffer.total} chunks · {self.trainer.updates} updates"

    def report(self):
        """One line per REPORT_EVERY_S for learner.jsonl."""
        record = {"t": time.monotonic(), "steps": self.buffer.total, "updates": self.trainer.updates,
                  "moved": float(np.mean(self.moved)) if self.moved else None}
        record["paused"] = self.paused
        if self.norm is not None:
            record["normalization_steps"] = self.norm.count
        if self.buffer.human_only:
            record["eligible_chunks"] = self.buffer.total
            record["steps"] = self.rows_read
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
    learner.sync_pause(initial=True)
    reported = saved = time.monotonic()
    with (args.session / "learner.jsonl").open("w", buffering=1) as log:
        try:
            while not stopping:
                learner.read_new_steps()
                if stopping:
                    break
                learner.sync_pause()
                wait = learner.train_once(live)
                if wait > 0 and not stopping:
                    time.sleep(wait)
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
