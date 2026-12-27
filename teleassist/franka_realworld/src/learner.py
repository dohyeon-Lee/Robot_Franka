"""Trains next to teleop: reads new steps from the session, writes weights for the policy node.

Asynchronous, after Live Imitation (arXiv 2612.16126) and the same as in sim/train/src/learn.py: while
new steps keep coming it trains without pause and publishes after every few updates; the policy node
takes the newest weights before every decision. Neither waits for the other.

Needs no ROS. Stopping it at any time is safe; the next run continues from the checkpoint.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from experience import FILE_NAME, earlier_sessions, read_experience
from policy import ACTOR_FILE, check_settings, choose_device, fixed_settings, live_file
from replay import ReplayBuffer
from reward import RewardSettings
from training import Trainer

MIN_TRANSITIONS = 1000        # About 70 s of teleop before the first update
CRITIC_ONLY_UPDATES = 500     # With RL, the residual stays zero until the critic has learned something
UPDATES_PER_PUBLISH = 5
IDLE_S = 2.0                  # Without new steps for this long (HOME, waiting), do not overfit the old ones
BATCH_SIZE = 256
REPORT_EVERY_S = 2.0
SAVE_EVERY_S = 30.0
CHECKPOINT_FILE = "learner.pt"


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
        self.buffer = ReplayBuffer(device, RewardSettings.from_config(config))
        self.rl = config["learning"]["rl"]
        self.trainer = Trainer(device, config["reward"]["opposition_weight"], self.rl)
        self.rows_read = 0
        self.last_step = -np.inf  # When new steps last arrived
        self.labels = []          # Of the steps since the last report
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
                self.buffer.add(rows)

    def read_new_steps(self):
        rows = read_experience(self.session / FILE_NAME, self.rows_read)
        if len(rows):
            self.rows_read += len(rows)
            self.last_step = time.monotonic()
            self.labels.append(self.buffer.add(rows))

    def ready(self):
        return len(self.buffer) >= MIN_TRANSITIONS and time.monotonic() - self.last_step < IDLE_S

    def update(self):
        batch = self.buffer.sample(BATCH_SIZE, self.random)
        ready = not self.rl or self.trainer.updates >= CRITIC_ONLY_UPDATES
        self.metrics.update(self.trainer.update(batch, train_actor=ready))

    # --- Output ---

    def publish(self, path):
        weights = {"actor": {name: value.cpu() for name, value in self.trainer.actor.state_dict().items()},
                   "updates": self.trainer.updates, "t": time.monotonic(), "settings": fixed_settings(self.config)}
        write_atomically(path, lambda temporary: torch.save(weights, temporary))

    def save(self):
        """For the next run."""
        checkpoint = {"trainer": self.trainer.state_dict(), "settings": fixed_settings(self.config)}
        write_atomically(self.folder / CHECKPOINT_FILE, lambda path: torch.save(checkpoint, path))
        self.publish(self.folder / ACTOR_FILE)

    def status(self):
        if len(self.buffer) < MIN_TRANSITIONS:
            return f"데이터 모으는 중 {len(self.buffer)} / {MIN_TRANSITIONS} step"
        if self.rl and self.trainer.updates < CRITIC_ONLY_UPDATES:
            return f"critic 준비 중 {self.trainer.updates} / {CRITIC_ONLY_UPDATES}"
        return f"{'학습 중' if self.ready() else '학습 쉬는 중 (새 데이터 없음)'} · 데이터 {self.buffer.total} step · 업데이트 {self.trainer.updates}회"

    def report(self):
        """One line per REPORT_EVERY_S for learner.jsonl."""
        record = {"t": time.monotonic(), "steps": self.buffer.total, "updates": self.trainer.updates}
        for name in ("moved", "opposition"):
            values = [labels[name] for labels in self.labels]
            record[name] = float(np.concatenate(values).mean()) if any(map(len, values)) else None
        record.update({name: float(value) for name, value in self.metrics.items()})
        self.labels = []
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    learner = Learner(yaml.safe_load(args.config.read_text()), args.session, choose_device())

    live = live_file(args.session)
    reported = saved = time.monotonic()
    with (args.session / "learner.jsonl").open("w", buffering=1) as log:
        try:
            while True:
                learner.read_new_steps()
                if learner.ready():
                    for _ in range(UPDATES_PER_PUBLISH):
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
        except KeyboardInterrupt:
            pass
        finally:
            if learner.trainer.updates:
                learner.save()
            live.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
