"""Checks the learning code with a scripted human, without a robot or images.

A hand steers the robot to random goals and stops there. The image feature contains the goal,
so a good residual moves towards it and the human has to steer less. Not used for training.
"""
import numpy as np

from experience import FEATURE_SIZE, ROW
from observation import STATE_SIZE
from residual import limit_norm

HAND_SPEED_M = 0.006       # Per step
ROBOT_DELAY = 2            # Steps
REACTION = 3               # Steps until the human sees where the robot is
REACHED_M = 0.008          # Close enough for the human to stop steering
REST_STEPS = 10            # The human stays still at a goal before choosing the next one


class ScriptedTeleop:
    def __init__(self, max_step_m, max_offset_m, seed=0):
        self.max_step_m, self.max_offset_m = max_step_m, max_offset_m
        self.random = np.random.default_rng(seed)
        self.projection = np.random.default_rng(123).normal(size=(FEATURE_SIZE, 3))    # The "camera"
        self.hand, self.offset = np.zeros(3), np.zeros(3)
        self.robot = [np.zeros(3)] * (ROBOT_DELAY + REACTION + 1)                      # Newest last
        self.count = self.rest = self.reached = 0
        self.new_goal()

    def new_goal(self):
        self.goal = self.random.uniform(-0.1, 0.1, 3)

    def step(self, residual):
        """Apply the residual and let the human react. Returns the experience row."""
        target = limit_norm(self.offset + limit_norm(residual, self.max_step_m), self.max_offset_m)
        applied, self.offset = target - self.offset, target

        error = self.goal - self.robot[-1 - REACTION]
        self.rest = self.rest + 1 if np.linalg.norm(error) < REACHED_M else 0
        motion = np.zeros(3) if self.rest else limit_norm(0.2 * error, HAND_SPEED_M)
        motion = motion + self.random.normal(0, 0.0003, 3)
        if self.rest >= REST_STEPS:
            self.reached, self.rest = self.reached + 1, 0
            self.new_goal()
        self.hand = self.hand + motion
        self.robot = self.robot[1:] + [self.robot[-1] + 0.5 * (self.hand + self.offset - self.robot[-1])]

        row = np.zeros((), ROW)
        row["step"], row["human_motion"], row["residual"] = self.count, motion, applied
        row["feature"] = np.tanh(self.projection @ (self.goal - self.robot[-1]) / 0.05)
        self.count += 1
        return row


def run(learner, steps, noise_m, seed, learn=True):
    """Teleop for `steps`, training as on the robot. Returns moved share, opposition and goals."""
    import torch
    from policy import ExplorationNoise
    from reward import label

    settings = learner.buffer.settings
    teleop = ScriptedTeleop(settings.max_step_m, learner.config["residual"]["max_offset_mm"] / 1000, seed)
    noise = ExplorationNoise(noise_m, settings.max_step_m, seed)
    residual, rows, offsets = np.zeros(3), [], []
    for _ in range(steps):
        row = teleop.step(residual)
        rows.append(row)
        offsets.append(np.linalg.norm(teleop.offset) * 1000)
        if learn:
            learner.buffer.add(np.array([row]))
            while learner.behind():
                learner.update()
        with torch.inference_mode():
            inputs = [torch.as_tensor(row[name], device=learner.buffer.device)[None] for name in ("feature", "state")]
            action = learner.sac.actor(*inputs)[0].cpu().numpy().astype(float)
        residual = action * settings.max_step_m + noise.step()
    labels = label(np.array(rows), settings)
    usable = labels["usable"]
    return {"moved": labels["moved"][usable].mean(), "opposition": labels["opposition"][usable].mean(),
            "seconds_per_goal": steps / 15 / max(teleop.reached, 1),
            "offset_mm": np.median(offsets)}


def main(config, rounds=6, steps_per_round=2000):
    import tempfile
    from pathlib import Path
    from learner import Learner
    from policy import choose_device

    with tempfile.TemporaryDirectory() as folder:
        config["learning"]["folder"] = folder
        learner = Learner(config, Path(folder) / "sessions/now", choose_device())
        print("학습 step   조종 시간   반대 벌점   목표당 시간   보정 누적", flush=True)
        for number in range(rounds + 1):
            result = run(learner, 1500, 0.0, seed=1000, learn=False)    # Always the same goals, no noise
            print(f"{number * steps_per_round:8d}   {result['moved']:8.0%}   {result['opposition']:8.3f}"
                  f"   {result['seconds_per_goal']:8.1f}초   {result['offset_mm']:6.0f} mm", flush=True)
            if number < rounds:
                run(learner, steps_per_round, config["policy"]["noise_mm"] / 1000, seed=number)
