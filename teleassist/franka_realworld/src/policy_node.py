"""Answers every observation (15 Hz) with the residual for the next step.

The policy predicts several steps at once (diffusion.py) and is asked again when they have run.

Without a fresh wrist image nothing is published, which the assist node treats as zero.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64MultiArray
import yaml

from experience import ROW, ExperienceWriter
from kinematics import FrankaArm
from observation import (ACTION_FIELDS, ACTION_TOPIC, OBSERVATION_TOPIC, StateHistory, largest_step,
                         JOINT_ACTION, JOINT_FIELDS, FIELDS, JointHistory, action_space, motion_scale, state_size,
                         pack, unpack)
from policy import MIN_UPDATES, ExplorationNoise, Policy, choose_device, live_file
from wrist_image import HEIGHT, WIDTH, IMAGE_TOPIC, rgb_image

MAX_IMAGE_AGE_S = 0.3


class PolicyNode(Node):
    def __init__(self, config, policy, log_file, experience=None):
        super().__init__("teleassist_policy")
        self.max_step = largest_step(config)
        self.policy = policy
        self.last_observation = -np.inf
        self.control_hz = config["control_hz"]
        self.max_interval = 1.5 / self.control_hz
        self.space = action_space(config)
        if self.space == "joint":
            self.noise = None
            self.history = JointHistory(motion_scale(config))
        else:
            self.noise = ExplorationNoise(config["policy"]["noise_mm"], self.max_step)
            self.history = StateHistory(FrankaArm(), self.max_step)
        self.log_file = log_file
        self.experience = experience    # Only when learning
        self.previous_step = -1
        self.forget_plan()
        self.jpeg = None
        self.image_time = -np.inf

        latest_only = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.action_pub = self.create_publisher(Float64MultiArray, ACTION_TOPIC, 1)
        self.create_subscription(CompressedImage, IMAGE_TOPIC, self.on_image, latest_only)
        self.create_subscription(Float64MultiArray, OBSERVATION_TOPIC, self.on_observation, 1)

    def forget_plan(self):
        self.plan, self.last = [], None    # Outputs for the next steps, and that of the step before

    def on_image(self, msg):
        self.jpeg = bytes(msg.data)
        self.image_time = time.monotonic()

    def on_observation(self, msg):
        start = time.monotonic()
        fields = JOINT_FIELDS if self.space == "joint" else FIELDS
        if len(msg.data) != sum(fields.values()):
            return
        observation = unpack(msg.data, fields)
        step = int(observation["step"][0])
        if step != self.previous_step + 1 or start - self.last_observation > self.max_interval:
            self.forget_plan()
            if self.noise is not None:
                self.noise.reset()
        self.previous_step = step
        self.last_observation = start
        state = self.history.add(observation)
        image_age = start - self.image_time
        if image_age > MAX_IMAGE_AGE_S:
            self.forget_plan()
            self.log(start, observation, image_age_ms=None)
            return

        predicted = not self.plan
        if predicted:
            self.plan = list(self.policy(rgb_image(self.jpeg), state, self.last))
        output = self.last = self.plan.pop(0)
        elapsed = time.monotonic() - start
        if elapsed >= 1 / self.control_hz or image_age + elapsed > MAX_IMAGE_AGE_S:
            self.forget_plan()
            self.log(start, observation, image_age_ms=image_age * 1000, late=True, compute_ms=elapsed * 1000)
            return
        residual = output[:-1]
        noise = self.noise.step() if self.noise is not None else np.zeros(7)
        if self.space == "xyz":
            residual = np.r_[residual, np.zeros(3)]
            noise[3:] = 0
        fields = JOINT_ACTION if self.space == "joint" else ACTION_FIELDS
        self.action_pub.publish(Float64MultiArray(data=pack(
            fields, residual=residual, gripper=output[-1], noise=noise)))
        self.log(start, observation, image_age_ms=image_age * 1000,
                 **({"compute_ms": (time.monotonic() - start) * 1000} if predicted else {}),
                 updates=self.policy.updates, weights_age_ms=self.policy.weights_age_ms(), output=output.tolist(), noise=noise.tolist())

        # After the answer, so that writing does not delay the residual.
        if self.experience is not None:
            seen = {name: observation[name] for name in ROW.names if name in observation}
            if self.space == "joint":
                seen["eef_human"] = seen["human"]
                for key in ("human", "residual", "total"):
                    seen[key] = observation["joint_" + key]
                seen["noise"] = np.zeros(7)
            self.experience.add(self.jpeg, **seen, state=state)
        if not self.plan:    # The next step predicts again: with the newest weights
            self.policy.reload()

    def log(self, start, observation, **values):
        record = {"t": start, "step": int(observation["step"][0]), **values}
        self.log_file.write(json.dumps(record) + "\n")


def measure_compute_ms(policy):
    """The first calls are slow, so run some before teleop and time the last ones."""
    rgb, state = np.zeros((HEIGHT, WIDTH, 3), np.uint8), np.zeros(state_size(policy.config), np.float32)
    times = []
    for _ in range(30):
        start = time.monotonic()
        policy(rgb, state)
        times.append((time.monotonic() - start) * 1000)
    return max(times[10:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    notice = args.session / "notice.txt"

    notice.write_text("Loading policy. Do not start yet.")
    policy = Policy(choose_device(), config, live_file(args.session) if config["mode"] == "learn" else None)
    policy.reload()
    compute_ms = measure_compute_ms(policy)
    if compute_ms > 1000 / config["control_hz"] / 2:
        raise RuntimeError(f"Policy inference too slow at {compute_ms:.0f} ms ({policy.device})")

    rclpy.init(args=[])
    with (args.session / "policy.jsonl").open("w") as log_file:
        experience = ExperienceWriter(args.session, config) if config["mode"] == "learn" else None
        node = PolicyNode(config, policy, log_file, experience)
        trained = (f"{policy.updates} updates" if policy.updates >= MIN_UPDATES else
                   f"Zero output until {MIN_UPDATES} updates")
        noise_mm = config["policy"]["noise_mm"]
        notice.write_text(f"Policy {node.space.upper()} ({policy.device}, {compute_ms:.0f} ms) · {trained} · "
                          + (f"Noise {noise_mm:g} mm, robot moves automatically" if noise_mm else "No noise"))
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
