"""Predicts at 5 Hz and publishes one residual per 15 Hz observation.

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

from action_chunk import ActionChunk
from experience import ROW, ExperienceWriter
from kinematics import FrankaArm
from observation import (ACTION_FIELDS, ACTION_TOPIC, OBSERVATION_TOPIC, STATE_SIZE, current_state, largest_step,
                         pack, unpack)
from policy import ExplorationNoise, Policy, choose_device, live_file
from wrist_image import HEIGHT, WIDTH, IMAGE_TOPIC, rgb_image

MAX_IMAGE_AGE_S = 0.3


class PolicyNode(Node):
    def __init__(self, config, policy, log_file, experience=None):
        super().__init__("teleassist_policy")
        self.max_step = largest_step(config)
        self.policy = policy
        self.chunk = ActionChunk()
        self.plan_image_time = -np.inf
        self.last_observation = -np.inf
        self.control_hz = config["control_hz"]
        self.max_interval = 1.5 / self.control_hz
        self.noise = ExplorationNoise(config["policy"]["noise_mm"], self.max_step)
        self.arm = FrankaArm()
        self.log_file = log_file
        self.experience = experience    # Only when learning
        self.previous_step = -1
        self.jpeg = None
        self.image_time = -np.inf

        latest_only = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.action_pub = self.create_publisher(Float64MultiArray, ACTION_TOPIC, 1)
        self.create_subscription(CompressedImage, IMAGE_TOPIC, self.on_image, latest_only)
        self.create_subscription(Float64MultiArray, OBSERVATION_TOPIC, self.on_observation, 1)

    def on_image(self, msg):
        self.jpeg = bytes(msg.data)
        self.image_time = time.monotonic()

    def on_observation(self, msg):
        start = time.monotonic()
        observation = unpack(msg.data)
        step = int(observation["step"][0])
        if step != self.previous_step + 1 or start - self.last_observation > self.max_interval:
            self.chunk.reset()
            self.noise.reset()
        self.previous_step = step
        self.last_observation = start
        state = current_state(self.arm, observation, self.max_step)
        image_age = start - self.image_time
        if image_age > MAX_IMAGE_AGE_S:
            self.chunk.reset()
            self.log(start, observation, image_age_ms=None)
            return

        if start - self.plan_image_time > MAX_IMAGE_AGE_S:
            self.chunk.reset()

        def predict():
            self.plan_image_time = self.image_time
            self.policy.reload()
            return self.policy(rgb_image(self.jpeg), state)

        output = self.chunk.next_action(step, predict)
        elapsed = time.monotonic() - start
        if elapsed >= 1 / self.control_hz or start + elapsed - self.plan_image_time > MAX_IMAGE_AGE_S:
            self.log(start, observation, image_age_ms=image_age * 1000, late=True,
                     chunk_index=self.chunk.index - 1, compute_ms=elapsed * 1000)
            self.chunk.reset()
            return
        noise = self.noise.step()
        self.action_pub.publish(Float64MultiArray(data=pack(
            ACTION_FIELDS, residual=output[:6], gripper=output[6], noise=noise)))
        self.log(start, observation, image_age_ms=image_age * 1000,
                 chunk_index=self.chunk.index - 1, compute_ms=(time.monotonic() - start) * 1000,
                 updates=self.policy.updates, weights_age_ms=self.policy.weights_age_ms(), output=output.tolist(), noise=noise.tolist())

        # After the answer, so that writing does not delay the residual.
        if self.experience is not None:
            seen = {name: observation[name] for name in ROW.names if name in observation}
            self.experience.add(self.jpeg, **seen, state=state)

    def log(self, start, observation, **values):
        record = {"t": start, "step": int(observation["step"][0]), **values}
        self.log_file.write(json.dumps(record) + "\n")


def measure_compute_ms(policy):
    """The first calls are slow, so run some before teleop and time the last ones."""
    rgb, state = np.zeros((HEIGHT, WIDTH, 3), np.uint8), np.zeros(STATE_SIZE, np.float32)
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
        experience = ExperienceWriter(args.session) if config["mode"] == "learn" else None
        node = PolicyNode(config, policy, log_file, experience)
        trained = f"{policy.updates} updates" if policy.updates else "Untrained, zero output"
        noise_mm = config["policy"]["noise_mm"]
        notice.write_text(f"Policy 5/3 · Current state + last action ({policy.device}, {compute_ms:.0f} ms) · {trained} · "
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
