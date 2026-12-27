"""Runs the policy once per control step and publishes its residual.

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
from observation import (ACTION_FIELDS, ACTION_TOPIC, OBSERVATION_TOPIC, STATE_SIZE, StateHistory, largest_step,
                         pack, unpack)
from policy import ExplorationNoise, Policy, choose_device, live_file
from vision import IMAGE_SIZE, grey_image

IMAGE_TOPIC = "/droid_ros/camera/wrist_left/image_raw/compressed"
MAX_IMAGE_AGE_S = 0.3


class PolicyNode(Node):
    def __init__(self, config, policy, log_file, experience=None):
        super().__init__("teleassist_policy")
        max_step = largest_step(config)
        self.policy = policy
        self.noise = ExplorationNoise(config["policy"]["noise_mm"], max_step)
        self.history = StateHistory(FrankaArm())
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
        if observation["step"][0] <= self.previous_step:    # A new following session
            self.history.reset()
            self.noise.reset()
        self.previous_step = observation["step"][0]
        state = self.history.add(observation)
        image_age = start - self.image_time
        if image_age > MAX_IMAGE_AGE_S:
            self.log(start, observation, image_age_ms=None)
            return

        self.policy.reload()    # Before every decision, also in the middle of an episode
        output, feature = self.policy(grey_image(self.jpeg), state)
        noise = self.noise.step()
        self.action_pub.publish(Float64MultiArray(data=pack(
            ACTION_FIELDS, residual=output[:6], gripper=output[6], noise=noise)))
        self.log(start, observation, image_age_ms=image_age * 1000,
                 compute_ms=(time.monotonic() - start) * 1000,
                 updates=self.policy.updates, weights_age_ms=self.policy.weights_age_ms(), output=output.tolist(), noise=noise.tolist())

        # After the answer, so that writing does not delay the residual.
        if self.experience is not None:
            seen = {name: observation[name] for name in ROW.names if name in observation}
            self.experience.add(self.jpeg, **seen, feature=feature, state=state)

    def log(self, start, observation, **values):
        record = {"t": start, "step": int(observation["step"][0]), **values}
        self.log_file.write(json.dumps(record) + "\n")


def measure_compute_ms(policy):
    """The first calls are slow, so run some before teleop and time the last ones."""
    grey, state = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8), np.zeros(STATE_SIZE, np.float32)
    times = []
    for _ in range(30):
        start = time.monotonic()
        policy(grey, state)
        times.append((time.monotonic() - start) * 1000)
    return max(times[10:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    notice = args.session / "notice.txt"

    notice.write_text("policy를 불러오는 중입니다. 아직 시작하지 마세요.")
    policy = Policy(choose_device(), config, live_file(args.session) if config["mode"] == "learn" else None)
    policy.reload()
    compute_ms = measure_compute_ms(policy)
    if compute_ms > 1000 / config["control_hz"] / 2:
        raise RuntimeError(f"policy 계산이 {compute_ms:.0f} ms로 너무 느립니다 ({policy.device})")

    rclpy.init(args=[])
    with (args.session / "policy.jsonl").open("w") as log_file:
        experience = ExperienceWriter(args.session) if config["mode"] == "learn" else None
        node = PolicyNode(config, policy, log_file, experience)
        trained = f"학습 {policy.updates}회" if policy.updates else "학습 전이라 출력 0"
        noise_mm = config["policy"]["noise_mm"]
        notice.write_text(f"policy 준비 완료 ({policy.device}, {compute_ms:.0f} ms) · {trained} · "
                          + (f"노이즈 {noise_mm:g} mm, 로봇이 스스로 흔들림" if noise_mm else "노이즈 없음"))
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
