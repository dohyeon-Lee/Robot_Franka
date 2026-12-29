"""Pushes the robot aside at unexpected moments while the human holds it over one spot.

The time until GELLO starts to move back is the delay of the robot and the reaction of the human
together, which is what learning.correction_steps needs (report.py computes it).

Pushes are horizontal, so the height does not change. Starts when following turns on and stops for
good when it turns off.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from observation import ACTION_FIELDS, ACTION_TOPIC, OBSERVATION_TOPIC, pack, unpack

PUSHES = 30
PUSH_STEPS, PUSH_STEP_MM = 4, 5.0    # 20 mm in 0.27 s; single small steps are lost in friction
FIRST_WAIT_STEPS = 75                # 5 s to find the spot
WAIT_STEPS = (30, 60)                # 2 to 4 s between pushes, so that nobody can expect them
MAX_OFFSET_MM = 40.0                 # The pushes together never take the robot further from GELLO


class Pushes:
    """Answers each observation with the residual of the next control step."""

    def __init__(self, seed=None):
        self.random = np.random.default_rng(seed)
        self.done = 0                # Pushes started
        self.wait, self.left = FIRST_WAIT_STEPS, 0
        self.move = np.zeros(3)      # One step in the base frame, metres

    @property
    def finished(self):
        return self.done == PUSHES and self.wait == 0 and self.left == 0

    def next(self, observation):
        if self.left == 0 and self.wait > 0:
            self.wait -= 1
            return np.zeros(6)
        if self.finished:
            return np.zeros(6)
        if self.left == 0:
            self.move = self.choose(observation["offset"])
            self.done, self.left = self.done + 1, PUSH_STEPS
        self.left -= 1
        if self.left == 0:
            self.wait = self.random.integers(WAIT_STEPS[0], WAIT_STEPS[1] + 1)
        hand = Rotation.from_rotvec(observation["target"][3:]).as_matrix()
        return np.append(hand.T @ self.move, np.zeros(3))

    def choose(self, offset):
        """A random horizontal direction that keeps the accumulated residual small."""
        while True:
            angle = self.random.uniform(0, 2 * np.pi)
            move = PUSH_STEP_MM / 1000 * np.array([np.cos(angle), np.sin(angle), 0.0])
            after = np.linalg.norm(offset + PUSH_STEPS * move)
            if after <= max(MAX_OFFSET_MM / 1000, np.linalg.norm(offset)):
                return move


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from std_msgs.msg import Bool, Float64MultiArray

    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    notice = parser.parse_args().session / "notice.txt"
    pushes = Pushes()
    started = stopped = False

    rclpy.init(args=[])
    node = rclpy.create_node("teleassist_delay")
    publisher = node.create_publisher(Float64MultiArray, ACTION_TOPIC, 1)

    def on_following(msg):
        nonlocal started, stopped
        if msg.data and not started:
            started = True
            notice.write_text("Hold the fingertips over one spot. When the robot is pushed away, bring it back at once.")
        elif not msg.data and started and not stopped:
            stopped = True
            if not pushes.finished:
                notice.write_text(f"Stopped after {pushes.done} of {PUSHES} pushes. Exit to see the report.")

    def on_observation(msg):
        if not started or stopped or pushes.finished:
            return
        residual = pushes.next(unpack(msg.data))
        if residual.any():
            publisher.publish(Float64MultiArray(data=pack(
                ACTION_FIELDS, residual=residual, gripper=0.0, noise=np.zeros(6))))
        if pushes.finished:
            notice.write_text("Measurement complete. Press RECORD to stop, then exit.")

    notice.write_text("Delay measurement ready. The robot will be pushed 2 cm sideways. Clear the workspace and press RECORD.")
    node.create_subscription(Bool, "/droid_ros/action_enabled", on_following, 10)
    node.create_subscription(Float64MultiArray, OBSERVATION_TOPIC, on_observation, 1)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
