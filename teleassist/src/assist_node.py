"""ROS node between GELLO and the robot: forwards q_gello + b and logs every signal.

GELLO messages are forwarded as soon as they arrive. The residual is applied on a
separate fixed-rate timer, so a slow or missing policy never delays the human.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray
import yaml

import paths  # noqa: F401
from joint_transport import joint_qos
from kinematics import FrankaArm
from observation import OBSERVATION_TOPIC, pack
from residual import ResidualOffset

GELLO_TOPIC = "/gello/joint_command"          # 7 joints + gripper, from the human
COMMAND_TOPIC = "/teleassist/joint_command"   # 7 joints + gripper, to the robot
RESIDUAL_TOPIC = "/teleassist/residual"       # dx, dy, dz in metres, from the policy
MAX_STATE_AGE_S = 0.5


class AssistNode(Node):
    def __init__(self, config, joint_profile, log_file):
        super().__init__("teleassist")
        self.arm = FrankaArm()
        self.offset = ResidualOffset(
            self.arm,
            max_step_m=config["residual"]["max_step_mm"] / 1000,
            max_offset_m=config["residual"]["max_offset_mm"] / 1000,
        )
        self.log_file = log_file
        self.following = False
        self.gello = None             # Latest human command (8)
        self.previous_gello = None    # Human command at the previous control step
        self.joints = None            # Latest measured joints + gripper (8)
        self.ee_pose = None           # Latest measured x, y, z, rx, ry, rz
        self.state_time = -np.inf
        self.residual = np.zeros(3)
        self.residual_received = False
        self.step = 0                 # Control steps since following started

        qos = joint_qos(joint_profile)
        self.command_pub = self.create_publisher(Float64MultiArray, COMMAND_TOPIC, qos)
        self.observation_pub = self.create_publisher(Float64MultiArray, OBSERVATION_TOPIC, 1)
        self.create_subscription(Float64MultiArray, GELLO_TOPIC, self.on_gello, qos)
        self.create_subscription(Float64MultiArray, RESIDUAL_TOPIC, self.on_residual, 1)
        self.create_subscription(Float64MultiArray, "/droid_ros/joint_positions", self.on_joints, 10)
        self.create_subscription(Float64MultiArray, "/droid_ros/cartesian_position", self.on_ee_pose, 10)
        self.create_subscription(Float64MultiArray, "/droid_ros/applied_action", self.on_applied, 10)
        self.create_subscription(Bool, "/droid_ros/action_enabled", self.on_following, 10)
        self.create_timer(1.0 / config["control_hz"], self.control_step)

    # --- Inputs ---

    def on_gello(self, msg):
        gello = np.array(msg.data)
        if gello.shape != (8,) or not np.isfinite(gello).all():
            self.get_logger().error("Ignored an invalid GELLO command")
            return
        self.gello = gello
        command = self.command()
        self.command_pub.publish(Float64MultiArray(data=command.tolist()))
        self.log("command", human=gello, command=command)

    def command(self):
        return np.append(self.offset.command(self.gello[:7]), self.gello[7])

    def on_residual(self, msg):
        if not self.following:
            return
        residual = np.array(msg.data)
        if residual.shape == (3,) and np.isfinite(residual).all():
            self.residual = residual
            self.residual_received = True

    def on_joints(self, msg):
        self.joints = np.array(msg.data)

    def on_ee_pose(self, msg):
        # Published right after the joints of the same observation.
        self.ee_pose = np.array(msg.data)[:6]
        self.state_time = time.monotonic()
        if self.joints is not None:
            self.log("state", joints=self.joints, ee_pose=self.ee_pose)

    def on_applied(self, msg):
        self.log("applied", action=np.array(msg.data))

    def on_following(self, msg):
        # A request belongs only to the active following session. Otherwise an
        # OFF-time request can survive until the first timer tick after ON.
        if msg.data != self.following:
            self.residual = np.zeros(3)
        self.following = msg.data
        if not self.following:
            self.offset.reset()
            self.previous_gello = None

    # --- Fixed-rate residual ---

    def control_step(self):
        requested, self.residual = self.residual, np.zeros(3)   # Use each residual once.
        received, self.residual_received = self.residual_received, False
        state_is_fresh = time.monotonic() - self.state_time <= MAX_STATE_AGE_S
        if not self.following or self.gello is None or not state_is_fresh:
            self.previous_gello = None
            self.step = 0
            return

        jacobian = self.arm.jacobian(self.joints[:7], self.ee_pose[:3])
        applied = self.offset.step(requested, jacobian)
        human_motion = np.zeros(3)
        if self.previous_gello is not None:
            human_motion = jacobian[:3] @ (self.gello[:7] - self.previous_gello[:7])
            self.log("step", step=np.array(self.step), human_motion=human_motion, gripper=self.gello[7:],
                     residual_received=np.array(received), residual_requested=requested,
                     residual=applied, b=self.offset.b, offset=self.offset.displacement)
        self.previous_gello = self.gello

        # The policy answers this with the residual for the next control step.
        self.observation_pub.publish(Float64MultiArray(data=pack(
            step=self.step, joints=self.joints, command=self.command(), ee_pose=self.ee_pose,
            offset=self.offset.displacement, human_motion=human_motion, residual=applied)))
        self.step += 1

    def log(self, kind, **values):
        record = {"kind": kind, "t": time.monotonic()}
        record.update({name: value.tolist() for name, value in values.items()})
        self.log_file.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--joint-profile", required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    rclpy.init(args=[])
    with args.log.open("w") as log_file:
        node = AssistNode(yaml.safe_load(args.config.read_text()), args.joint_profile, log_file)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
