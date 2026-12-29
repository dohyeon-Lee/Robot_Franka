"""ROS node between GELLO and the robot: adds the accumulated residual and logs every signal.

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
from gripper import Gripper
from kinematics import FrankaArm
from observation import (ACTION_FIELDS, ACTION_TOPIC, FIELDS, HUMAN, JOINT_ACTION, JOINT_FIELDS,
                         OBSERVATION_TOPIC, POLICY, action_space, largest_step, motion_scale, pack, unpack)
from residual import HandOffset, JointOffset, TranslationOffset, rotation_vector

GELLO_TOPIC = "/gello/joint_command"          # 7 joints + gripper, from the human
COMMAND_TOPIC = "/teleassist/joint_command"   # 7 joints + gripper, to the robot
MAX_STATE_AGE_S = 0.5
MAX_COMMAND_GAP_S = 0.1                       # After a pause of GELLO the residual does not catch up at once



class AssistNode(Node):
    def __init__(self, config, joint_profile, log_file):
        super().__init__("teleassist")
        self.arm = FrankaArm()
        workspace = config["residual"].get("workspace_m")
        space = action_space(config) if config.get("mode", "learn") in ("learn", "policy") else "eef"
        self.joint_mode = space == "joint"
        self.action_fields = JOINT_ACTION if self.joint_mode else ACTION_FIELDS
        bounds = None if workspace is None else [workspace[axis] for axis in "xyz"]
        if self.joint_mode:
            self.allow_joint_noise = config.get("mode") == "learn" and config["policy"].get("joint_noise_deg", 0) > 0
            self.offset = JointOffset(self.arm, motion_scale(config)[0], bounds)
        else:
            max_step = largest_step(config)
            cls = TranslationOffset if space == "xyz" else HandOffset
            self.offset = cls(self.arm, max_step[0], max_step[3], bounds)
        self.gripper = Gripper()
        self.log_file = log_file
        self.following = False
        self.gello = None             # Latest human command (8)
        self.gello_time = -np.inf
        self.sent = None              # Latest command to the robot (8)
        self.previous = None          # GELLO and commanded hand pose at the previous control step
        self.joints = None            # Latest measured joints + gripper (8)
        self.ee_pose = None           # Latest measured x, y, z, rx, ry, rz
        self.state_time = -np.inf
        self.action = np.zeros(sum(self.action_fields.values()))  # Latest answer of the policy, used once
        self.action_received = False
        self.pull = False             # Trigger pulled since the previous control step
        self.changed_by = 0
        self.step = 0                 # Control steps since following started

        qos = joint_qos(joint_profile)
        self.command_pub = self.create_publisher(Float64MultiArray, COMMAND_TOPIC, qos)
        self.observation_pub = self.create_publisher(Float64MultiArray, OBSERVATION_TOPIC, 1)
        self.create_subscription(Float64MultiArray, GELLO_TOPIC, self.on_gello, qos)
        self.create_subscription(Float64MultiArray, ACTION_TOPIC, self.on_action, 1)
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
        now = time.monotonic()
        seconds = min(now - self.gello_time, MAX_COMMAND_GAP_S)
        self.gello, self.gello_time = gello, now
        if self.gripper.pulled(gello[7]) and self.following:
            self.pull = True
            if self.gripper.human_toggle():
                self.changed_by = HUMAN
        self.sent = np.append(self.offset.command(gello[:7], seconds), float(self.gripper.closed))
        self.command_pub.publish(Float64MultiArray(data=self.sent.tolist()))
        self.log("command", human=gello, command=self.sent)

    def on_action(self, msg):
        action = np.array(msg.data)
        if self.following and action.shape == self.action.shape and np.isfinite(action).all():
            self.action, self.action_received = action, True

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
        # An answer belongs only to the active following session. Otherwise an
        # OFF-time answer can survive until the first timer tick after ON.
        if msg.data != self.following:
            self.action = np.zeros_like(self.action)
            self.action_received = False
        self.following = msg.data
        if not self.following:
            self.offset.reset()
            self.gripper.reset()
            self.previous = None

    # --- Fixed-rate residual ---

    def control_step(self):
        action, self.action = unpack(self.action, self.action_fields), np.zeros_like(self.action)    # Use each answer once
        received, self.action_received = self.action_received, False
        pull, self.pull = self.pull, False
        changed_by, self.changed_by = self.changed_by, 0
        state_is_fresh = time.monotonic() - self.state_time <= MAX_STATE_AGE_S
        if not self.following or self.sent is None or not state_is_fresh:
            self.previous = None
            self.step = 0
            return

        requested = action["residual"] + action["noise"]
        q = self.gello[:7]
        if self.joint_mode:
            # Exploration and learned commands are mutually exclusive, including during return.
            exploring = bool(action["noise"].any())
            if exploring and (not self.allow_joint_noise or action["residual"].any() or action["gripper"].any()):
                requested = np.zeros(7)
                action["gripper"].fill(0)
                exploring = False
            before = self.offset.bounded(q, self.offset.delta)
            pose = self.arm.hand(before)
            requested_pose = self.arm.hand(before + requested)
            joint_request = requested
            joint_residual = self.offset.step(requested, q)
            desired = self.offset.bounded(q, self.offset.delta)
            last_q, last_desired = self.previous_joints if self.previous is not None else (q, desired)
            joint_values = dict(joint_human=q - last_q, joint_total=desired - last_desired,
                                joint_residual=joint_residual,
                                joint_noise=joint_residual if exploring else np.zeros(7),
                                joint_offset=self.offset.delta, sent_offset=self.offset.b)
            self.previous_joints = q, desired
            # Keep Cartesian diagnostics comparable across modes.
            requested = motion(pose, requested_pose, pose[1])
            residual = motion(pose, self.arm.hand(desired), pose[1])
            noise = residual if exploring else np.zeros(6)
        else:
            residual = self.offset.step(requested, q)
            noise = action["noise"] * applied_share(residual, requested)
        if self.gripper.policy_step(action["gripper"][0]) and not changed_by:
            changed_by = POLICY

        # All motions are measured from the hand pose that was commanded at the previous step.
        gello_hand, target = self.arm.hand(self.gello[:7]), self.offset.target(self.gello[:7])
        previous_hand, previous_target = self.previous or (gello_hand, target)
        self.previous = gello_hand, target
        values = dict(
            target=np.append(target[0], rotation_vector(target[1])),
            offset=self.offset.position, turn=rotation_vector(self.offset.turn),
            human=motion(previous_hand, gello_hand, previous_target[1]), pull=np.array(float(pull)),
            residual=residual, noise=noise,
            total=motion(previous_target, target, previous_target[1]),
            closed=np.array(float(self.gripper.closed)), changed_by=np.array(changed_by))
        if self.joint_mode:
            values.update(joint_values, joint_requested=joint_request)
        self.log("step", step=np.array(self.step), residual_received=np.array(received),
                 residual_requested=requested, b=self.offset.b, **values)

        # The policy answers this with the residual for the next control step.
        self.observation_pub.publish(Float64MultiArray(data=pack(
            JOINT_FIELDS if self.joint_mode else FIELDS, step=self.step, joints=self.joints, **values)))
        self.step += 1

    def log(self, kind, **values):
        record = {"kind": kind, "t": time.monotonic()}
        record.update({name: value.tolist() for name, value in values.items()})
        self.log_file.write(json.dumps(record) + "\n")


def motion(before, after, frame):
    """Hand motion between two (position, rotation) poses, expressed in `frame`."""
    return np.concatenate([frame.T @ (after[0] - before[0]), frame.T @ rotation_vector(after[1] @ before[1].T)])


def applied_share(applied, requested):
    """How much of the requested translation and rotation was applied: 1 unless it was limited."""
    share = [min(1.0, np.linalg.norm(applied[part]) / max(np.linalg.norm(requested[part]), 1e-12))
             for part in (slice(0, 3), slice(3, 6))]
    return np.repeat(share, 3)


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
