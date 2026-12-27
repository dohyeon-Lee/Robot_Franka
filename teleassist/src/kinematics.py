"""Franka forward kinematics and Jacobian, read from DROID's own arm model."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

GRIPPER_LENGTH_M = 0.15    # Flange to the middle of the Robotiq 2F-85 pads (model value, 0.142 to 0.155)
MODEL = Path(__file__).resolve().parents[2] / "droid/droid/robot_ik/franka/fr3.xml"


class FrankaArm:
    """Every joint rotates about the z axis of its own link."""

    def __init__(self, model_path=MODEL):
        bodies = {body.get("name"): body for body in ET.parse(model_path).iter("body")}
        links = [bodies[f"panda_link{i}"] for i in range(1, 8)]
        self._link_transforms = [_body_transform(link) for link in links]
        self._flange_transform = _body_transform(bodies["panda_link8"])
        limits = np.array([_numbers(link.find("joint").get("range")) for link in links])
        self.lower, self.upper = limits.T

    def joint_frames(self, q):
        """Base-frame pose of each joint, followed by the flange pose."""
        frames, pose = [], np.eye(4)
        for fixed, angle in zip(self._link_transforms, q):
            pose = pose @ fixed @ _rotate_z(angle)
            frames.append(pose)
        return frames, pose @ self._flange_transform

    def hand(self, q):
        """Position between the finger pads and the hand's rotation matrix, in the base frame."""
        _, flange = self.joint_frames(q)
        return flange[:3, 3] + GRIPPER_LENGTH_M * flange[:3, 2], flange[:3, :3]

    def jacobian(self, q, point):
        """6x7 Jacobian of `point` (base frame, metres): linear rows, then angular."""
        frames, _ = self.joint_frames(q)
        axes = np.array([frame[:3, 2] for frame in frames])
        origins = np.array([frame[:3, 3] for frame in frames])
        return np.vstack([np.cross(axes, point - origins).T, axes.T])


def _numbers(text):
    return np.array([float(value) for value in text.split()])


def _body_transform(body):
    transform = np.eye(4)
    transform[:3, 3] = _numbers(body.get("pos"))
    w, x, y, z = _numbers(body.get("quat", "1 0 0 0"))
    transform[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    return transform


def _rotate_z(angle):
    transform = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    transform[:2, :2] = [[c, -s], [s, c]]
    return transform
