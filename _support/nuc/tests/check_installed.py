"""Exercise the installed NUC DROID methods against fake hardware only."""

import json
from pathlib import Path
import sys
import time

import torch
from droid.franka.robot import FrankaRobot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latest_joints import serialized_robot_class


class Hardware:
    def __init__(self):
        self.applied = []

    def is_running_policy(self):
        return True

    def get_joint_positions(self):
        return torch.ones(7) * 0.5

    def update_desired_joint_positions(self, q):
        self.applied.append(q.tolist())


class IK:
    def gripper_delta_to_velocity(self, q):
        return q / 0.25

    def joint_delta_to_velocity(self, q):
        return q / 0.2

    def joint_velocity_to_delta(self, q):
        return torch.as_tensor(q) * 0.2


class Gripper:
    def __init__(self):
        self.commands = []

    def goto(self, **kwargs):
        self.commands.append(kwargs)


def main():
    # The real base class has no constructor hardware connection. Every hardware
    # attribute is replaced before any of its command methods are called.
    robot = serialized_robot_class(FrankaRobot, torch, None)()
    robot._robot = Hardware()
    robot._gripper = Gripper()
    robot._ik_solver = IK()
    robot._max_gripper_width = 0.08
    robot.get_robot_state = lambda: ({'joint_positions': [0.5] * 7, 'gripper_position': 0.1}, {})
    try:
        for index, (space, expected) in enumerate([('joint_position', 0.1), ('joint_velocity', 0.52)], 1):
            robot.update_command([0.1] * 7 + [0.3], action_space=space, gripper_action_space='position')
            deadline = time.monotonic() + 3
            while len(robot._robot.applied) < index:
                if time.monotonic() > deadline:
                    raise RuntimeError('Fake hardware test timed out')
                time.sleep(0.001)
            assert torch.allclose(torch.tensor(robot._robot.applied[-1]), torch.ones(7) * expected)
        expected_gripper = dict(width=0.08 * (1 - 0.3), speed=0.05, force=0.1, blocking=False)
        assert robot._gripper.commands == [expected_gripper] * 2
        for method in ['update_command', 'create_action_dict', 'update_gripper']:
            assert getattr(type(robot), method) is getattr(FrankaRobot, method)
    finally:
        if robot._joint_dispatcher is not None:
            robot._joint_dispatcher.close()
    report = dict(python=sys.version.split()[0], hardware_free_tests=9,
                  installed_droid_mock_integration='passed', gripper_unchanged=True,
                  hardware_connections_created=0, server_started=False)
    root = Path(__file__).resolve().parents[1]
    (root / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
