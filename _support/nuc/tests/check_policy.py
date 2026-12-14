"""Run in the NUC Conda environment; no RobotInterface is instantiated."""

import io
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import torch
import torchcontrol as toco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interpolated_policy import InterpolatedJointImpedanceControl
from latest_joints import serialized_robot_class
from smoothing import smoothed_robot_class


class RobotModel(torch.nn.Module):
    @torch.jit.export
    def compute_jacobian(self, q: torch.Tensor) -> torch.Tensor:
        return q.unsqueeze(0).repeat(6, 1) * 0.001 + 0.01

    @torch.jit.export
    def inverse_dynamics(self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor) -> torch.Tensor:
        return q * 0.5 + qd * 0.3 + qdd


class Interface:
    def __init__(self):
        self.robot_model = RobotModel()
        self.Kq_default = torch.ones(7) * 100
        self.Kqd_default = torch.ones(7) * 10
        self.Kx_default = torch.ones(6) * 100
        self.Kxd_default = torch.ones(6) * 10
        self.use_grav_comp = True
        self.hz = 1000
        self.velocity = torch.zeros(7)
        self.policy = None
        self.running = True
        self.sent = []

    def get_joint_positions(self):
        return torch.zeros(7)

    def get_joint_velocities(self):
        return self.velocity

    def is_running_policy(self):
        return self.running

    def update_desired_joint_positions(self, q):
        return self.update_current_policy({'joint_pos_desired': q})

    def update_current_policy(self, params):
        self.policy.update(params)
        return 123

    def send_torch_policy(self, policy, blocking):
        self.sent.append(policy)
        self.policy = torch.jit.script(policy)


class PolicyTests(unittest.TestCase):
    def test_tracking_limit_applies_at_servo_rate_and_mode_change_reanchors(self):
        policy=torch.jit.script(InterpolatedJointImpedanceControl(
            Interface(),True,0.02,max_tracking_error_rad=0.1))
        data=io.BytesIO();torch.jit.save(policy,data);data.seek(0);policy=torch.jit.load(data)
        state=dict(joint_positions=torch.zeros(7),joint_velocities=torch.zeros(7))
        policy.update({'joint_pos_desired':torch.ones(7)*2})
        with torch.no_grad():
            for _ in range(300):policy(state)
        self.assertLessEqual(float(policy.reference.position.abs().max()),0.100001)
        policy.update({'tracking_error_enabled':torch.zeros(1),'joint_pos_desired':torch.zeros(7)})
        policy(state)
        self.assertTrue(torch.equal(policy.reference.position,torch.zeros(7,dtype=torch.float64)))

    def test_cartesian_hybrid_path_and_stationary_toggle_guards(self):
        class Base:
            def launch_robot(self):self._robot=Interface()
        robot=smoothed_robot_class(Base,torch,max_tracking_error_rad=0.1)()
        robot.launch_robot();robot._robot.start_cartesian_impedance()
        self.assertTrue(robot.get_joint_smoothing_status()['tracking_error_enabled'])
        robot._last_arm_input=time.monotonic()
        with self.assertRaisesRegex(RuntimeError,'following OFF'):robot.set_joint_tracking_error_limit(False)
        robot._last_arm_input=0;robot._robot.velocity=torch.ones(7)*0.1
        with self.assertRaisesRegex(RuntimeError,'stationary'):robot.set_joint_tracking_error_limit(False)
        robot._robot.velocity.zero_()
        self.assertFalse(robot.set_joint_tracking_error_limit(False)['tracking_error_enabled'])
        self.assertTrue(robot.set_joint_tracking_error_limit(True)['tracking_error_enabled'])
        self.assertEqual(len(robot._robot.sent),1)
        robot._collection_home_active=True
        with self.assertRaisesRegex(RuntimeError,'HOME'):robot.set_joint_tracking_error_limit(False)

    def test_interpolation_only_reuses_legacy_update_without_dispatcher(self):
        class Base:
            def __init__(self):
                self.calls = []

            def launch_robot(self):
                self._robot = Interface()

            def update_joints(self, *args):
                self.calls.append(args)
                return 'legacy-result'

        robot = smoothed_robot_class(Base, torch)()
        robot.launch_robot()
        self.assertFalse(hasattr(robot, '_joint_dispatcher'))
        self.assertFalse(robot.get_joint_smoothing_status()['serialization_enabled'])
        self.assertEqual(robot.update_joints([0.1]*7), 'legacy-result')
        self.assertEqual(robot.calls, [([0.1]*7,False,False,None)])
        robot._last_arm_input = 0
        robot._robot.start_joint_impedance()
        self.assertTrue(robot.get_joint_smoothing_status()['controller_ready'])
        self.assertFalse(robot.set_joint_smoothing(False)['enabled'])
        self.assertTrue(robot.set_joint_smoothing(True)['enabled'])
        self.assertFalse(hasattr(robot, '_joint_dispatcher'))

    def test_runtime_serialization_keeps_interpolation_mode_and_controller(self):
        class Base:
            def launch_robot(self):self._robot=Interface()
            def update_joints(self,*args):return 'legacy'
        robot=smoothed_robot_class(serialized_robot_class(Base,torch,None,enabled=False),torch)()
        robot.launch_robot();robot._robot.start_joint_impedance()
        self.addCleanup(lambda: robot._joint_dispatcher.close() if robot._joint_dispatcher else None)
        self.assertFalse(robot.get_joint_smoothing_status()['serialization_enabled'])
        self.assertTrue(robot.set_joint_serialization(True)['serialization_enabled'])
        self.assertTrue(robot.get_joint_smoothing_status()['enabled'])
        self.assertFalse(robot.set_joint_serialization(False)['serialization_enabled'])
        self.assertEqual(len(robot._robot.sent),1)
        self.assertTrue(robot.get_joint_smoothing_status()['enabled'])

    def test_off_torques_equal_original_and_gain_tensors_equal(self):
        interface = Interface()
        for adaptive in [True, False]:
            policy = InterpolatedJointImpedanceControl(interface, False, 0.02, adaptive=adaptive)
            if adaptive:
                original = toco.policies.HybridJointImpedanceControl(
                    interface.get_joint_positions(), interface.Kq_default, interface.Kqd_default,
                    interface.Kx_default, interface.Kxd_default, interface.robot_model)
            else:
                original = toco.policies.JointImpedanceControl(
                    interface.get_joint_positions(), interface.Kq_default, interface.Kqd_default, interface.robot_model)
            for key, tensor in original.joint_pd.state_dict().items():
                self.assertTrue(torch.equal(tensor, policy.joint_pd.state_dict()[key]))
            scripted = torch.jit.script(policy)
            for i in range(20):
                state = dict(joint_positions=torch.ones(7) * i * 0.01,
                             joint_velocities=torch.ones(7) * -0.02)
                goal = torch.ones(7) * (0.4 - i * 0.01)
                scripted.update({'joint_pos_desired': goal})
                original.update({'joint_pos_desired': goal})
                with torch.no_grad():
                    self.assertTrue(torch.equal(scripted(state)['joint_torques'], original(state)['joint_torques']))

    def test_torchscript_serialization_updates_do_not_reset_motion(self):
        scripted = torch.jit.script(InterpolatedJointImpedanceControl(Interface(), True, 0.02))
        data = io.BytesIO()
        torch.jit.save(scripted, data)
        data.seek(0)
        policy = torch.jit.load(data)
        state = dict(joint_positions=torch.zeros(7), joint_velocities=torch.zeros(7))
        policy.update({'joint_pos_desired': torch.ones(7) * 0.1})
        with torch.no_grad():
            for _ in range(50):
                policy(state)
            position = policy.reference.position.clone()
            policy.update({'joint_pos_desired': torch.ones(7) * 0.11})
            self.assertTrue(torch.equal(position, policy.reference.position))
            policy(state)
            self.assertGreater(float(policy.reference.position[0]), float(position[0]))
            policy.update({'smoothing_enabled': torch.tensor([0.0])})
            policy(state)
            self.assertTrue(torch.equal(policy.reference.position.float(), torch.ones(7) * 0.11))

    def test_switch_requires_quiet_stationary_running_controller(self):
        class Base:
            def launch_robot(self):
                self._robot = Interface()

        klass = smoothed_robot_class(serialized_robot_class(Base, torch, None), torch)
        robot = klass()
        robot.launch_robot()
        self.addCleanup(lambda: robot._joint_dispatcher.close() if robot._joint_dispatcher else None)
        with self.assertRaisesRegex(RuntimeError, 'not running'):
            robot.set_joint_smoothing(False)
        self.assertEqual(len(robot._robot.sent), 0)
        robot._robot.start_joint_impedance()
        robot._last_arm_input = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, 'following OFF'):
            robot.set_joint_smoothing(False)
        robot._last_arm_input = 0
        robot._robot.velocity = torch.ones(7) * 0.04
        with self.assertRaisesRegex(RuntimeError, 'stationary'):
            robot.set_joint_smoothing(False)
        robot._robot.velocity.zero_()
        self.assertFalse(robot.set_joint_smoothing(False)['enabled'])
        self.assertTrue(robot.set_joint_smoothing(True)['enabled'])
        self.assertEqual(len(robot._robot.sent), 1)


if __name__ == '__main__':
    unittest.main()
