"""Polymetis policy: reuse its feedback/feedforward, smooth only the reference."""

from typing import Dict

import torch
import torchcontrol as toco

from reference import JointReference


class InterpolatedJointImpedanceControl(toco.PolicyModule):
    __constants__ = ['adaptive']

    def __init__(self, robot_interface, enabled, time_constant_s, Kq=None, Kqd=None, adaptive=True,
                 max_tracking_error_rad=0.0, tracking_enabled=True, Kx=None, Kxd=None):
        super().__init__()
        q = robot_interface.get_joint_positions()
        kp = robot_interface.Kq_default if Kq is None else Kq
        kd = robot_interface.Kqd_default if Kqd is None else Kqd
        if adaptive:
            original = toco.policies.HybridJointImpedanceControl(
                joint_pos_current=q, Kq=kp, Kqd=kd,
                Kx=robot_interface.Kx_default if Kx is None else Kx,
                Kxd=robot_interface.Kxd_default if Kxd is None else Kxd,
                robot_model=robot_interface.robot_model, ignore_gravity=robot_interface.use_grav_comp)
        else:
            original = toco.policies.JointImpedanceControl(
                joint_pos_current=q, Kp=kp, Kd=kd,
                robot_model=robot_interface.robot_model, ignore_gravity=robot_interface.use_grav_comp)
        self.adaptive = adaptive
        self.robot_model = original.robot_model
        self.invdyn = original.invdyn
        self.joint_pd = original.joint_pd
        self.joint_pos_desired = original.joint_pos_desired
        self.smoothing_enabled = torch.nn.Parameter(torch.tensor([float(enabled)]), requires_grad=False)
        self.tracking_error_enabled = torch.nn.Parameter(torch.tensor([float(tracking_enabled)]), requires_grad=False)
        self._tracking_error_was_enabled = bool(tracking_enabled)
        self.reference = JointReference(q, float(robot_interface.hz), time_constant_s, max_tracking_error_rad)

    def forward(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q = state_dict['joint_positions']
        qd = state_dict['joint_velocities']
        tracking_enabled = bool(self.tracking_error_enabled[0] > 0.5)
        if tracking_enabled != self._tracking_error_was_enabled:
            self.reference.reset(q)
            self._tracking_error_was_enabled = tracking_enabled
        desired, desired_velocity = self.reference(self.joint_pos_desired,
            bool(self.smoothing_enabled[0] > 0.5), q, tracking_enabled)
        if self.adaptive:
            feedback = self.joint_pd(q, qd, desired, desired_velocity, self.robot_model.compute_jacobian(q))
        else:
            feedback = self.joint_pd(q, qd, desired, desired_velocity)
        feedforward = self.invdyn(q, qd, torch.zeros_like(q))
        return {'joint_torques': feedback + feedforward}
