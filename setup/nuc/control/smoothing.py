"""Private server mixin; changing mode never starts or recovers a controller."""

import math
import json
from pathlib import Path
import threading
import time


def smoothed_robot_class(base_class, torch, enabled=True, time_constant_s=0.02, log_path=None,
                         max_tracking_error_rad=0.0):
    if type(enabled) is not bool:
        raise ValueError('Interpolation mode must be a boolean')
    if not math.isfinite(time_constant_s) or not 0.005 <= time_constant_s <= 0.2:
        raise ValueError('Smoothing time constant must be between 0.005 and 0.2 seconds')
    if not math.isfinite(max_tracking_error_rad) or not 0 <= max_tracking_error_rad <= 0.3:
        raise ValueError('Tracking error limit must be between 0 and 0.3 radians')

    class SmoothedFrankaRobot(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._smoothing_enabled = enabled
            self._smoothing_active = False
            self._last_arm_input = 0.0
            self._tracking_error_enabled = max_tracking_error_rad > 0
            self._smoothing_guard = threading.RLock()
            self._smoothing_log_lock = threading.Lock()

        def _record_smoothing(self, event, **fields):
            dispatcher = getattr(self, '_joint_dispatcher', None)
            if dispatcher is not None:
                dispatcher._record(event, **fields)
            elif log_path is not None:
                try:
                    # In legacy-thread mode this records mode changes only;
                    # it does not serialize, queue or reshape arm commands.
                    with self._smoothing_log_lock, Path(log_path).open('a') as log:
                        log.write(json.dumps(dict(event=event, time_ns=time.time_ns(),
                            monotonic_ns=time.monotonic_ns(), **fields))+'\n')
                except OSError as exc:
                    print('[ARM CONTROL LOG FAILED] {}'.format(exc), flush=True)

        def _attach_interpolator(self):
            interface = self._robot

            def start(Kq=None, Kqd=None, adaptive=True, Kx=None, Kxd=None, **kwargs):
                from interpolated_policy import InterpolatedJointImpedanceControl
                self._smoothing_active = False
                policy = InterpolatedJointImpedanceControl(
                    interface, self._smoothing_enabled, time_constant_s, Kq, Kqd, adaptive,
                    max_tracking_error_rad, self._tracking_error_enabled, Kx, Kxd)
                result = interface.send_torch_policy(policy, blocking=False, **kwargs)
                self._smoothing_active = True
                self._record_smoothing('interpolated_controller_started',
                    enabled=self._smoothing_enabled, time_constant_s=time_constant_s,
                    hz=float(interface.hz), adaptive=adaptive,
                    tracking_error_enabled=self._tracking_error_enabled,
                    max_tracking_error_rad=max_tracking_error_rad,
                    gains={name:getattr(interface,name).tolist() for name in
                           ('Kq_default','Kqd_default','Kx_default','Kxd_default')})
                return result

            # This instance belongs only to this private RPC server process.
            interface.start_joint_impedance = start
            # DROID policy rollout may select the Cartesian hybrid controller.
            # It has the same joint reference; preserve its original gains.
            def start_cartesian(Kx=None, Kxd=None, **kwargs):
                return start(Kx=Kx, Kxd=Kxd, **kwargs)
            interface.start_cartesian_impedance = start_cartesian

        def launch_robot(self):
            self._smoothing_active = False
            result = super().launch_robot()
            self._attach_interpolator()
            return result

        def update_joints(self, command, velocity=False, blocking=False, cartesian_noise=None):
            self._last_arm_input = time.monotonic()
            return super().update_joints(command, velocity, blocking, cartesian_noise)

        def update_teleop_pose(self, action):
            self._last_arm_input = time.monotonic()
            return super().update_teleop_pose(action)

        def get_joint_smoothing_status(self):
            interface = getattr(self, '_robot', None)
            running = interface is not None and bool(interface.is_running_policy())
            quiet = time.monotonic() - self._last_arm_input >= 0.3
            return dict(available=True, enabled=self._smoothing_enabled,
                        serialization_enabled=bool(getattr(self, '_serialization_enabled', False)),
                        serialization_available=callable(getattr(self, '_set_serialization_mode', None)),
                        controller_ready=bool(running and self._smoothing_active),
                        tracking_error_enabled=self._tracking_error_enabled,
                        max_tracking_error_rad=max_tracking_error_rad,
                        quiet=quiet, time_constant_s=time_constant_s,
                        nominal_delay_s=3.0 * time_constant_s,
                        controller_hz=float(interface.hz) if interface is not None else None)

        def set_joint_tracking_error_limit(self, mode):
            if type(mode) is not bool:
                raise ValueError('Tracking error mode must be a boolean')
            if mode and max_tracking_error_rad == 0:
                raise RuntimeError('Tracking error limit is disabled in server arguments.')
            dispatcher = getattr(self, '_joint_dispatcher', None)
            guard = dispatcher.exclusive() if dispatcher is not None else self._smoothing_guard
            with guard:
                if getattr(self, '_collection_home_active', False):
                    raise RuntimeError('Wait until HOME has completed.')
                if not self.get_joint_smoothing_status()['controller_ready']:
                    raise RuntimeError('Arm controller is not running. No controller will be started.')
                if time.monotonic()-self._last_arm_input < 0.3:
                    raise RuntimeError('Turn following OFF and wait for joint commands to stop.')
                velocity = self._robot.get_joint_velocities()
                if not bool(torch.isfinite(velocity).all()) or float(torch.max(torch.abs(velocity))) > 0.03:
                    raise RuntimeError('Wait until the robot is stationary before switching tracking error limiting.')
                q = self._robot.get_joint_positions()
                if not bool(torch.isfinite(q).all()):
                    raise RuntimeError('Invalid measured joint positions.')
                # Discard the old requested goal at a mode change; the policy
                # also reanchors filter memory at measured q on the next tick.
                index = self._robot.update_current_policy({
                    'joint_pos_desired': q,
                    'tracking_error_enabled': torch.tensor([float(mode)])})
                self._tracking_error_enabled = mode
                self._record_smoothing('tracking_error_changed', enabled=mode,
                    max_tracking_error_rad=max_tracking_error_rad, apply_index=index)
            return self.get_joint_smoothing_status()

        def set_joint_smoothing(self, mode):
            if type(mode) is not bool:
                raise ValueError('Interpolation mode must be a boolean')
            status = self.get_joint_smoothing_status()
            if not status['controller_ready']:
                raise RuntimeError('Smoothing controller is not running. No controller will be started.')
            dispatcher = getattr(self, '_joint_dispatcher', None)
            guard = dispatcher.exclusive() if dispatcher is not None else self._smoothing_guard
            with guard:
                if time.monotonic() - self._last_arm_input < 0.3:
                    raise RuntimeError('Turn following OFF and wait for joint commands to stop.')
                velocity = self._robot.get_joint_velocities()
                if not bool(torch.isfinite(velocity).all()) or float(torch.max(torch.abs(velocity))) > 0.03:
                    raise RuntimeError('Wait until the robot is stationary before switching interpolation.')
                index = self._robot.update_current_policy({'smoothing_enabled': torch.tensor([float(mode)])})
                self._smoothing_enabled = mode
                self._record_smoothing('smoothing_changed', enabled=mode,
                    time_constant_s=time_constant_s, apply_index=index)
            return self.get_joint_smoothing_status()

        def set_joint_serialization(self, mode):
            if type(mode) is not bool:
                raise ValueError('Serialization mode must be a boolean')
            if not callable(getattr(self, '_set_serialization_mode', None)):
                raise RuntimeError('This server does not support runtime serialization changes.')
            with self._smoothing_guard:
                status = self.get_joint_smoothing_status()
                if not status['controller_ready']:
                    raise RuntimeError('Arm controller is not running. No controller will be started.')
                if time.monotonic() - self._last_arm_input < 0.3:
                    raise RuntimeError('Turn following OFF and wait for joint commands to stop.')
                velocity = self._robot.get_joint_velocities()
                if not bool(torch.isfinite(velocity).all()) or float(torch.max(torch.abs(velocity))) > 0.03:
                    raise RuntimeError('Wait until the robot is stationary before switching serialization.')
                self._set_serialization_mode(mode)
                self._record_smoothing('serialization_changed', enabled=mode)
            return self.get_joint_smoothing_status()

    return SmoothedFrankaRobot
