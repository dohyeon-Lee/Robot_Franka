"""Nonblocking HOME using DROID's existing hold and minimum-jerk trajectory.

No motion on import. Explicit advance calls drive the task; status reads do not.
"""
from contextlib import nullcontext
import math
import time


def collection_home_robot_class(base_class, torch, home_joint_tolerance_rad=0.06):
    if not math.isfinite(home_joint_tolerance_rad) or not 0 < home_joint_tolerance_rad <= 0.06:
        raise ValueError('HOME arrival tolerance must be in (0, 0.06] radians')
    class CollectionHomeRobot(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._collection_home_active = False
            self._collection_home = dict(id=0, phase='idle', error='')

        def update_joints(self, *args, **kwargs):
            if self._collection_home_active:
                raise RuntimeError('HOME is active; following commands are disabled.')
            return super().update_joints(*args, **kwargs)

        def update_teleop_pose(self, *args, **kwargs):
            if self._collection_home_active:
                raise RuntimeError('HOME is active; following commands are disabled.')
            return super().update_teleop_pose(*args, **kwargs)

        def _home_state(self):
            state = self._robot.get_robot_state()
            if getattr(state, 'error_code', 0):
                raise RuntimeError('Robot reports a hardware error; HOME aborted.')
            q, qd = list(state.joint_positions), list(state.joint_velocities)
            if len(q) != 7 or len(qd) != 7 or not all(math.isfinite(x) for x in q+qd):
                raise RuntimeError('Invalid robot state during HOME.')
            stamp = (state.timestamp.seconds, state.timestamp.nanos)
            if stamp != getattr(self, '_home_stamp', None):
                self._home_stamp, self._home_stamp_time = stamp, time.monotonic()
            elif time.monotonic()-self._home_stamp_time > 1:
                raise RuntimeError('Robot hardware state became stale during HOME.')
            return q, qd

        def get_collection_home_status(self):
            return dict(self._collection_home)

        def begin_collection_home(self, target):
            if self._collection_home_active:
                raise RuntimeError('Another HOME is already active.')
            target = list(target)
            if len(target) != 7 or not all(math.isfinite(x) for x in target):
                raise ValueError('HOME requires seven finite joint angles.')
            if not self._robot.is_running_policy():
                raise RuntimeError('Arm controller is not running; HOME will not recover it.')
            dispatcher = getattr(self, '_joint_dispatcher', None)
            with dispatcher.exclusive() if dispatcher is not None else nullcontext():
                q, _ = self._home_state()
                self._collection_home = dict(id=self._collection_home['id']+1, phase='holding', error='', target=target)
                self._collection_home_active = True
                self._home_hold = q
                self._home_stable = None
                self._home_deadline = time.monotonic()+5
                try:
                    self._robot.update_desired_joint_positions(torch.tensor(q, dtype=torch.float32))
                except Exception as exc:
                    self._collection_home_active = False
                    self._collection_home.update(phase='error',error=str(exc))
                    raise
            return self.get_collection_home_status()

        def advance_collection_home(self, task_id):
            if task_id != self._collection_home['id']:
                raise ValueError('HOME task id does not match.')
            if not self._collection_home_active:
                return self.get_collection_home_status()
            try:
                now = time.monotonic()
                q, qd = self._home_state()
                phase = self._collection_home['phase']
                reference = self._home_hold if phase == 'holding' else self._collection_home['target']
                error = max(abs(a-b) for a,b in zip(q, reference))
                speed = max(abs(v) for v in qd)
                # The initial measured-pose hold keeps its original bound;
                # only HOME arrival allows the restored gains' static offset.
                tolerance = 0.04 if phase == 'holding' else home_joint_tolerance_rad
                self._collection_home.update(stage=phase,joint_error_rad=error,
                    arrival_limit_rad=tolerance,max_joint_speed_rad_s=speed)
                if now > self._home_deadline:
                    raise RuntimeError('HOME did not reach and settle before its deadline: '
                        'stage=%s, joint error=%.5f rad (limit %.5f), speed=%.5f rad/s (limit 0.02000).' %
                        (phase,error,tolerance,speed))
                if phase == 'moving':
                    if not self._robot.is_running_policy():
                        if error > home_joint_tolerance_rad:
                            raise RuntimeError('HOME trajectory stopped before reaching its target.')
                        self._start_impedance()
                        self._collection_home['phase'] = 'settling'
                        self._home_stable = None
                        self._home_deadline = now+5
                else:
                    if not self._robot.is_running_policy():
                        raise RuntimeError('Holding controller stopped during HOME.')
                    good = (error <= tolerance and speed <= 0.02)
                    self._home_stable = (self._home_stable if self._home_stable is not None else now) if good else None
                    if self._home_stable is not None and now-self._home_stable >= 0.3:
                        if phase == 'holding':
                            target_tensor = torch.tensor(self._collection_home['target'], dtype=torch.float32)
                            duration = self.adaptive_time_to_go(target_tensor)
                            self._robot.terminate_current_policy(return_log=False)
                            self._robot.move_to_joint_positions(target_tensor, time_to_go=duration, blocking=False)
                            self._collection_home['phase'] = 'moving'
                            self._home_deadline = time.monotonic()+duration+3
                        else:
                            self._collection_home['phase'] = 'complete'
                            self._collection_home_active = False
            except Exception as exc:
                if self._collection_home['phase'] == 'moving' and self._robot.is_running_policy():
                    self._robot.terminate_current_policy(return_log=False)
                self._collection_home.update(phase='error', error=str(exc))
                self._collection_home_active = False
            return self.get_collection_home_status()

        def cancel_collection_home(self, task_id):
            if task_id != self._collection_home['id']:
                raise ValueError('HOME task id does not match.')
            if self._collection_home_active:
                try:
                    if self._collection_home['phase'] == 'moving' and self._robot.is_running_policy():
                        self._robot.terminate_current_policy(return_log=False)
                        self._home_state()
                        self._start_impedance()
                    self._collection_home['phase'] = 'cancelled'
                except Exception as exc:
                    self._collection_home.update(phase='error',error=str(exc))
                    raise
                finally:
                    self._collection_home_active = False
            return self.get_collection_home_status()

    return CollectionHomeRobot
