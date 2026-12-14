"""Opt-in NUC command serialization; no interpolation or controller gain changes."""

import json
import threading
import time
from contextlib import contextmanager


class LatestJointCommands:
    """One in-flight update and one replaceable pending target per robot."""

    def __init__(self, ensure_controller, apply, log_path=None):
        self._ensure_controller = ensure_controller
        self._apply = apply
        self._condition = threading.Condition()
        self._gate = threading.RLock()
        self._pending = None
        self._sequence = 0
        self._closed = False
        self._paused = 0
        self._error = None
        self._log_lock = threading.Lock()
        self._log = open(log_path, "a", buffering=1) if log_path else None
        self._thread = threading.Thread(target=self._run, name="latest-joint-command", daemon=True)
        self._thread.start()

    def _record(self, event, **fields):
        if self._log is None:
            return
        record = dict(event=event, monotonic_ns=time.monotonic_ns(), time_ns=time.time_ns(), **fields)
        try:
            with self._log_lock:
                self._log.write(json.dumps(record) + "\n")
        except OSError as exc:
            # Diagnostics must not turn a completed arm update into a failure.
            print("[ARM DISPATCH LOG FAILED] {}".format(exc), flush=True)

    def submit(self, command):
        # The caller supplies an owned tensor; never retain a mutable input array.
        with self._condition:
            if self._closed:
                raise RuntimeError("Joint command dispatcher is closed.")
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError("Previous joint update failed: {}".format(error)) from error
            self._sequence += 1
            previous = self._pending[0] if self._pending else None
            self._pending = (self._sequence, command, time.monotonic_ns())
            self._record("submitted", sequence=self._sequence, replaced_sequence=previous,
                         target=command.tolist())
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or
                                         (self._pending is not None and not self._paused))
                if self._closed:
                    return
            # Also excludes HOME/reset and synchronous calibration/hold updates.
            with self._gate:
                with self._condition:
                    if self._closed:
                        return
                    if self._pending is None or self._paused:
                        continue
                sequence = None
                try:
                    self._ensure_controller()
                    # Select AFTER controller startup, so startup cannot replay an old target.
                    with self._condition:
                        if self._closed:
                            return
                        if self._pending is None or self._paused:
                            continue
                        sequence, command, received_ns = self._pending
                        self._pending = None
                    self._record("apply_started", sequence=sequence, target=command.tolist(),
                                 wait_ns=time.monotonic_ns() - received_ns)
                    result = self._apply(command)
                    self._record("apply_finished", sequence=sequence,
                                 result=result if isinstance(result, (int, float, str, type(None))) else repr(result))
                except Exception as exc:
                    with self._condition:
                        discarded = self._pending[0] if self._pending else None
                        self._pending = None
                        self._error = exc
                    self._record("apply_failed", sequence=sequence, discarded_sequence=discarded,
                                 error=repr(exc))
                    print("[ARM COMMAND FAILED] {}".format(exc), flush=True)

    @contextmanager
    def exclusive(self):
        """Drop pending work before a synchronous command; do not replay it afterward."""
        with self._condition:
            if self._closed:
                raise RuntimeError("Joint command dispatcher is closed.")
            self._paused += 1
            self._pending = None
        # Wait for at most the existing in-flight RPC. Do not execute queued targets.
        if not self._gate.acquire(timeout=5.0):
            with self._condition:
                self._paused -= 1
                self._pending = None
                self._condition.notify_all()
            raise RuntimeError("Timed out waiting for the in-flight joint update.")
        try:
            with self._condition:
                self._pending = None
                self._paused -= 1
                self._condition.notify_all()
            self._record("exclusive_started")
            yield
        finally:
            with self._condition:
                self._pending = None
            self._record("exclusive_finished")
            self._gate.release()

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise RuntimeError("Joint update is still in flight; dispatcher was not replaced.")
        if self._log is not None:
            self._log.close()


def serialized_robot_class(base_class, torch, log_path, enabled=True):
    """Reuse the installed NUC robot class in this server process only."""

    class SerializedFrankaRobot(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._joint_dispatcher = None
            self._dispatcher_lock = threading.Lock()
            self._mode_lock = threading.RLock()
            self._serialization_enabled = enabled

        def _legacy_commands_busy(self):
            # Installed DROID starts Thread(target=helper_non_blocking). Check
            # for those in-flight calls without altering the original function.
            filename = base_class.update_joints.__code__.co_filename
            for thread in threading.enumerate():
                target = getattr(thread, '_target', None)
                code = getattr(target, '__code__', None)
                if code is not None and code.co_filename == filename and code.co_name == 'helper_non_blocking':
                    return True
            return False

        def _set_serialization_mode(self, mode):
            with self._mode_lock:
                if mode == self._serialization_enabled:
                    return
                if self._legacy_commands_busy():
                    raise RuntimeError('Previous arm commands are still in flight. Wait before switching.')
                if self._joint_dispatcher is not None:
                    with self._joint_dispatcher.exclusive():
                        pass
                    self._joint_dispatcher.close()
                    self._joint_dispatcher = None
                self._serialization_enabled = mode

        @contextmanager
        def _exclusive_if_serialized(self):
            with self._mode_lock:
                if self._serialization_enabled:
                    with self._dispatcher().exclusive():
                        yield
                else:
                    yield

        def _dispatcher(self):
            with self._dispatcher_lock:
                if self._joint_dispatcher is None:
                    self._joint_dispatcher = LatestJointCommands(
                        self._ensure_joint_controller, self._robot.update_desired_joint_positions, log_path)
                return self._joint_dispatcher

        def _ensure_joint_controller(self):
            # Same impedance selection and startup retry cadence as installed DROID.
            if self._robot.is_running_policy():
                return
            self._controller_not_loaded = True
            try:
                self._start_impedance()
                timeout = time.time() + 5
                while not self._robot.is_running_policy():
                    if self._joint_dispatcher._closed:
                        raise RuntimeError("Joint dispatcher closed during controller startup.")
                    time.sleep(0.01)
                    if time.time() > timeout:
                        self._start_impedance()
                        timeout = time.time() + 5
            finally:
                self._controller_not_loaded = False

        def update_joints(self, command, velocity=False, blocking=False, cartesian_noise=None):
            with self._mode_lock:
                if not self._serialization_enabled:
                    return super().update_joints(command, velocity, blocking, cartesian_noise)
                if blocking:
                    with self._dispatcher().exclusive():
                        return super().update_joints(command, velocity, blocking, cartesian_noise)
                # Keep the installed velocity/noise conversion at receipt time.
                if cartesian_noise is not None:
                    command = self.add_noise_to_joints(command, cartesian_noise)
                command = torch.Tensor(command)
                if velocity:
                    command = self._ik_solver.joint_velocity_to_delta(command) + self._robot.get_joint_positions()
                self._dispatcher().submit(command.detach().clone())

        def update_teleop_pose(self, action):
            with self._exclusive_if_serialized():
                return super().update_teleop_pose(action)

        def start_joint_impedance(self):
            with self._exclusive_if_serialized():
                return super().start_joint_impedance()

        def terminate_current_policy(self):
            with self._exclusive_if_serialized():
                return super().terminate_current_policy()

        def launch_robot(self):
            if self._joint_dispatcher is not None:
                self._joint_dispatcher.close()
                self._joint_dispatcher = None
            return super().launch_robot()

        def kill_controller(self):
            if self._joint_dispatcher is not None:
                self._joint_dispatcher.close()
                self._joint_dispatcher = None
            return super().kill_controller()

    return SerializedFrankaRobot
