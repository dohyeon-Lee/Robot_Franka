"""Hardware-free concurrency tests, including stop/HOME barriers."""

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latest_joints import LatestJointCommands, serialized_robot_class


def target(value):
    return torch.full((7,), float(value))


def wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for test worker")
        time.sleep(0.001)


class DispatchTests(unittest.TestCase):
    def test_busy_rpc_keeps_only_latest_without_overlap(self):
        started, release, completed = threading.Event(), threading.Event(), threading.Event()
        applied, active, peak = [], [0], [0]

        def apply(command):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            applied.append(int(command[0]))
            if len(applied) == 1:
                started.set()
                self.assertTrue(release.wait(3))
            active[0] -= 1
            if len(applied) == 2:
                completed.set()

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "commands.jsonl"
            worker = LatestJointCommands(lambda: None, apply, log)
            self.addCleanup(worker.close)
            worker.submit(target(1))
            self.assertTrue(started.wait(3))
            thread_id = worker._thread.ident
            for value in range(2, 101):
                worker.submit(target(value))
            self.assertEqual(thread_id, worker._thread.ident)
            release.set()
            self.assertTrue(completed.wait(3))
            worker.close()
            self.assertEqual(applied, [1, 100])
            self.assertEqual(peak[0], 1)
            records = [json.loads(line) for line in log.read_text().splitlines()]
            finished = [r['sequence'] for r in records if r['event'] == 'apply_finished']
            self.assertEqual(finished, [1, 100])

    def test_startup_also_selects_latest(self):
        starting, release = threading.Event(), threading.Event()
        applied = []

        def ensure():
            starting.set()
            self.assertTrue(release.wait(3))

        worker = LatestJointCommands(ensure, lambda q: applied.append(int(q[0])))
        self.addCleanup(worker.close)
        worker.submit(target(1))
        self.assertTrue(starting.wait(3))
        worker.submit(target(2))
        worker.submit(target(3))
        release.set()
        wait_until(lambda: applied == [3])

    def test_stop_barrier_discards_pending_and_accepts_fresh_afterward(self):
        started, release, barrier_entered, finish_barrier = [threading.Event() for _ in range(4)]
        applied = []

        def apply(q):
            applied.append(int(q[0]))
            if len(applied) == 1:
                started.set()
                self.assertTrue(release.wait(3))

        worker = LatestJointCommands(lambda: None, apply)
        self.addCleanup(worker.close)
        worker.submit(target(1))
        self.assertTrue(started.wait(3))
        worker.submit(target(2))

        def stop():
            with worker.exclusive():
                barrier_entered.set()
                finish_barrier.wait(3)

        stopper = threading.Thread(target=stop)
        stopper.start()
        wait_until(lambda: worker._paused == 1)
        worker.submit(target(3))
        release.set()
        self.assertTrue(barrier_entered.wait(3))
        worker.submit(target(4))
        finish_barrier.set()
        stopper.join(3)
        self.assertFalse(stopper.is_alive())
        self.assertEqual(applied, [1])
        worker.submit(target(5))
        wait_until(lambda: applied == [1, 5])

    def test_failed_rpc_drops_pending_and_reports_to_caller(self):
        started, release = threading.Event(), threading.Event()
        applied = []

        def apply(q):
            if int(q[0]) == 1:
                started.set()
                release.wait(3)
                raise RuntimeError("mock RPC failure")
            applied.append(int(q[0]))

        worker = LatestJointCommands(lambda: None, apply)
        self.addCleanup(worker.close)
        worker.submit(target(1))
        self.assertTrue(started.wait(3))
        worker.submit(target(2))
        release.set()
        wait_until(lambda: worker._error is not None)
        with self.assertRaisesRegex(RuntimeError, "mock RPC failure"):
            worker.submit(target(3))
        worker.submit(target(4))
        wait_until(lambda: applied == [4])

    def test_close_discards_pending(self):
        worker = LatestJointCommands(lambda: None, lambda q: None)
        worker.close()
        self.assertFalse(worker._thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            worker.submit(target(1))


class FakeHardware:
    def __init__(self):
        self.applied = []

    def is_running_policy(self):
        return True

    def get_joint_positions(self):
        return target(0.5)

    def update_desired_joint_positions(self, command):
        self.applied.append(command.tolist())


class FakeBase:
    def __init__(self):
        self._robot = FakeHardware()
        self._ik_solver = type("IK", (), {"joint_velocity_to_delta": lambda self, q: q * 0.2})()
        self.blocking_calls = []

    def add_noise_to_joints(self, q, noise):
        return torch.Tensor(q) + noise

    def update_joints(self, *args):
        self.blocking_calls.append(args)
        return "original blocking result"

    def update_teleop_pose(self, action):
        return action

    def update_command(self, action):
        return action

    def update_gripper(self, command):
        return command

    def create_action_dict(self, action):
        return action


class IntegrationTests(unittest.TestCase):
    def test_runtime_switch_changes_routing_without_replaying_targets(self):
        robot = serialized_robot_class(FakeBase, torch, None, enabled=False)()
        self.addCleanup(lambda: robot._joint_dispatcher.close() if robot._joint_dispatcher else None)
        robot.update_joints([0.1]*7)
        self.assertIsNone(robot._joint_dispatcher)
        self.assertEqual(robot.blocking_calls, [([0.1]*7,False,False,None)])
        robot._set_serialization_mode(True)
        robot.update_joints([0.2]*7)
        wait_until(lambda: len(robot._robot.applied)==1)
        robot._set_serialization_mode(False)
        self.assertIsNone(robot._joint_dispatcher)
        robot.update_joints([0.3]*7)
        self.assertEqual(len(robot._robot.applied),1)
        self.assertEqual(robot.blocking_calls[-1],([0.3]*7,False,False,None))

    def test_switch_rejects_existing_legacy_command_thread(self):
        release=threading.Event()
        def helper_non_blocking():release.wait(3)
        thread=threading.Thread(target=helper_non_blocking,daemon=True)
        thread.start()
        robot=serialized_robot_class(FakeBase,torch,None,enabled=False)()
        try:
            with self.assertRaisesRegex(RuntimeError,'still in flight'):
                robot._set_serialization_mode(True)
            self.assertFalse(robot._serialization_enabled)
        finally:
            release.set();thread.join(3)
        robot._set_serialization_mode(True)
        self.assertTrue(robot._serialization_enabled)

    def setUp(self):
        self.robot = serialized_robot_class(FakeBase, torch, None)()

    def tearDown(self):
        if self.robot._joint_dispatcher is not None:
            self.robot._joint_dispatcher.close()

    def test_angle_input_owns_copy(self):
        q = target(0.1)
        self.robot.update_joints(q)
        q.fill_(9)
        wait_until(lambda: len(self.robot._robot.applied) == 1)
        self.assertTrue(torch.allclose(torch.tensor(self.robot._robot.applied[0]), target(0.1)))

    def test_velocity_conversion_is_preserved(self):
        self.robot.update_joints([0.1] * 7, velocity=True)
        wait_until(lambda: len(self.robot._robot.applied) == 1)
        self.assertTrue(torch.allclose(torch.tensor(self.robot._robot.applied[0]), target(0.52)))

    def test_noise_conversion_and_blocking_home_use_existing_methods(self):
        self.robot.update_joints([0.1] * 7, cartesian_noise=0.03)
        wait_until(lambda: len(self.robot._robot.applied) == 1)
        self.assertTrue(torch.allclose(torch.tensor(self.robot._robot.applied[0]), target(0.13)))
        result = self.robot.update_joints([0] * 7, blocking=True, cartesian_noise=0.04)
        self.assertEqual(result, "original blocking result")
        self.assertEqual(self.robot.blocking_calls, [([0] * 7, False, True, 0.04)])

    def test_sync_pose_and_unmodified_gripper_action_methods(self):
        self.assertEqual(self.robot.update_teleop_pose([1] * 7), [1] * 7)
        for method in ["update_command", "update_gripper", "create_action_dict"]:
            self.assertIs(getattr(type(self.robot), method), getattr(FakeBase, method))


if __name__ == "__main__":
    unittest.main()
