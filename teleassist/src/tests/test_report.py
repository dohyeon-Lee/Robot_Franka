import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kinematics import FrankaArm
from probe import STILL_S, schedule
from observation import HUMAN, POLICY
from report import (gripper_changes, learning_summary, probe_moves, save_report, steering_per_grasp,
                    stillest_window, tracking)


class ReportTests(unittest.TestCase):
    def test_tracking_recovers_a_known_delay_and_ignores_following_off(self):
        command_t = np.concatenate([np.arange(0, 10, 0.02), np.arange(20, 30, 0.02)])
        state_t = np.arange(0, 30, 1 / 15)
        path = lambda t: np.sin(t)[:, None] * np.ones(7)
        applied = {"t": command_t, "action": np.hstack([path(command_t), np.zeros((len(command_t), 1))])}
        joints = path(state_t - 0.12)
        joints[(state_t > 10) & (state_t < 20)] = 5.0    # Must not count as tracking error
        result = tracking(applied, {"t": state_t, "joints": joints})
        self.assertAlmostEqual(result["delay_ms"], 120, delta=1)
        self.assertLess(result["error_rad"].max(), 1e-3)

    def test_steering_is_counted_between_grasps(self):
        config = {"control_hz": 15.0, "reward": {"moving_mm": 1.5, "moving_deg": 0.5}}
        closed, human, pull = np.zeros((1200, 1)), np.zeros((1200, 6)), np.zeros(1200)
        for number in range(8):                       # A grasp every 10 s, steering 6 s and later 2 s
            start = number * 150
            closed[start + 1:start + 60] = 1.0
            human[start + 60:start + (150 if number < 4 else 90), 0 if number % 2 else 5] = 0.02
        step = {"closed": closed, "human": human, "pull": pull}
        self.assertIn("처음 6.0초 → 마지막 2.0초 (잡기 8번", steering_per_grasp(step, config))
        short = {name: values[:200] for name, values in step.items()}
        self.assertIn("계산하지 않음", steering_per_grasp(short, config))

    def test_gripper_changes_count_quick_reverts_only(self):
        changed_by = np.zeros(200)
        changed_by[[10, 20, 50, 150]] = [POLICY, HUMAN, POLICY, HUMAN]    # Reverted after 10 and after 100 steps
        step = {"changed_by": changed_by, "step": np.arange(200)}
        self.assertEqual(gripper_changes(step), (2, 2, 1))

    def test_learning_curve_has_one_line_per_minute(self):
        records = [{"t": 2.0 * i, "steps": 30 * i, "updates": 0 if i < 30 else i,
                    "moved": None if i % 2 else (0.8 if i < 30 else 0.4), "opposition": 0.1} for i in range(60)]
        records[-1]["value"] = -2.0
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "learner.jsonl").write_text("\n".join(map(json.dumps, records)))
            lines = learning_summary(Path(folder))
        self.assertIn("업데이트 59회", lines[0])
        self.assertEqual(len(lines), 3)    # 30 records with data are one minute

    def test_stillest_window_finds_the_quiet_part(self):
        times = np.arange(0, 20, 1 / 15)
        motion = np.where((times >= 8) & (times < 14), 0.1, 5.0)
        self.assertAlmostEqual(stillest_window(times, motion).max(), 0.1)
        self.assertIsNone(stillest_window(times[:30], motion[:30]))

    def test_report_is_saved_even_when_following_was_never_started(self):
        with tempfile.TemporaryDirectory() as root:
            session = Path(root) / "20260101_000000"
            session.mkdir()
            (session / "config.yaml").write_text("control_hz: 15.0\nresidual: {max_step_mm: 3.0}\n")
            for records in ([], [{"kind": "command", "t": t, "command": [0.0] * 8} for t in (0.0, 0.02, 0.04)]):
                (session / "signals.jsonl").write_text("\n".join(map(json.dumps, records)))
                with contextlib.redirect_stdout(io.StringIO()):
                    save_report(session, Path(root) / "reports")
                saved = (Path(root) / "reports/20260101_000000.txt").read_text()
                self.assertIn("추종 구간이 없어", saved)
            self.assertIn("50.0 Hz", saved)

    def test_probe_measures_robot_motion_without_the_hand_motion(self):
        arm, tool = FrankaArm(), np.array([0, 0, 0.1])
        home = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0])
        ee = lambda q: (lambda pose: pose[:3, :3] @ tool + pose[:3, 3])(arm.joint_frames(q)[1])
        gello = lambda t: home + 1e-5 * t    # Slow hand drift
        steps = schedule()
        step_t, requested = np.array([t for t, _ in steps]), np.array([dx for _, dx in steps])
        state_t = np.arange(0, steps[-1][0] + 2, 1 / 15)
        # A robot that realises 80% of every residual step.
        residual = np.array([0.8 * requested[step_t <= t, :3].sum(axis=0) for t in state_t])
        positions = np.array([ee(gello(t)) for t in state_t]) + residual
        joints = np.array([gello(t) for t in state_t])
        ee_pose = np.hstack([positions, np.zeros((len(positions), 3))])
        requested = np.hstack([requested, np.zeros_like(requested)])    # Hand frame = base frame here
        moves = probe_moves({
            "step": {"t": step_t, "residual_requested": requested, "offset": np.cumsum(requested[:, :3], axis=0)},
            "state": {"t": state_t, "joints": joints, "ee_pose": ee_pose},
            "command": {"t": state_t, "human": joints}})
        self.assertEqual(len(moves), 36)
        self.assertEqual({(round(m["size"]), m["count"]) for m in moves},
                         {(size, count) for size in (1, 3, 5) for count in (1, 5)})
        for move in moves:
            self.assertAlmostEqual(move["measured"] / move["applied"], 0.8, delta=0.02)

    def test_probe_waits_first_stays_in_bounds_and_returns(self):
        times, steps = zip(*schedule())
        path = np.cumsum(steps, axis=0)
        self.assertEqual(times[0], STILL_S)
        self.assertLessEqual(np.linalg.norm(path, axis=1).max(), 0.0251)
        self.assertLessEqual(path.max(), 1e-12)        # Away from the fingers and the object, never towards
        np.testing.assert_allclose(path[-1], 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
