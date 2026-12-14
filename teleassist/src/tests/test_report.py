import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kinematics import FrankaArm
from probe import STILL_S, schedule
from report import probe_moves, save_report, stillest_window, tracking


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
        residual = np.array([0.8 * requested[step_t <= t].sum(axis=0) for t in state_t])
        positions = np.array([ee(gello(t)) for t in state_t]) + residual
        joints = np.array([gello(t) for t in state_t])
        ee_pose = np.hstack([positions, np.zeros((len(positions), 3))])
        moves = probe_moves({
            "step": {"t": step_t, "residual_requested": requested, "residual": requested},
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
        self.assertGreaterEqual(path.min(), -1e-12)    # Never below or behind the start
        np.testing.assert_allclose(path[-1], 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
