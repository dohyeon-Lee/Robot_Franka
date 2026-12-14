import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from report import save_report, stillest_window, tracking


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


if __name__ == "__main__":
    unittest.main()
