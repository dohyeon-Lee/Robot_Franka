import unittest

import numpy as np

from report import stillest_window, tracking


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


if __name__ == "__main__":
    unittest.main()
