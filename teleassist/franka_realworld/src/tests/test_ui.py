import importlib.util
import unittest

HAS_TK = all(importlib.util.find_spec(name) for name in ("tkinter", "PIL"))


@unittest.skipUnless(HAS_TK, "Tk or Pillow is not installed here")
class UiStateTests(unittest.TestCase):
    def test_learning_button_waits_for_acknowledgement(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from ui import Window
        with tempfile.TemporaryDirectory() as folder:
            window = Window.__new__(Window)
            window.session = Path(folder)
            window.phase = "following"
            window.learning_button = Mock()
            window.pause_request = window.session / "pause_learning.request"
            state = window.session / "learning_state.json"
            window.show_learning()
            button = window.learning_button.configure
            button.assert_not_called()
            state.write_text(json.dumps({"paused": False}))
            window.show_learning()
            button.assert_called_with(text="Pause Learning", state="normal")
            window.toggle_learning()
            button.assert_called_with(text="Pausing...", state="disabled")
            state.write_text(json.dumps({"paused": True}))
            window.show_learning()
            button.assert_called_with(text="Resume Learning", state="normal")
            window.toggle_learning()
            button.assert_called_with(text="Resuming...", state="disabled")
            self.assertFalse(window.pause_request.exists())

    def test_phase_comes_from_the_flow_only_while_running(self):
        from ui import current_phase
        self.assertEqual(current_phase({}, {}), "preparing")
        self.assertEqual(current_phase({"phase": "running"}, {}), "waiting")
        self.assertEqual(current_phase({"phase": "running"}, {"phase": "homing"}), "homing")
        self.assertEqual(current_phase({"phase": "finalizing"}, {"phase": "following"}), "finalizing")

    def test_stale_or_missing_alignment_is_never_shown_as_aligned(self):
        from ui import joint_alignment
        alignment = dict(fresh=True, differences_rad=[0.0] * 7, limit_rad=0.2, max_age_s=2.0, monotonic_ns=0)
        flow = {"joint_alignment": alignment}
        self.assertEqual(joint_alignment(flow, int(1e9)), ([0.0] * 7, 0.2))
        self.assertIsNone(joint_alignment(flow, int(3e9)))
        self.assertIsNone(joint_alignment({"joint_alignment": dict(alignment, fresh=False)}, 0))
        self.assertIsNone(joint_alignment({}, 0))


if __name__ == "__main__":
    unittest.main()
