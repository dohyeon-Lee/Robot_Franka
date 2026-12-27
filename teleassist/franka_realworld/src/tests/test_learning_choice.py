from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import launch
from experience import ACTOR_FILE, CHECKPOINT_FILE, FILE_NAME


class LearningChoiceTests(unittest.TestCase):
    def test_resume_and_fresh_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            saved = base / "outputs" / "cup"
            saved.mkdir(parents=True)
            for name in (ACTOR_FILE, CHECKPOINT_FILE):
                (saved / name).touch()
            legacy = saved.parent / "cup_async"
            legacy.mkdir()
            for name in ("actor.pt", "learner.pt"):
                (legacy / name).touch()
            previous = saved.parent / "cup_rgb_trainable"
            previous.mkdir()
            for name in ("actor_rgb.pt", "learner_rgb.pt"):
                (previous / name).touch()
            history = saved.parent / "cup_rgb_chunk5x3"
            history.mkdir()
            for name in ("actor_rgb_chunk5x3.pt", "learner_rgb_chunk5x3.pt"):
                (history / name).touch()
            no_action = saved.parent / "cup_rgb_chunk5x3_state10"
            no_action.mkdir()
            for name in ("actor_rgb_chunk5x3_state10.pt", "learner_rgb_chunk5x3_state10.pt"):
                (no_action / name).touch()
            session = base / "session"
            session.mkdir()
            (session / FILE_NAME).write_bytes(b"sample")
            (session / "config.yaml").write_text("learning: {name: short}")
            config = {"session_root": str(base), "learning": {"name": "cup", "folder": str(saved)}}
            with patch("ui.learning_dialog", return_value="cup") as dialog:
                self.assertTrue(launch.choose_learning(config))
                self.assertEqual(dialog.call_args.args[0], {"cup": "Checkpoint", "short": "Data only"})
                self.assertEqual(config["learning"]["folder"], str(saved))
            with patch("ui.learning_dialog", side_effect=lambda runs, fresh: fresh):
                self.assertTrue(launch.choose_learning(config))
                new = config["learning"]
                self.assertNotIn(new["name"], ("cup", "short"))
                self.assertEqual(Path(new["folder"]), saved.parent / new["name"])
                self.assertTrue((saved / CHECKPOINT_FILE).exists())

    def test_cancel_before_robot_start(self):
        with patch("sys.argv", ["launch.py", "learn"]), patch("ui.learning_dialog", return_value=None), \
                patch("launch.run") as start, patch("launch.subprocess.run") as check:
            self.assertEqual(launch.main(), 0)
            start.assert_not_called()
            check.assert_not_called()
