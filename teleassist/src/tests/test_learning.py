import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from experience import FILE_NAME, ROW, ExperienceWriter, earlier_sessions, read_experience
from reward import LOOKAHEAD, RewardSettings, label

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "cv2"))
SETTINGS = RewardSettings(moving_m=0.0015, opposition_weight=0.5, max_step_m=0.005)


def steps(count, seed=None):
    rows = np.zeros(count, ROW)
    rows["step"] = np.arange(count)
    if seed is not None:
        random = np.random.default_rng(seed)
        rows["human_motion"] = random.normal(0, 0.003, (count, 3))
        rows["residual"] = random.normal(0, 0.001, (count, 3))
        rows["feature"][:, 0] = np.arange(count)
    return rows


def config(folder, name="a"):
    return {"mode": "learn", "learning": {"name": name, "folder": str(folder)},
            "reward": {"moving_mm": 1.5, "opposition_weight": 0.5},
            "residual": {"max_step_mm": 5.0, "max_offset_mm": 50.0}}


class RewardTests(unittest.TestCase):
    def test_residual_is_judged_by_the_human_motion_after_it(self):
        rows = steps(20)
        rows["residual"][6] = [0.005, 0, 0]               # Decided at row 5
        rows["human_motion"][7:12] = [-0.002, 0, 0]       # Then the human goes back
        labels = label(rows, SETTINGS)
        self.assertAlmostEqual(labels["opposition"][5], 1.0, places=5)
        self.assertAlmostEqual(labels["reward"][5], -1.5, places=5)
        self.assertEqual(np.count_nonzero(labels["opposition"]), 1)
        np.testing.assert_array_equal(np.flatnonzero(labels["moved"]), range(5, 10))

        rows["human_motion"][7:12] = [0.002, 0, 0]        # The same direction is not punished
        self.assertEqual(label(rows, SETTINGS)["reward"][5], -1)
        rows["human_motion"][7:12] = [-0.001, 0, 0]       # Neither is hand tremor
        self.assertEqual(label(rows, SETTINGS)["reward"][5], 0)

    def test_gripper_command_counts_as_steering(self):
        rows = steps(20)
        rows["gripper"][9:] = 0.5
        np.testing.assert_array_equal(np.flatnonzero(label(rows, SETTINGS)["moved"]), [7])

    def test_a_transition_never_crosses_a_gap(self):
        rows = steps(40)
        rows["step"][20:] = np.arange(20)
        usable = np.flatnonzero(label(rows, SETTINGS)["usable"])
        last = 20 - LOOKAHEAD - 2
        np.testing.assert_array_equal(usable, [*range(last + 1), *range(20, 20 + last + 1)])


class ExperienceTests(unittest.TestCase):
    def test_rows_are_readable_while_writing_and_found_by_the_same_name(self):
        with tempfile.TemporaryDirectory() as folder:
            for session, name in (("1", "a"), ("2", "b"), ("3", "a")):
                path = Path(folder) / session
                path.mkdir()
                (path / "config.yaml").write_text(yaml.safe_dump(config(folder, name)))
                writer = ExperienceWriter(path)
                row = steps(1, seed=0)[0]
                for step in range(3):
                    writer.add(b"jpeg", **{field: row[field] for field in ROW.names} | {"step": step})
                    self.assertEqual(read_experience(path / FILE_NAME, step)["step"], [step])
                writer.file.write(b"half a row")
                writer.file.close()
                self.assertEqual(len(read_experience(path / FILE_NAME)), 3)
                self.assertEqual(len(read_experience(path / FILE_NAME, 3)), 0)
                self.assertEqual((path / "images/000002.jpg").read_bytes(), b"jpeg")
            self.assertEqual(earlier_sessions(Path(folder) / "3", "a"), [Path(folder) / "1" / FILE_NAME])


@unittest.skipUnless(HAS_TORCH, "torch, torchvision or cv2 is not installed here")
class LearnerTests(unittest.TestCase):
    def test_buffer_gives_the_same_transitions_in_any_portions(self):
        from replay import ReplayBuffer
        rows = np.concatenate([steps(30, seed=1), steps(40, seed=2)])
        expected = label(rows, SETTINGS)
        for portion in (1, 3, 70):
            buffer = ReplayBuffer("cpu", SETTINGS, capacity=100)
            for start in range(0, len(rows), portion):
                buffer.add(rows[start:start + portion])
            np.testing.assert_array_equal(buffer.choices, np.flatnonzero(expected["usable"]))
            np.testing.assert_allclose(buffer.columns["reward"][buffer.choices], expected["reward"][buffer.choices],
                                       atol=1e-6)

    def test_full_buffer_drops_the_oldest_steps_and_keeps_rows_aligned(self):
        from replay import ReplayBuffer
        rows = steps(500, seed=3)
        buffer = ReplayBuffer("cpu", SETTINGS, capacity=100)
        for row in rows:
            buffer.add(row[None])
        expected = label(rows, SETTINGS)
        self.assertLessEqual(buffer.size, 100)
        self.assertEqual(buffer.total, expected["usable"].sum())
        batch = buffer.sample(64, np.random.default_rng(0))
        original = batch["feature"][:, 0].numpy().astype(int)    # Column 0 holds the row number
        self.assertGreater(original.min(), 390)
        np.testing.assert_allclose(batch["reward"], expected["reward"][original], atol=1e-6)
        np.testing.assert_allclose(batch["action"], rows["residual"][original + 1] / 0.005, atol=1e-5)
        np.testing.assert_allclose(batch["human"], rows["human_motion"][original + 1] / 0.01, atol=1e-5)
        np.testing.assert_allclose(batch["next_human"], rows["human_motion"][original + 2] / 0.01, atol=1e-5)
        np.testing.assert_array_equal(batch["next_feature"][:, 0], original + 1)

    def test_projection_keeps_the_total_and_the_mean(self):
        import torch
        from sac import project
        values = torch.linspace(-6, 1, 101)
        probs = torch.softmax(torch.randn(8, 101), -1)
        targets = -0.1 + 0.9 * values.expand(8, -1)
        result = project(probs, targets, values)
        torch.testing.assert_close(result.sum(-1), torch.ones(8))
        torch.testing.assert_close((result * values).sum(-1), (probs * targets).sum(-1), atol=1e-4, rtol=0)
        outside = project(probs, targets + 100, values)
        torch.testing.assert_close(outside[:, -1], torch.ones(8), atol=1e-3, rtol=0)

    def test_learner_starts_at_zero_then_trains_and_continues_from_its_checkpoint(self):
        import torch
        from unittest.mock import patch
        import learner as module
        from policy import ACTOR_FILE, Actor
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
                module, MIN_TRANSITIONS=50, CRITIC_ONLY_UPDATES=4, UPDATES_PER_STEP=1, BATCH_SIZE=16):
            folder = Path(folder)
            session = folder / "sessions/1"
            session.mkdir(parents=True)
            (session / "config.yaml").write_text(yaml.safe_dump(config(folder)))
            learner = module.Learner(config(folder), session, "cpu")
            learner.read_new_steps()
            self.assertFalse(learner.behind())

            steps(80, seed=4).tofile(session / FILE_NAME)
            learner.read_new_steps()
            inputs = torch.ones(1, 512), torch.ones(1, learner.buffer.columns["state"].shape[1])
            for _ in range(4):
                self.assertTrue(learner.behind())
                learner.update()
            self.assertFalse(learner.sac.actor(*inputs).any())
            while learner.behind():
                learner.update()
            self.assertEqual(learner.sac.updates, learner.buffer.total - 50)
            action = learner.sac.actor(*inputs)
            self.assertTrue(action.any())
            self.assertIsNotNone(learner.report()["moved"])
            learner.save()
            learner.publish()

            saved = Actor()
            saved.load_state_dict(torch.load(folder / ACTOR_FILE, weights_only=True)["actor"])
            torch.testing.assert_close(saved(*inputs), action)

            later = module.Learner(config(folder), folder / "sessions/2", "cpu")
            self.assertEqual((later.sac.updates, later.buffer.total), (learner.sac.updates, learner.buffer.total))
            self.assertFalse(later.behind())
            torch.testing.assert_close(later.sac.actor(*inputs), action)

            changed = config(folder)
            changed["residual"]["max_step_mm"] = 3.0
            with self.assertRaises(ValueError):
                module.Learner(changed, folder / "sessions/2", "cpu")


if __name__ == "__main__":
    unittest.main()
