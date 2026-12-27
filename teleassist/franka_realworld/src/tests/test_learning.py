import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from experience import FILE_NAME, ROW, ExperienceWriter, earlier_sessions, read_experience
from observation import HUMAN, POLICY
from reward import LOOKAHEAD, RewardSettings, label

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "cv2"))
MAX_STEP = np.array([0.005] * 3 + [np.radians(2.0)] * 3)
SETTINGS = RewardSettings(moving=(0.0015, np.radians(0.5)), opposition_weight=0.5, max_step=MAX_STEP)


def steps(count, seed=None):
    rows = np.zeros(count, ROW)
    rows["step"] = np.arange(count)
    if seed is not None:
        random = np.random.default_rng(seed)
        rows["human"] = random.normal(0, 0.5, (count, 6)) * MAX_STEP
        rows["residual"] = random.normal(0, 0.2, (count, 6)) * MAX_STEP
        rows["noise"] = random.normal(0, 0.1, (count, 6)) * MAX_STEP
        rows["total"] = rows["human"] + rows["residual"]
        rows["closed"] = random.random(count) > 0.5
        rows["feature"][:, 0] = np.arange(count)
    return rows


def config(folder, name="a", rl=False):
    return {"mode": "learn", "learning": {"name": name, "folder": str(folder), "rl": rl},
            "reward": {"moving_mm": 1.5, "moving_deg": 0.5, "opposition_weight": 0.5},
            "residual": {"max_step_mm": 5.0, "max_step_deg": 2.0}}


class RewardTests(unittest.TestCase):
    def test_residual_is_judged_by_the_human_motion_after_it(self):
        rows = steps(20)
        rows["residual"][6] = [0.005, 0, 0, 0, 0, 0]             # Decided at row 5
        rows["human"][7:12] = [-0.002, 0, 0, 0, 0, 0]            # Then the human goes back
        labels = label(rows, SETTINGS)
        self.assertAlmostEqual(labels["opposition"][5], 1.0, places=5)
        self.assertAlmostEqual(labels["reward"][5], -1.5, places=5)
        self.assertEqual(np.count_nonzero(labels["opposition"]), 1)
        np.testing.assert_array_equal(np.flatnonzero(labels["moved"]), range(5, 10))

        rows["human"][7:12] = [0.002, 0, 0, 0, 0, 0]             # The same direction is not punished
        self.assertEqual(label(rows, SETTINGS)["reward"][5], -1)
        rows["human"][7:12] = [-0.001, 0, 0, 0, 0, 0]            # Neither is hand tremor
        self.assertEqual(label(rows, SETTINGS)["reward"][5], 0)

    def test_a_reverted_rotation_is_opposition_too(self):
        rows = steps(20)
        rows["residual"][6] = [0, 0, 0, 0, 0, np.radians(2)]
        rows["human"][7:12] = [0, 0, 0, 0, 0, -np.radians(1)]
        labels = label(rows, SETTINGS)
        self.assertAlmostEqual(labels["opposition"][5], 1.0, places=5)
        np.testing.assert_array_equal(np.flatnonzero(labels["moved"]), range(5, 10))

    def test_a_trigger_pull_counts_as_steering(self):
        rows = steps(20)
        rows["pull"][9] = 1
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
                rows = read_experience(path / FILE_NAME)
                self.assertEqual(len(rows), 3)
                np.testing.assert_array_equal(rows["total"][2], row["total"])
                self.assertEqual(len(read_experience(path / FILE_NAME, 3)), 0)
                self.assertEqual((path / "images/000002.jpg").read_bytes(), b"jpeg")
            self.assertEqual(earlier_sessions(Path(folder) / "3", "a"), [Path(folder) / "1" / FILE_NAME])


@unittest.skipUnless(HAS_TORCH, "torch, torchvision or cv2 is not installed here")
class ReplayTests(unittest.TestCase):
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
        closed = 2 * rows["closed"][:, None] - 1.0
        np.testing.assert_allclose(batch["reward"], expected["reward"][original], atol=1e-6)
        np.testing.assert_allclose(batch["action"], np.hstack([rows["residual"] / MAX_STEP, closed])[original + 1],
                                   atol=1e-5)
        human = np.hstack([rows["human"] / MAX_STEP, rows["pull"][:, None]])
        np.testing.assert_allclose(batch["human"], human[original + 1], atol=1e-5)
        np.testing.assert_allclose(batch["next_human"], human[original + 2], atol=1e-5)
        np.testing.assert_array_equal(batch["next_feature"][:, 0], original + 1)

    def test_imitation_target_is_the_motion_after_the_observation_without_noise(self):
        from replay import IMITATE_STEPS, ReplayBuffer
        rows = steps(60, seed=4)
        buffer = ReplayBuffer("cpu", SETTINGS)
        buffer.add(rows)
        batch = buffer.sample(32, np.random.default_rng(0))
        original = batch["feature"][:, 0].numpy().astype(int)
        intended = (rows["total"] - rows["noise"]) / MAX_STEP
        motion = np.mean([intended[original + 1 + k] for k in range(IMITATE_STEPS)], axis=0)
        np.testing.assert_allclose(batch["wanted"][:, :6], motion, atol=1e-5)
        np.testing.assert_allclose(batch["wanted"][:, 6], 2 * rows["closed"][original + IMITATE_STEPS] - 1)

    def test_a_gripper_change_the_human_reverts_at_once_is_not_imitated(self):
        from replay import UNDO_STEPS, ReplayBuffer
        rows = steps(200)
        rows["closed"][10:15] = 1                                 # The policy closed, the human opened at once
        rows["changed_by"][[10, 15]] = [POLICY, HUMAN]
        late = 50 + UNDO_STEPS + 1
        rows["closed"][50:late] = 1                               # The human let go only much later
        rows["changed_by"][[50, late]] = [POLICY, HUMAN]
        buffer = ReplayBuffer("cpu", SETTINGS)
        for start in range(0, 200, 7):
            buffer.add(rows[start:start + 7])
        gripper = buffer.columns["intended"][:200, 6].numpy()
        np.testing.assert_array_equal(gripper[10:15], -1)
        np.testing.assert_array_equal(gripper[50:late], 1)


@unittest.skipUnless(HAS_TORCH, "torch, torchvision or cv2 is not installed here")
class LearnerTests(unittest.TestCase):
    def test_projection_keeps_the_total_and_the_mean(self):
        import torch
        from training import project
        values = torch.linspace(-6, 1, 101)
        probs = torch.softmax(torch.randn(8, 101), -1)
        targets = -0.1 + 0.9 * values.expand(8, -1)
        result = project(probs, targets, values)
        torch.testing.assert_close(result.sum(-1), torch.ones(8))
        torch.testing.assert_close((result * values).sum(-1), (probs * targets).sum(-1), atol=1e-4, rtol=0)
        outside = project(probs, targets + 100, values)
        torch.testing.assert_close(outside[:, -1], torch.ones(8), atol=1e-3, rtol=0)

    def test_imitation_learns_a_constant_motion(self):
        import torch
        from training import Trainer
        trainer = Trainer("cpu", 0.5, rl=False)
        wanted = torch.tensor([[0.5, 0, 0, 0, 0, -0.3, 1.0]]).expand(64, -1)
        batch = {"feature": torch.randn(64, 512), "state": torch.randn(64, trainer.actor.layers[0].in_features - 512),
                 "wanted": wanted}
        for _ in range(300):
            metrics = trainer.update(batch)
        self.assertNotIn("critic_loss", metrics)
        action = trainer.actor(batch["feature"], batch["state"])
        torch.testing.assert_close(action[:, :6], wanted[:, :6], atol=0.05, rtol=0)
        self.assertTrue((action[:, 6] > 0.8).all())    # Not quite 1: it must stay able to change

    def learner_session(self, folder, rl):
        import learner as module
        folder = Path(folder)
        session = folder / "sessions/1"
        session.mkdir(parents=True)
        (session / "config.yaml").write_text(yaml.safe_dump(config(folder, rl=rl)))
        return module.Learner(config(folder, rl=rl), session, "cpu"), session

    def test_learner_starts_at_zero_then_trains_and_continues_from_its_checkpoint(self):
        import torch
        from unittest.mock import patch
        import learner as module
        from policy import ACTOR_FILE, Actor
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
                module, MIN_TRANSITIONS=50, BATCH_SIZE=16):
            learner, session = self.learner_session(folder, rl=False)
            folder = Path(folder)
            learner.read_new_steps()
            self.assertFalse(learner.ready())

            steps(80, seed=4).tofile(session / FILE_NAME)
            learner.read_new_steps()
            inputs = torch.ones(1, 512), torch.ones(1, learner.buffer.columns["state"].shape[1])
            self.assertFalse(learner.trainer.actor(*inputs).any())
            self.assertTrue(learner.ready())
            for _ in range(20):
                learner.update()
            with patch.object(module, "IDLE_S", 0.0):    # Nothing new since then, as while waiting at HOME
                self.assertFalse(learner.ready())
            action = learner.trainer.actor(*inputs)
            self.assertTrue(action.any())
            record = learner.report()
            self.assertIsNotNone(record["moved"])
            self.assertIn("imitation_loss", record)
            learner.save()

            saved = Actor()
            saved.load_state_dict(torch.load(folder / ACTOR_FILE, weights_only=True)["actor"])
            torch.testing.assert_close(saved(*inputs), action)

            later = module.Learner(config(folder), folder / "sessions/2", "cpu")
            self.assertEqual((later.trainer.updates, later.buffer.total),
                             (learner.trainer.updates, learner.buffer.total))
            self.assertFalse(later.ready())              # Waits for the first new steps
            torch.testing.assert_close(later.trainer.actor(*inputs), action)

            changed = config(folder)
            changed["residual"]["max_step_deg"] = 3.0
            with self.assertRaises(ValueError):
                module.Learner(changed, folder / "sessions/2", "cpu")

    def test_with_rl_the_critic_learns_first(self):
        import torch
        from unittest.mock import patch
        import learner as module
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
                module, MIN_TRANSITIONS=50, CRITIC_ONLY_UPDATES=4, BATCH_SIZE=16):
            learner, session = self.learner_session(folder, rl=True)
            steps(80, seed=5).tofile(session / FILE_NAME)
            learner.read_new_steps()
            inputs = torch.ones(1, 512), torch.ones(1, learner.buffer.columns["state"].shape[1])
            for _ in range(4):
                learner.update()
            self.assertFalse(learner.trainer.actor(*inputs).any())
            self.assertIn("critic_loss", learner.metrics)
            for _ in range(4):
                learner.update()
            self.assertTrue(learner.trainer.actor(*inputs).any())

    def test_policy_takes_live_weights_at_once_and_the_saved_ones_afterwards(self):
        from policy import Policy
        with tempfile.TemporaryDirectory() as folder:
            learner, _ = self.learner_session(folder, rl=False)
            live = Path(folder) / "live.pt"
            policy = Policy("cpu", config(folder), live)
            policy.reload()
            self.assertEqual((policy.updates, policy.weights_age_ms()), (0, None))
            for updates in (5, 10):
                learner.trainer.updates = updates
                learner.publish(live)
                policy.reload()
                self.assertEqual(policy.updates, updates)
            self.assertLess(policy.weights_age_ms(), 5000)
            learner.trainer.updates = 12
            learner.save()
            live.unlink()                                # The learner has finished
            policy.reload()
            self.assertEqual((policy.updates, policy.weights_age_ms()), (12, None))


if __name__ == "__main__":
    unittest.main()
