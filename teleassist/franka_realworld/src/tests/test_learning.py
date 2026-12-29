import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from experience import FILE_NAME, ROW, ExperienceWriter, earlier_sessions, read_experience
from observation import HUMAN, POLICY
from steering import human_moved, steering_limits

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "cv2"))
HORIZON = 5    # As in diffusion.py, which needs torch
MAX_STEP = np.array([0.005] * 3 + [np.radians(2.0)] * 3)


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
        rows["state"][:, 0] = np.arange(count)
    return rows


def number(path):
    """Instead of the image: its number"""
    return np.array([int(path.stem)])


def config(folder, name="a"):
    return {"mode": "learn", "learning": {"name": name, "folder": str(folder), "correction_steps": [5, 7], "present_first": False},
            "steering": {"moving_mm": 1.5, "moving_deg": 0.5},
            "residual": {"max_step_mm": 5.0, "max_step_deg": 2.0}}


class SteeringTests(unittest.TestCase):
    def test_motion_beyond_tremor_and_trigger_pulls_count(self):
        rows = steps(20)
        rows["human"][3, 0], rows["human"][4, 0] = 0.002, 0.001    # The second is hand tremor
        rows["human"][6, 5] = np.radians(1)
        rows["pull"][9] = 1
        moved = human_moved(rows["human"], rows["pull"], steering_limits(config("")))
        np.testing.assert_array_equal(np.flatnonzero(moved), [3, 6, 9])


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
    def test_a_row_is_used_once_its_next_steps_are_known_and_never_across_a_gap(self):
        from replay import ReplayBuffer
        rows = np.concatenate([steps(30, seed=1), steps(40, seed=2)])
        for portion in (1, 3, 70):
            buffer = ReplayBuffer("cpu", MAX_STEP, (5, 7), capacity=100, read=number)
            for start in range(0, len(rows), portion):
                buffer.add(rows[start:start + portion], Path("."), start)
            np.testing.assert_array_equal(buffer.choices, [*range(30 - 12), *range(30, 70 - 12)])
            self.assertEqual(buffer.total, 70 - 2 * 12)

    def test_full_buffer_drops_the_oldest_steps_and_keeps_rows_aligned(self):
        from replay import ReplayBuffer
        rows = steps(500, seed=3)
        buffer = ReplayBuffer("cpu", MAX_STEP, (5, 7), capacity=100, read=number)
        for row in rows:
            buffer.add(row[None], Path("."), int(row["step"]))
        self.assertLessEqual(buffer.size, 100)
        self.assertEqual(buffer.total, 500 - 12)
        self.check_targets(buffer, rows, oldest=390)

    def test_target_is_the_residual_plus_the_later_correction_by_the_human(self):
        from replay import ReplayBuffer
        rows = steps(60, seed=4)
        for correction in ((5, 7), (0, 0), (2, 9)):
            buffer = ReplayBuffer("cpu", MAX_STEP, correction, read=number)
            buffer.add(rows, Path("."))
            self.check_targets(buffer, rows, correction=correction)

    def batch(self, buffer):
        batch = buffer.sample(64, np.random.default_rng(0))
        original = batch["state"][:, 0].numpy().astype(int)    # Column 0 holds the row number
        np.testing.assert_array_equal(batch["rgb"][:, 0], original)
        self.assertEqual(batch["wanted"].shape, (64, HORIZON, 7))
        return original, batch["wanted"].numpy()

    def check_targets(self, buffer, rows, oldest=0, correction=(5, 7)):
        original, wanted = self.batch(buffer)
        self.assertGreaterEqual(original.min(), oldest)
        for i, target in zip(original, wanted):
            for k in range(HORIZON):
                human = rows["human"][i + k + 1 + correction[0]:i + k + 2 + correction[1]].mean(0)
                residual = rows["residual"][i + k + 1] - rows["noise"][i + k + 1]
                np.testing.assert_allclose(target[k, :6], (residual + human) / MAX_STEP, atol=1e-5)
                self.assertEqual(target[k, 6], 2 * rows["closed"][i + k + 3] - 1)

    def test_joint_mask_uses_hand_motion_and_keeps_delayed_targets(self):
        from replay import ReplayBuffer
        from observation import motion_scale
        from experience import row_type, filenames
        cfg = config("")
        cfg["action_space"] = "joint"
        cfg["residual"]["max_joint_step_deg"] = 0.4
        old = filenames(cfg)
        cfg["learning"]["human_only"] = True
        self.assertTrue(set(old).isdisjoint(filenames(cfg)))
        scale = motion_scale(cfg)
        rows = np.zeros(13, row_type(cfg))
        rows["step"] = np.arange(len(rows))
        rows["residual"] = 0.2 * scale
        rows["human"][1, 6] = 0.00001  # raw joint jitter does not count
        rows["eef_human"][2, 0] = 0.002
        rows["pull"][3] = 1
        rows["eef_human"][10, 4] = np.radians(0.6)
        rows["human"][[8, 10]] = 0.3 * scale
        buf = ReplayBuffer("cpu", scale, [5, 7], capacity=32, read=number,
                           intervention_limits=steering_limits(config("")))
        buf.add(rows[:12], Path("."))
        self.assertEqual(len(buf), 0)
        buf.add(rows[12:], Path("."), 12)
        np.testing.assert_array_equal(buf.choices, [0])
        batch = buf.sample(1, np.random.default_rng(0))
        np.testing.assert_array_equal(batch["human_mask"], [[True, False, True, True, True]])
        wanted = batch["wanted"][0]
        np.testing.assert_allclose(wanted[:, 0], [0.3, 0.3, 0.4, 0.3, 0.3], atol=1e-6)

    def test_human_only_delayed_arm_and_gripper_windows(self):
        from replay import ReplayBuffer
        for field, value in [("pull", 1), ("changed_by", HUMAN), ("human", 0.002)]:
            rows = steps(24)
            rows["residual"] = MAX_STEP
            rows["closed"] = 1
            rows["changed_by"][2] = POLICY
            rows[field][12] = value
            buf = ReplayBuffer("cpu", MAX_STEP, [5, 7], capacity=32, read=number,
                               intervention_limits=steering_limits(config("")))
            buf.add(rows, Path("."))
            expected = np.arange(7) if field == "human" else np.arange(5, 10)
            np.testing.assert_array_equal(buf.choices, expected)
            buf.drop_oldest(3)
            np.testing.assert_array_equal(buf.choices, expected[expected >= 3] - 3)

    def test_mask_excludes_unrelated_motion_and_uses_immediate_demo_arm(self):
        from replay import ReplayBuffer
        rows = steps(13)
        rows["human"][1, 0] = .003
        rows["pull"][8] = 1  # inside arm correction window, beyond gripper labels
        rows["changed_by"][4] = POLICY
        for demo in (False, True):
            buf = ReplayBuffer("cpu", MAX_STEP, [5, 7], capacity=32, read=number,
                               present_first=demo, intervention_limits=steering_limits(config("")))
            buf.add(rows, Path("."))
            self.assertEqual(len(buf), int(demo))
            np.testing.assert_array_equal(buf.masks[0], [demo, False, False, False, False])

    def test_human_only_rejects_chunk_across_gap(self):
        from replay import ReplayBuffer
        rows = steps(13)
        rows["pull"][3] = 1
        rows["step"][11:] += 1
        buf = ReplayBuffer("cpu", MAX_STEP, [5, 7], capacity=32, read=number,
                           intervention_limits=steering_limits(config("")))
        self.assertEqual(buf.add(rows, Path(".")), 0)

    def test_a_silent_human_leaves_the_residual_as_its_own_target(self):
        from replay import ReplayBuffer
        rows = steps(60, seed=5)
        rows["human"] = 0
        buffer = ReplayBuffer("cpu", MAX_STEP, (5, 7), read=number)
        buffer.add(rows, Path("."))
        original, wanted = self.batch(buffer)
        own = (rows["residual"] - rows["noise"])[original[:, None] + 1 + np.arange(HORIZON)] / MAX_STEP
        np.testing.assert_allclose(wanted[..., :6], own, atol=1e-5)

    def test_present_first_learns_the_demonstration_and_then_only_steps_with_the_policy(self):
        from unittest.mock import patch
        from replay import ReplayBuffer
        rows = steps(300, seed=6)
        with patch("replay.DEMO_STEPS", 100):
            buffer = ReplayBuffer("cpu", MAX_STEP, (5, 7), present_first=True, capacity=320, read=number)
            buffer.add(rows[:180], Path("."))                 # 68 usable rows with the policy: too few
            original, wanted = self.batch(buffer)
            self.assertLess(original.max(), 100)
            present = (rows["total"] - rows["noise"])[original[:, None] + 1 + np.arange(HORIZON)] / MAX_STEP
            np.testing.assert_allclose(wanted[..., :6], present, atol=1e-5)
            np.testing.assert_array_equal(wanted[:, 0, 6], 2 * rows["closed"][original + 3] - 1)

            buffer.add(rows[180:], Path("."), 180)
            self.assertGreaterEqual(self.batch(buffer)[0].min(), 100)
            self.check_targets(buffer, rows, oldest=100)

            buffer.drop_oldest(80)                            # The other 20 rows are still a demonstration
            self.assertEqual(buffer.demonstration, 20)
            self.check_targets(buffer, rows, oldest=100)

    def test_a_gripper_change_the_human_reverts_at_once_is_not_imitated(self):
        from replay import UNDO_STEPS, ReplayBuffer
        rows = steps(200)
        rows["closed"][10:15] = 1                                 # The policy closed, the human opened at once
        rows["changed_by"][[10, 15]] = [POLICY, HUMAN]
        late = 50 + UNDO_STEPS + 1
        rows["closed"][50:late] = 1                               # The human let go only much later
        rows["changed_by"][[50, late]] = [POLICY, HUMAN]
        buffer = ReplayBuffer("cpu", MAX_STEP, (5, 7), read=number)
        for start in range(0, 200, 7):
            buffer.add(rows[start:start + 7], Path("."), start)
        gripper = buffer.columns["intended"][:200, 6].numpy()
        np.testing.assert_array_equal(gripper[10:15], -1)
        np.testing.assert_array_equal(gripper[50:late], 1)


@unittest.skipUnless(HAS_TORCH, "torch, torchvision or cv2 is not installed here")
class LearnerTests(unittest.TestCase):
    def test_diffusion_learns_a_motion_that_depends_on_the_observation(self):
        import torch
        from diffusion import Denoiser, choose
        torch.manual_seed(0)
        denoiser = Denoiser(8, 7)
        optimizer = torch.optim.AdamW(denoiser.parameters(), 3e-4)
        motion = torch.tensor([0.5, 0, 0, 0, 0, -0.3, 1.0])
        for _ in range(400):
            sign = torch.randint(2, (256, 1)) * 2.0 - 1
            loss, _ = denoiser.loss(sign.expand(-1, 8), (sign * motion)[:, None].expand(-1, HORIZON, -1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        for sign in (-1, 1):
            plan = choose(denoiser.sample(torch.full((1, 8), float(sign))).numpy(), np.zeros(6))
            np.testing.assert_allclose(plan, np.tile(sign * motion.numpy(), (4, 1)), atol=0.15)

    def test_masked_loss_has_no_gradient_on_inactive_steps(self):
        import torch
        from unittest.mock import patch
        from diffusion import Denoiser
        model = Denoiser(2, 8, width=8, blocks=0)
        predicted = torch.ones(2, HORIZON, 8, requires_grad=True)
        mask = torch.tensor([[1, 0, 0, 0, 0], [1, 0, 1, 0, 1]], dtype=torch.bool)
        inputs = torch.zeros(2, 2), torch.zeros_like(predicted)
        with patch.object(model, "forward", return_value=predicted), \
                patch("torch.randn_like", side_effect=torch.zeros_like):
            loss, _ = model.loss(*inputs, mask)
            loss.backward()
            self.assertEqual(loss.item(), 40)
            self.assertTrue((predicted.grad[~mask] == 0).all())
            self.assertTrue((predicted.grad[mask] == 2.5).all())
            full, _ = model.loss(*inputs)
            all_active, _ = model.loss(*inputs, torch.ones_like(mask))
            torch.testing.assert_close(full, all_active)

    def test_the_gradient_does_not_depend_on_the_size_of_the_parts(self):
        import torch
        from unittest.mock import patch
        import training
        weights = []
        for size in (2, 4):
            torch.manual_seed(0)
            trainer = training.Trainer("cpu", config(""))
            shapes = []

            def loss(observation, wanted):
                shapes.append(len(wanted))
                return (observation[..., :7] * 0.1 + trainer.actor.fourier[:7] - wanted[:, 0]).square().mean(), wanted
            batch = {"rgb": torch.arange(4 * 128 * 128 * 3).reshape(4, 128, 128, 3).to(torch.uint8),
                     "state": torch.zeros(4, 145), "wanted": torch.linspace(-1, 1, 140).reshape(4, HORIZON, 7)}
            with patch.object(training, "MICRO_BATCH", size), patch.object(trainer.actor, "loss", loss), \
                    patch("vision.colour_jitter", side_effect=lambda image: image):
                trainer.optimizer.param_groups[0]["foreach"] = False
                trainer.update(batch)
            self.assertEqual(shapes, [size] * (4 // size))
            weights.append(trainer.encoder.first.weight.grad.clone())
        torch.testing.assert_close(*weights, atol=1e-6, rtol=1e-2)

    def learner_session(self, folder):
        import learner as module
        folder = Path(folder)
        session = folder / "sessions/1"
        session.mkdir(parents=True)
        (session / "config.yaml").write_text(yaml.safe_dump(config(folder)))
        return module.Learner(config(folder), session, "cpu"), session

    def test_online_starts_on_first_complete_target_and_demo_still_waits(self):
        from learner import Learner
        from replay import ReplayBuffer
        import time

        for present_first in (False, True):
            learner = Learner.__new__(Learner)
            learner.buffer = ReplayBuffer("cpu", MAX_STEP, [9, 11], present_first, capacity=1100, read=number)
            rows = steps(1016)
            learner.last_step = time.monotonic()
            learner.buffer.add(rows[:16], Path("."))
            self.assertFalse(learner.ready())
            learner.buffer.add(rows[16:17], Path("."), 16)
            self.assertEqual(len(learner.buffer), 1)
            self.assertEqual(learner.ready(), not present_first)
            learner.buffer.add(rows[17:], Path("."), 17)
            self.assertTrue(learner.ready())

    def test_manual_pause_keeps_weights_fixed_and_collects_until_resume(self):
        import json
        from unittest.mock import Mock, MagicMock
        from learner import Learner
        with tempfile.TemporaryDirectory() as folder:
            session = Path(folder)
            learner = Learner.__new__(Learner)
            learner.session = session
            learner.trainer = Mock(updates=800)
            learner.pause_at = 0
            learner.buffer = MagicMock(human_only=True, total=2000, min_transitions=1)
            learner.buffer.__len__.return_value = 2000
            learner.ready = Mock(return_value=True)
            learner.next_update = 0
            learner.update, learner.publish = Mock(), Mock()
            learner.sync_pause(initial=True)
            request = session / "pause_learning.request"
            request.touch()
            learner.sync_pause()
            self.assertIn("paused at 800", (session / "learner.txt").read_text())
            for _ in range(3):
                learner.sync_pause()
                learner.train_once("live")
            learner.update.assert_not_called()
            learner.publish.assert_not_called()
            request.unlink()
            learner.sync_pause()
            learner.train_once("live")
            learner.update.assert_called_once()
            learner.publish.assert_called_once_with("live")
            events = (session / "learning_events.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(x)["paused"] for x in events], [False, True, False])

    def test_auto_pause_after_publishing_800_then_resume_at_801(self):
        import json
        from unittest.mock import Mock
        from learner import Learner
        with tempfile.TemporaryDirectory() as folder:
            learner = Learner.__new__(Learner)
            learner.session = Path(folder)
            learner.paused, learner.pause_at = False, 800
            learner.next_update = 0
            learner.trainer = Mock(updates=799)
            learner.ready = Mock(return_value=True)
            learner.status = Mock(return_value="status")
            learner.update = lambda: setattr(learner.trainer, "updates", learner.trainer.updates + 1)
            published = []
            learner.publish = lambda path: published.append((learner.trainer.updates, learner.paused))
            learner.train_once("live")
            state = json.loads((learner.session / "learning_state.json").read_text())
            self.assertEqual((state["updates"], state["paused"], state["automatic"]), (800, True, True))
            learner.next_update = 0
            learner.sync_pause()
            learner.train_once("live")
            self.assertEqual(published, [(800, False)])
            (learner.session / "pause_learning.request").unlink()
            learner.sync_pause()
            learner.train_once("live")
            self.assertEqual(published, [(800, False), (801, False)])

    def test_rate_limit_publishes_each_update_without_catching_up(self):
        from unittest.mock import Mock, call, patch
        import learner as module
        learner = Mock()
        learner.paused = False
        learner.pause_at = 0
        learner.next_update = 0.0
        learner.ready.return_value = True
        with patch.object(module.time, "monotonic") as clock:
            for now, wait in [(1.0, 0.125), (1.1, 0.025), (1.125, 0.125),
                              (8.0, 0.125), (8.0, 0.125)]:
                clock.return_value = now
                self.assertAlmostEqual(module.Learner.train_once(learner, "live"), wait)
            learner.ready.return_value = False
            clock.return_value = 9.0
            module.Learner.train_once(learner, "live")
        actions = [c for c in learner.method_calls if c[0] != "ready"]
        self.assertEqual(actions, [call.update(), call.publish("live")] * 3)

    def test_learner_starts_at_zero_then_trains_and_continues_from_its_checkpoint(self):
        import torch
        from unittest.mock import patch
        import learner as module
        from policy import Policy
        with tempfile.TemporaryDirectory() as folder, patch.object(module, "BATCH_SIZE", 2):
            learner, session = self.learner_session(folder)
            folder = Path(folder)
            learner.read_new_steps()
            self.assertFalse(learner.ready())

            import cv2
            (session / "images").mkdir()
            jpeg = cv2.imencode(".jpg", np.full((180, 320, 3), [21, 55, 160], np.uint8))[1].tobytes()
            for i in range(80):
                (session / "images" / f"{i:06d}.jpg").write_bytes(jpeg)
            steps(80, seed=4).tofile(session / FILE_NAME)
            learner.read_new_steps()
            inputs = torch.ones(1, 512 + 145), torch.ones(1, HORIZON, 7), torch.tensor([3])
            before = learner.trainer.actor(*inputs).detach()
            self.assertTrue(learner.ready())
            net = learner.trainer.encoder
            conv = net.first.weight.detach().clone()
            for _ in range(3):
                learner.update()
            self.assertFalse(torch.equal(conv, net.first.weight))
            self.assertIn("residual starts", learner.status())
            with patch.object(module, "IDLE_S", 0.0):    # Nothing new since then, as while waiting at HOME
                self.assertFalse(learner.ready())
            action = learner.trainer.actor(*inputs)
            self.assertFalse(torch.equal(action, before))
            record = learner.report()
            self.assertIsNotNone(record["moved"])
            self.assertIn("imitation_loss", record)
            learner.save()

            saved = Policy("cpu", config(folder))
            saved.reload()
            torch.testing.assert_close(saved.actor(*inputs), action)
            torch.testing.assert_close(saved.encoder.first.weight, net.first.weight)

            later = module.Learner(config(folder), folder / "sessions/2", "cpu")
            self.assertEqual((later.trainer.updates, later.buffer.total),
                             (learner.trainer.updates, learner.buffer.total))
            torch.testing.assert_close(later.trainer.flat, learner.trainer.flat)
            self.assertFalse(later.ready())              # Waits for the first new steps
            torch.testing.assert_close(later.trainer.actor(*inputs), action)

            changed = config(folder)
            changed["residual"]["max_step_deg"] = 3.0
            with self.assertRaises(ValueError):
                module.Learner(changed, folder / "sessions/2", "cpu")

    def test_policy_takes_live_weights_at_once_and_the_saved_ones_afterwards(self):
        from policy import Policy
        with tempfile.TemporaryDirectory() as folder:
            learner, _ = self.learner_session(folder)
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
