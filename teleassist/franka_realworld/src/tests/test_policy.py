import importlib.util
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import FrankaArm
from observation import FIELDS, HISTORY, STATE_SIZE, StateHistory, pack, unpack

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "cv2"))
HOME = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0, 0.0])
MAX_STEP = np.array([0.005] * 3 + [np.radians(2.0)] * 3)
CONFIG = {"residual": {"max_step_mm": 5.0, "max_step_deg": 2.0}, "learning": {"folder": "/nonexistent"}}


def observation(step=0, joints=HOME, ahead=np.zeros(3), closed=0.0):
    """The hand is commanded to go `ahead` metres (hand frame) of where it was measured."""
    zeros = {name: np.zeros(size) for name, size in FIELDS.items()}
    position, matrix = FrankaArm().hand(joints[:7])
    target = np.append(position + matrix @ ahead, Rotation.from_matrix(matrix).as_rotvec())
    return unpack(pack(**zeros | dict(step=step, joints=joints, target=target, closed=closed)))


class ObservationTests(unittest.TestCase):
    def test_message_keeps_every_field(self):
        values = observation(step=7, ahead=[0.01, 0, 0])
        self.assertEqual(values["step"][0], 7)
        np.testing.assert_allclose(values["joints"], HOME)
        self.assertEqual(sum(map(len, values.values())), sum(FIELDS.values()))

    def test_histories_are_seen_from_the_measured_hand_newest_first(self):
        history = StateHistory(FrankaArm())
        first = history.add(observation())
        self.assertEqual((first.shape, first.dtype), ((STATE_SIZE,), np.float32))
        measured, target = first[9:].reshape(2, HISTORY, 10)
        np.testing.assert_allclose(measured, [[0] * 9 + [1]] * HISTORY, atol=1e-5)       # The past is the present
        np.testing.assert_allclose(target, [[0] * 9 + [-1]] * HISTORY, atol=1e-5)

        moved = HOME + np.array([0.02] + [0] * 6 + [1.0])                                # Turned about the base, closed
        state = history.add(observation(step=1, joints=moved, ahead=[0.01, 0, 0], closed=1.0))
        measured, target = state[9:].reshape(2, HISTORY, 10)
        np.testing.assert_allclose(measured[0], [0] * 10, atol=1e-5)
        np.testing.assert_allclose(target[0], [0.5] + [0] * 8 + [1], atol=1e-5)          # 1 cm ahead, closing
        before, now = (FrankaArm().hand(joints[:7]) for joints in (HOME, moved))
        for row, gripper in ((measured[1], 1), (target[1], -1)):                         # Where the hand was
            np.testing.assert_allclose(row[:3], now[1].T @ (before[0] - now[0]) / 0.02, atol=1e-5)
            turn = now[1].T @ before[1]
            np.testing.assert_allclose(row[3:9], (turn[:, :2] - np.eye(3)[:, :2]).ravel() / 0.1, atol=1e-5)
            self.assertEqual(row[9], gripper)

        history.reset()
        np.testing.assert_allclose(history.add(observation()), first, atol=1e-6)


@unittest.skipUnless(HAS_TORCH, "torch, torchvision or cv2 is not installed here")
class PolicyTests(unittest.TestCase):
    def test_wrist_image_is_grey_padded_and_square(self):
        import cv2
        from vision import grey_image
        jpeg = cv2.imencode(".jpg", np.full((720, 1280, 3), 200, np.uint8))[1].tobytes()
        grey = grey_image(jpeg)
        self.assertEqual((grey.shape, grey.dtype), ((224, 224), np.uint8))
        self.assertEqual(grey[:49].max(), 0)               # 224 x 126 view, so 49 black rows each side
        np.testing.assert_allclose(grey[51:173], 200, atol=2)
        with self.assertRaises((ValueError, cv2.error)):
            grey_image(b"broken")

    def test_untrained_policy_outputs_exactly_zero_but_can_learn(self):
        import torch
        from policy import Actor, choose_device, Policy
        policy = Policy(choose_device(), CONFIG)
        policy.reload()    # No weights yet
        grey = np.random.default_rng(0).integers(0, 255, (224, 224), np.uint8)
        state = np.ones(STATE_SIZE, np.float32)
        residual, feature = policy(grey, state)
        np.testing.assert_array_equal(residual, np.zeros(7))
        self.assertEqual(feature.shape, (512,))
        self.assertFalse(any(p.requires_grad for p in policy.encoder.parameters()))

        torch.nn.init.constant_(policy.actor.output.bias, 10.0)    # Every output at its maximum
        np.testing.assert_allclose(policy(grey, state)[0], np.append(MAX_STEP, 1), rtol=1e-6)

        actor = Actor()
        actor(torch.ones(2, 512), torch.ones(2, STATE_SIZE)).sum().backward()
        self.assertGreater(actor.output.weight.grad.abs().sum(), 0)

    def test_noise_holds_its_direction_and_does_not_drift(self):
        from policy import ExplorationNoise
        noise = ExplorationNoise(5.0, MAX_STEP, seed=0)
        steps = np.array([noise.step() for _ in range(15 * 120)])
        self.assertLessEqual(np.linalg.norm(steps[:, :3], axis=1).max(), 0.005 + 1e-12)
        self.assertLessEqual(np.linalg.norm(steps[:, 3:], axis=1).max(), np.radians(2) + 1e-12)
        path = np.cumsum(steps, axis=0)
        self.assertLess(np.linalg.norm(path[:, :3], axis=1).max(), 0.025)    # Two minutes
        turned = np.linalg.norm(np.diff(steps, axis=0), axis=1) > 1e-9
        self.assertGreaterEqual(np.diff(np.flatnonzero(turned)).min(), 3)
        self.assertFalse(ExplorationNoise(0.0, MAX_STEP).step().any())

    def test_weights_of_another_input_or_other_step_limits_are_refused(self):
        from policy import check_settings, fixed_settings
        settings = fixed_settings(CONFIG)
        check_settings({"settings": settings}, CONFIG)
        for saved in ({"settings": settings | {"max_step_mm": 3.0}}, {"settings": settings | {"state_size": 80}},
                      {"residual": {"max_step_mm": 5.0, "max_step_deg": 2.0}}):    # The last one: an old file
            with self.assertRaises(ValueError):
                check_settings(saved, CONFIG)


if __name__ == "__main__":
    unittest.main()
