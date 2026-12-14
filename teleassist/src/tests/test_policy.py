import importlib.util
import unittest

import numpy as np

from kinematics import FrankaArm
from observation import STATE_SIZE, StateHistory, pack, unpack

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "cv2"))
HOME = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0, 0.0])


def observation(step=0, lag=0.0):
    return unpack(pack(step=step, joints=HOME, command=HOME + lag, ee_pose=[0.4, 0, 0.5, 3.1, 0, 0],
                       offset=np.zeros(3), human_motion=np.zeros(3), residual=np.zeros(3)))


class ObservationTests(unittest.TestCase):
    def test_message_keeps_every_field(self):
        values = observation(step=7, lag=0.01)
        self.assertEqual(values["step"][0], 7)
        np.testing.assert_allclose(values["command"], HOME + 0.01)
        np.testing.assert_allclose(values["ee_pose"], [0.4, 0, 0.5, 3.1, 0, 0])

    def test_history_shows_the_lag_oldest_first_and_restarts(self):
        history = StateHistory(FrankaArm())
        history.add(observation())
        state = history.add(observation(step=1, lag=0.05))
        self.assertEqual(state.shape, (STATE_SIZE,))
        self.assertEqual(state.dtype, np.float32)
        lags = state[:80].reshape(5, 16)[:, 8]
        np.testing.assert_allclose(lags, [0, 0, 0, 0, 1], atol=1e-6)
        history.reset()
        np.testing.assert_allclose(history.add(observation(lag=0.05))[:80].reshape(5, 16)[:, 8], 1, atol=1e-6)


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
        config = {"residual": {"max_step_mm": 5.0, "max_offset_mm": 50.0}, "learning": {"folder": "/nonexistent"}}
        policy = Policy(choose_device(), config)
        policy.reload()    # No weights yet
        grey = np.random.default_rng(0).integers(0, 255, (224, 224), np.uint8)
        state = np.ones(STATE_SIZE, np.float32)
        residual, feature = policy(grey, state)
        np.testing.assert_array_equal(residual, np.zeros(3))
        self.assertEqual(feature.shape, (512,))
        self.assertFalse(any(p.requires_grad for p in policy.encoder.parameters()))

        torch.nn.init.constant_(policy.actor.output.bias, 10.0)    # Every axis at its maximum
        self.assertAlmostEqual(np.linalg.norm(policy(grey, state)[0]), 0.005, places=6)

        actor = Actor()
        actor(torch.ones(2, 512), torch.ones(2, STATE_SIZE)).sum().backward()
        self.assertGreater(actor.output.weight.grad.abs().sum(), 0)

    def test_noise_holds_its_direction_and_does_not_drift(self):
        from policy import ExplorationNoise
        noise = ExplorationNoise(0.005, max_step_m=0.005, seed=0)
        steps = np.array([noise.step() for _ in range(15 * 120)])
        self.assertLessEqual(np.linalg.norm(steps, axis=1).max(), 0.005 + 1e-12)
        path = np.cumsum(steps, axis=0)
        self.assertLess(np.linalg.norm(path, axis=1).max(), 0.025)    # Two minutes, below the 30 mm limit
        turned = np.linalg.norm(np.diff(steps, axis=0), axis=1) > 1e-9
        self.assertGreaterEqual(np.diff(np.flatnonzero(turned)).min(), 3)
        self.assertFalse(ExplorationNoise(0.0, 0.005).step().any())


if __name__ == "__main__":
    unittest.main()
