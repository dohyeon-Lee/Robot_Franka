import importlib.util
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import FrankaArm
from observation import FIELDS, STATE_SIZE, StateHistory, pack, unpack

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "cv2"))
HOME = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0, 0.0])
MAX_STEP = np.array([0.005] * 3 + [np.radians(2.0)] * 3)
CONFIG = {"residual": {"max_step_mm": 5.0, "max_step_deg": 2.0}, 
          "learning": {"folder": "/nonexistent", "correction_steps": [5, 7], "present_first": False}}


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

    def test_first_state_is_a_still_hand(self):
        arm = FrankaArm()
        joints = HOME.copy()
        joints[7] = 0.25
        first = observation(joints=joints, closed=1.0)
        first["total"] = MAX_STEP * 0.5    # Meaningless in the first step
        state = StateHistory(arm, MAX_STEP).add(first)
        self.assertEqual((state.shape, state.dtype), ((145,), np.float32))
        position, matrix = arm.hand(joints[:7])
        np.testing.assert_allclose(state[:3], (position - [0.5, 0, 0.25]) / 0.2, atol=1e-6)
        np.testing.assert_allclose(state[3:9], matrix[:, :2].ravel(), atol=1e-6)
        np.testing.assert_allclose(state[9:89].reshape(8, 10), [[0] * 9 + [0.75]] * 8, atol=1e-6)
        np.testing.assert_array_equal(state[89:].reshape(8, 7), [[0] * 6 + [1]] * 8)    # Measured open, commanded closed

    def test_history_is_newest_first_and_includes_applied_noise(self):
        arm = FrankaArm()
        history = StateHistory(arm, MAX_STEP)
        hands = []
        for step in range(12):
            joints = HOME.copy()
            joints[0], joints[3], joints[7] = 0.01 * step, HOME[3] + 0.02 * step, step / 20
            obs = observation(step=step, joints=joints, closed=step % 2)
            obs["total"] = MAX_STEP * step / 10
            obs["noise"] = MAX_STEP * 0.25
            hands.append(arm.hand(joints[:7]))
            state = history.add(obs)
        position, matrix = hands[-1]
        for k, seen in enumerate(state[9:89].reshape(8, 10)):
            earlier, turned = hands[11 - k]
            np.testing.assert_allclose(seen[:3] * 0.02, matrix.T @ (earlier - position), atol=1e-6)
            np.testing.assert_allclose(seen[3:9].reshape(3, 2) * 0.1, (matrix.T @ turned - np.eye(3))[:, :2], atol=1e-6)
            self.assertAlmostEqual(seen[9], 1 - (11 - k) / 20, places=6)
        for k, action in enumerate(state[89:].reshape(8, 7)):
            np.testing.assert_allclose(action, [(11 - k) / 10] * 6 + [2 * ((11 - k) % 2) - 1], atol=1e-6)

    def test_a_missed_step_or_a_new_following_session_clears_the_history(self):
        for following in (0, 7):
            history = StateHistory(FrankaArm(), MAX_STEP)
            for step in range(5):
                obs = observation(step=step, closed=1.0)
                obs["total"] = MAX_STEP
                history.add(obs)
            obs = observation(step=following)
            obs["total"] = MAX_STEP * 0.5
            actions = history.add(obs)[89:].reshape(8, 7)
            np.testing.assert_allclose(actions[0], [0.5 if following else 0] * 6 + [-1])
            np.testing.assert_array_equal(actions[1:], [[0] * 6 + [-1]] * 7)


@unittest.skipUnless(HAS_TORCH, "torch, torchvision or cv2 is not installed here")
class PolicyTests(unittest.TestCase):
    def test_wrist_image_preserves_rgb_and_aspect(self):
        import cv2
        from wrist_image import rgb_image
        bgr = np.full((720, 1280, 3), [12, 80, 200], np.uint8)
        rgb = rgb_image(cv2.imencode(".jpg", bgr)[1].tobytes())
        self.assertEqual((rgb.shape, rgb.dtype), ((180, 320, 3), np.uint8))
        np.testing.assert_allclose(rgb, np.full_like(rgb, [200, 80, 12]), atol=2)
        with self.assertRaises((ValueError, cv2.error)):
            rgb_image(b"broken")

    def test_untrained_policy_outputs_exactly_zero_but_can_learn(self):
        import torch
        from policy import Actor, choose_device, Policy
        policy = Policy(choose_device(), CONFIG)
        policy.reload()    # No weights yet
        rgb = np.random.default_rng(0).integers(0, 255, (180, 320, 3), np.uint8)
        state = np.ones(STATE_SIZE, np.float32)
        residual = policy(rgb, state)
        np.testing.assert_array_equal(residual, np.zeros(7))
        self.assertFalse(any(p.requires_grad for p in policy.encoder.parameters()))

        torch.nn.init.constant_(policy.actor.output.bias, 10.0)    # Every output at its maximum
        np.testing.assert_allclose(policy(rgb, state), np.append(MAX_STEP, 1), rtol=1e-6)

        actor = Actor()
        self.assertEqual(actor.layers[0].in_features, 657)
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
        for changed in ({"state_size": 10}, {"correction_steps": [7, 9]}, {"present_first": True}, {"max_step_mm": 3.0}):
            with self.assertRaises(ValueError):
                check_settings({"settings": settings | changed}, CONFIG)
        with self.assertRaises(ValueError):
            check_settings({}, CONFIG)


if __name__ == "__main__":
    unittest.main()
