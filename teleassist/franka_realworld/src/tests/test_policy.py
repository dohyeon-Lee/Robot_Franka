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
    def test_policy_pixels_keep_only_the_center_square(self):
        from wrist_image import policy_pixels
        # Four 360x360 quadrants should each occupy exactly 64x64 pixels.
        bgr = np.zeros((720, 1280, 3), np.uint8)
        colors = np.array([[[1, 2, 3], [40, 50, 60]],
                           [[70, 80, 90], [200, 210, 220]]], np.uint8)
        bgr[:, 280:1000] = colors.repeat(360, axis=0).repeat(360, axis=1)
        expected = colors[:, :, ::-1].repeat(64, axis=0).repeat(64, axis=1)
        np.testing.assert_array_equal(policy_pixels(bgr), expected)
        np.testing.assert_array_equal(policy_pixels(bgr.transpose(1, 0, 2)), expected.transpose(1, 0, 2))

    def test_wrist_image_is_rgb_in_the_size_of_the_policy_input(self):
        import cv2
        from wrist_image import rgb_image
        bgr = np.full((720, 1280, 3), [12, 80, 200], np.uint8)
        rgb = rgb_image(cv2.imencode(".jpg", bgr)[1].tobytes())
        self.assertEqual((rgb.shape, rgb.dtype), ((128, 128, 3), np.uint8))
        np.testing.assert_allclose(rgb, np.full_like(rgb, [200, 80, 12]), atol=2)
        with self.assertRaises((ValueError, cv2.error)):
            rgb_image(b"broken")

    def test_policy_stays_at_zero_until_it_has_learned_enough(self):
        from diffusion import EXECUTE
        from policy import MIN_UPDATES, choose_device, Policy
        policy = Policy(choose_device(), CONFIG)
        policy.reload()    # No weights yet
        rgb = np.random.default_rng(0).integers(0, 255, (128, 128, 3), np.uint8)
        state = np.ones(STATE_SIZE, np.float32)
        for updates in (0, MIN_UPDATES - 1):
            policy.updates = updates
            np.testing.assert_array_equal(policy(rgb, state), np.zeros((EXECUTE, 7)))
        policy.updates = MIN_UPDATES
        plan = policy(rgb, state, last=np.zeros(7))
        self.assertTrue(plan.any())
        self.assertTrue((np.abs(plan) <= 2 * np.append(MAX_STEP, 1)).all())
        self.assertFalse(any(p.requires_grad for p in policy.encoder.parameters()))

    def test_model_has_the_size_of_live_imitation(self):
        import torch
        from policy import build_model
        encoder, denoiser, _ = build_model("cpu", CONFIG)
        convolutions = sum(p.numel() for p in encoder.parameters() if p.ndim == 4)
        self.assertEqual(convolutions, 21_267_648)    # As in torchvision.models.resnet34
        self.assertEqual(denoiser.input.in_features, 5 * 7 + 512 + STATE_SIZE + 256)
        feature = encoder(torch.randint(256, (2, 128, 128, 3), dtype=torch.uint8), jitter=True)
        self.assertEqual(feature.shape, (2, 512))
        self.assertLessEqual(feature.abs().max(), 1)

    def test_colour_jitter_keeps_the_picture_and_differs_between_images(self):
        import torch
        from vision import colour_jitter
        image = torch.rand(1, 8, 8, 3).expand(3, -1, -1, -1)
        torch.testing.assert_close(colour_jitter(image, 0, 0, 0, 0), image, atol=1e-5, rtol=0)
        changed = colour_jitter(image)
        self.assertLess((changed - image).abs().mean(), 0.15)
        self.assertGreater((changed[0] - changed[1]).abs().mean(), 1e-3)

    def test_the_chosen_plan_is_smooth_and_keeps_the_gripper(self):
        from diffusion import EXECUTE, HORIZON, choose
        steady = np.full((HORIZON, 7), 0.5)
        jerk = steady * np.where(np.arange(HORIZON) % 2, 3, -3)[:, None]
        np.testing.assert_allclose(choose(np.stack([jerk, steady]), np.full(6, 0.5)), steady[:EXECUTE], atol=1e-9)
        random = np.random.default_rng(0).uniform(-1, 1, (1, HORIZON, 7))
        plan = choose(random, np.zeros(6))
        np.testing.assert_array_equal(plan[:, 6], random[0, :EXECUTE, 6])
        self.assertLess(np.abs(np.diff(plan[:, :6], n=3, axis=0)).max(),    # A cubic path
                        np.abs(np.diff(random[0, :EXECUTE, :6], n=3, axis=0)).max())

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
