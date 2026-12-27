import importlib.util
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics import FrankaArm
from observation import FIELDS, STATE_SIZE, current_state, pack, unpack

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

    def test_current_pose_and_measured_opening(self):
        arm = FrankaArm()
        joints = HOME.copy()
        joints[7] = 0.25
        state = current_state(arm, observation(joints=joints), MAX_STEP)
        self.assertEqual((state.shape, state.dtype), ((17,), np.float32))
        position, matrix = arm.hand(joints[:7])
        np.testing.assert_allclose(state[:3], (position - [0.5, 0, 0.25]) / 0.2, atol=1e-6)
        np.testing.assert_allclose(state[3:9], matrix[:, :2].ravel(), atol=1e-6)
        self.assertEqual(state[9], 0.75)
        self.assertEqual(current_state(arm, observation(), MAX_STEP)[9], 1)
        self.assertEqual(current_state(arm, observation(joints=np.r_[HOME[:7], 1.0]), MAX_STEP)[9], 0)
        np.testing.assert_array_equal(current_state(arm, observation(joints=joints), MAX_STEP), state)


    def test_last_action_is_only_the_completed_step_including_applied_noise(self):
        arm = FrankaArm()
        obs = observation(step=3, closed=1.0)
        obs["total"] = MAX_STEP * [1.2, -0.5, 0.0, 0.1, -0.2, 0.3]
        obs["noise"] = MAX_STEP * 0.25
        obs["residual"] = MAX_STEP * 0.75
        state = current_state(arm, obs, MAX_STEP)
        np.testing.assert_allclose(state[10:], [1.2, -0.5, 0, 0.1, -0.2, 0.3, 1])
        self.assertEqual(state[9], 1)  # Measured open, commanded closed.
        obs["step"][0] = 0
        obs["closed"][0] = 0
        np.testing.assert_array_equal(current_state(arm, obs, MAX_STEP)[10:], [0]*6 + [-1])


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
        np.testing.assert_array_equal(residual, np.zeros((5, 7)))
        self.assertFalse(any(p.requires_grad for p in policy.encoder.parameters()))

        torch.nn.init.constant_(policy.actor.output.bias, 10.0)    # Every output at its maximum
        np.testing.assert_allclose(policy(rgb, state), np.tile(np.append(MAX_STEP, 1), (5, 1)), rtol=1e-6)

        actor = Actor()
        self.assertEqual(actor.layers[0].in_features, 529)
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
        for saved in ({"settings": settings | {"state_size": 10}},
                      {"settings": settings | {"max_step_mm": 3.0}}, {"settings": settings | {"state_size": 169}},
                      {"residual": {"max_step_mm": 5.0, "max_step_deg": 2.0}}):    # The last one: an old file
            with self.assertRaises(ValueError):
                check_settings(saved, CONFIG)


if __name__ == "__main__":
    unittest.main()
