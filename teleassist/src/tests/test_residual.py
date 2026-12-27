import unittest

import numpy as np

from kinematics import FrankaArm
from residual import MAX_JOINT_OFFSET, MAX_JOINT_SPEED, HandOffset, rotation_vector

HOME = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0])
WORKSPACE = [[0.3, 0.75], [-0.35, 0.35], [0.05, 0.6]]
TICK = 1 / 15


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.arm = FrankaArm()
        self.offset = HandOffset(self.arm, 0.005, np.radians(2), WORKSPACE)

    def move(self, residual, steps=1, q=HOME):
        for _ in range(steps):
            applied = self.offset.step(np.array(residual, float), q)
            command = self.offset.command(q, TICK)
        return applied, command

    def settle(self, q=HOME):
        for _ in range(40):
            command = self.offset.command(q, TICK)
        return command

    def assert_at_target(self, command, q=HOME):
        (hand, rotation), (wanted, wanted_rotation) = self.arm.hand(command), self.offset.target(q)
        np.testing.assert_allclose(hand, wanted, atol=1e-4)
        self.assertLess(np.linalg.norm(rotation_vector(rotation @ wanted_rotation.T)), 1e-3)

    def test_without_a_residual_the_human_command_is_exactly_unchanged(self):
        random = np.random.default_rng(0)
        for _ in range(50):
            q = random.uniform(self.arm.lower - 0.05, self.arm.upper + 0.05)
            applied, command = self.move(np.zeros(6), q=q)
            np.testing.assert_array_equal(applied, 0)
            np.testing.assert_array_equal(command, q)

    def test_each_axis_moves_in_the_hand_frame_about_the_finger_pads(self):
        start, rotation = self.arm.hand(HOME)
        for axis in range(6):
            self.offset.reset()
            residual = np.eye(6)[axis] * (0.005 if axis < 3 else np.radians(2))
            applied, _ = self.move(residual)
            np.testing.assert_allclose(applied, residual, atol=1e-9)
            hand, turned = self.arm.hand(self.settle())
            np.testing.assert_allclose(rotation.T @ (hand - start), residual[:3], atol=2e-5)
            np.testing.assert_allclose(rotation_vector(rotation.T @ turned), residual[3:], atol=2e-5)

    def test_large_offset_stays_exact_while_the_human_moves(self):
        self.move([0, 0.005, 0, 0, 0, np.radians(1)], steps=30)    # 15 cm and 30 degrees
        for progress in np.linspace(0, 4 * np.pi, 400):
            human = HOME + 0.15 * np.sin(progress * np.array([1, 0.7, 1.3, 0.9, 1.1, 0.8, 0.6]))
            command = self.offset.command(human, TICK)
        self.assert_at_target(self.settle(human), human)

    def test_human_motion_keeps_its_direction_under_a_large_turn(self):
        self.move([0, 0, 0, 0, 0, np.radians(2)], steps=45)        # 90 degrees
        before = self.arm.hand(self.settle())
        human = HOME + np.array([0.05, 0.03, 0, 0, 0, 0.04, 0])
        after = self.arm.hand(self.settle(human))
        gello_before, gello_after = self.arm.hand(HOME), self.arm.hand(human)
        np.testing.assert_allclose(after[0] - before[0], gello_after[0] - gello_before[0], atol=2e-4)
        np.testing.assert_allclose(after[1] @ before[1].T, gello_after[1] @ gello_before[1].T, atol=2e-3)

    def test_one_step_is_limited(self):
        applied, _ = self.move([1, 1, 0, 0, 2, 0])
        self.assertAlmostEqual(np.linalg.norm(applied[:3]), 0.005)
        self.assertAlmostEqual(np.linalg.norm(applied[3:]), np.radians(2))

    def test_workspace_stops_the_residual_but_not_the_human(self):
        down = [0, 0, 0.005, 0, 0, 0]                              # The hand points down at HOME
        _, command = self.move(down, steps=200)
        self.assertAlmostEqual(self.arm.hand(command)[0][2], 0.05, delta=1e-3)
        applied, _ = self.move([0, 0, -0.005, 0, 0, 0])            # It can come back at once
        np.testing.assert_allclose(applied[:3], [0, 0, -0.005], atol=1e-6)
        self.move(down, steps=3)
        lower = HOME + self.arm.jacobian(HOME, self.arm.hand(HOME)[0])[2] * -0.05
        before, now = self.offset.target(HOME)[0][2], self.offset.target(lower)[0][2]
        self.assertLess(now, before - 0.01)                        # The human goes below it
        self.move(np.zeros(6), q=lower)
        self.assertAlmostEqual(self.offset.target(lower)[0][2], now)

    def test_random_residuals_stay_bounded_and_follow_the_target(self):
        random = np.random.default_rng(1)
        for _ in range(5):
            self.offset.reset()
            direction = random.normal(size=6) * ([0.005] * 3 + [np.radians(2)] * 3)
            previous = np.zeros(7)
            for _ in range(200):
                self.move(direction)
                self.assertLessEqual(np.abs(self.offset.b - previous).max(), MAX_JOINT_SPEED * TICK + 1e-9)
                previous = self.offset.b.copy()
            self.assertLessEqual(np.abs(self.offset.b).max(), MAX_JOINT_OFFSET + 0.05)
            (hand, _), (wanted, _) = self.arm.hand(self.settle()), self.offset.target(HOME)
            self.assertLess(np.linalg.norm(hand - wanted), 0.003)
            self.assertTrue(self.move(-direction)[0].any())        # Never stuck

    def test_joint_limits_apply_to_the_residual_only(self):
        beyond = self.arm.upper + 0.02
        self.offset.b = np.full(7, 0.1)
        self.assertTrue((self.offset.command(beyond, 0.0) <= beyond).all())


if __name__ == "__main__":
    unittest.main()
