import unittest

import numpy as np

from kinematics import FrankaArm
from residual import MAX_JOINT_OFFSET_RAD, MAX_JOINT_STEP_RAD, ResidualOffset

HOME = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0])


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.arm = FrankaArm()
        self.offset = ResidualOffset(self.arm, max_step_m=0.003, max_offset_m=0.03)

    def pose(self, q):
        return self.arm.joint_frames(q)[1]

    def move(self, dx, steps=1):
        for _ in range(steps):
            q = HOME + self.offset.b
            applied = self.offset.step(np.array(dx), self.arm.jacobian(q, self.pose(q)[:3, 3]))
        return applied

    def test_zero_residual_passes_the_human_command_through_exactly(self):
        self.move([0, 0, 0], steps=10)
        np.testing.assert_array_equal(self.offset.command(HOME), HOME)

    def test_step_moves_the_end_effector_and_keeps_its_orientation(self):
        for dx in np.eye(3) * 0.003:
            self.offset.reset()
            self.move(dx)
            before, after = self.pose(HOME), self.pose(self.offset.command(HOME))
            np.testing.assert_allclose(after[:3, 3] - before[:3, 3], dx, atol=1e-4)
            np.testing.assert_allclose(after[:3, :3], before[:3, :3], atol=1e-3)

    def test_offset_stays_when_the_residual_stops_and_the_human_moves(self):
        self.move([0.003, 0, 0], steps=5)
        for progress in np.linspace(0, 6 * np.pi, 600):    # Large arm motion, 40 s
            human = HOME + 0.4 * np.sin(progress * np.array([1, 0.7, 1.3, 0.9, 1.1, 0.8, 0.6]))
            robot = human + self.offset.b
            self.offset.step(np.zeros(3), self.arm.jacobian(robot, self.pose(robot)[:3, 3]))
            before, after = self.pose(human), self.pose(human + self.offset.b)
            np.testing.assert_allclose(after[:3, 3] - before[:3, 3], [0.015, 0, 0], atol=0.0015)
            np.testing.assert_allclose(after[:3, :3], before[:3, :3], atol=0.01)

    def test_single_step_and_total_distance_are_limited(self):
        self.assertLess(np.linalg.norm(self.move([1.0, 0, 0])), 0.00301)
        self.move([1.0, 0, 0], steps=50)
        moved = self.pose(HOME + self.offset.b)[:3, 3] - self.pose(HOME)[:3, 3]
        self.assertAlmostEqual(np.linalg.norm(moved), 0.03, delta=0.001)

    def test_residual_can_come_back_from_the_distance_limit(self):
        self.move([0.003, 0, 0], steps=50)
        np.testing.assert_allclose(self.move([-0.003, 0, 0]), [-0.003, 0, 0], atol=1e-4)

    def test_joint_changes_stay_bounded_in_random_and_singular_poses(self):
        rng = np.random.default_rng(0)
        poses = [np.zeros(7), *rng.uniform(self.arm.lower, self.arm.upper, (200, 7))]
        for q in poses:
            before = self.offset.b.copy()
            jacobian = self.arm.jacobian(q, self.pose(q)[:3, 3])
            self.offset.step(rng.normal(size=3), jacobian)
            self.assertLessEqual(np.abs(self.offset.b - before).max(), MAX_JOINT_STEP_RAD + 1e-12)
            self.assertLessEqual(np.abs(self.offset.b).max(), MAX_JOINT_OFFSET_RAD)

    def test_residual_cannot_cross_a_joint_limit_but_never_alters_the_human(self):
        self.offset.b = np.full(7, 0.1)
        near = self.arm.upper - 0.05
        np.testing.assert_allclose(self.offset.command(near), self.arm.upper)
        beyond = self.arm.upper + 0.02
        np.testing.assert_allclose(self.offset.command(beyond), beyond)


if __name__ == "__main__":
    unittest.main()
