import unittest

import numpy as np

from kinematics import FrankaArm

READY = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])


class KinematicsTests(unittest.TestCase):
    def setUp(self):
        self.arm = FrankaArm()

    def test_flange_matches_the_published_franka_ready_pose(self):
        _, flange = self.arm.joint_frames(READY)
        np.testing.assert_allclose(flange[:3, 3], [0.3069, 0.0, 0.5903], atol=2e-4)

    def test_hand_is_the_pad_centre_in_front_of_the_flange(self):
        _, flange = self.arm.joint_frames(READY)
        position, rotation = self.arm.hand(READY)
        np.testing.assert_allclose(position, flange[:3, 3] + 0.15 * flange[:3, 2], atol=1e-12)
        np.testing.assert_allclose(rotation, flange[:3, :3], atol=1e-12)

    def test_jacobian_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        tool = np.array([0.02, -0.01, 0.15, 1.0])   # Any point fixed to the flange
        for _ in range(20):
            q = rng.uniform(self.arm.lower, self.arm.upper)
            pose = self.arm.joint_frames(q)[1]
            jacobian = self.arm.jacobian(q, (pose @ tool)[:3])
            for joint in range(7):
                delta = np.eye(7)[joint] * 1e-6
                after, before = (self.arm.joint_frames(q + s * delta)[1] for s in (1, -1))
                linear = ((after - before) @ tool)[:3] / 2e-6
                spin = (after - before)[:3, :3] @ pose[:3, :3].T / 2e-6
                angular = [spin[2, 1], spin[0, 2], spin[1, 0]]
                np.testing.assert_allclose(jacobian[:, joint], [*linear, *angular], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
