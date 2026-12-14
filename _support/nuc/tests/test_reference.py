import io
import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import JointReference


class ReferenceTests(unittest.TestCase):
    def test_constant_step_matches_analytic_response_without_overshoot(self):
        reference = torch.jit.script(JointReference(torch.zeros(7), 1000, 0.02))
        target = torch.ones(7)
        previous = 0.0
        for i in range(1, 301):
            position, velocity = reference(target, True)
            ratio = i * 0.001 / 0.02
            expected = 1.0 - math.exp(-ratio) * (1.0 + ratio + ratio * ratio * 0.5)
            self.assertAlmostEqual(float(position[0]), expected, places=6)
            self.assertGreaterEqual(float(position[0]), previous)
            self.assertLessEqual(float(position[0]), 1.0)
            self.assertGreaterEqual(float(velocity[0]), 0.0)
            previous = float(position[0])

    def test_retarget_preserves_progress_and_velocity(self):
        reference = JointReference(torch.zeros(7), 1000, 0.02)
        for _ in range(50):
            position, velocity = reference(torch.ones(7) * 0.1, True)
        old_position, old_velocity = position.clone(), velocity.clone()
        position, velocity = reference(torch.ones(7) * 0.11, True)
        self.assertGreater(float(position[0]), float(old_position[0]))
        self.assertGreater(float(velocity[0]), float(old_velocity[0]) * 0.9)
        self.assertLess(float(position[0] - old_position[0]), 0.003)

    def test_off_bypasses_exactly_and_on_does_not_replay_old_target(self):
        reference = torch.jit.script(JointReference(torch.zeros(7), 1000, 0.02))
        for _ in range(50):
            reference(torch.ones(7), True)
        target = torch.tensor([0.1, -0.2, 0.3, -2.5, 0.0, 1.8, -0.4])
        position, velocity = reference(target, False)
        self.assertTrue(torch.equal(position, target))
        self.assertTrue(torch.equal(velocity, torch.zeros(7)))
        position, velocity = reference(target, True)
        self.assertTrue(torch.equal(position, target))
        self.assertTrue(torch.allclose(velocity, torch.zeros(7), atol=1e-12))

    def test_torchscript_round_trip_and_bounds_under_changing_targets(self):
        scripted = torch.jit.script(JointReference(torch.zeros(7), 1000, 0.02))
        data = io.BytesIO()
        torch.jit.save(scripted, data)
        data.seek(0)
        reference = torch.jit.load(data)
        for i in range(1000):
            target = torch.ones(7) * (0.2 if (i // 50) % 2 else -0.1)
            position, velocity = reference(target, True)
            self.assertTrue(bool(torch.isfinite(velocity).all()))
            self.assertGreaterEqual(float(position.min()), -0.1 - 1e-7)
            self.assertLessEqual(float(position.max()), 0.2 + 1e-7)

    def test_invalid_settings(self):
        for hz, tau in [(0, 0.02), (float('nan'), 0.02), (1000, 0), (1000, float('nan'))]:
            with self.assertRaises(ValueError):
                JointReference(torch.zeros(7), hz, tau)

    def test_blocked_arm_bounds_target_and_all_filter_memory(self):
        for smoothing in [True, False]:
            reference = torch.jit.script(JointReference(torch.zeros(7),1000,0.02,0.1))
            actual=torch.zeros(7)
            for _ in range(250):
                position,velocity=reference(torch.ones(7)*3,smoothing,actual)
                self.assertLessEqual(float(position.abs().max()),0.100001)
            for tensor in [reference.stage1,reference.stage2,reference.position]:
                self.assertLessEqual(float(tensor.abs().max()),0.100001)
            # Return the request to the measured pose: there is no large hidden goal.
            for _ in range(300):position,velocity=reference(actual,smoothing,actual)
            self.assertLess(float(position.abs().max()),0.00001)

    def test_measured_pose_changes_keep_every_reference_inside_bound(self):
        reference=torch.jit.script(JointReference(torch.zeros(7),1000,0.02,0.1))
        for i in range(400):
            actual=torch.ones(7)*(-0.25 if i<200 else 0.3)
            position,velocity=reference(torch.ones(7)*2,True,actual)
            self.assertTrue(torch.all((position-actual).abs()<=0.100001))
            self.assertTrue(bool(torch.isfinite(velocity).all()))

    def test_disabled_limit_exactly_matches_original_reference(self):
        original=JointReference(torch.zeros(7),1000,0.02)
        limited=JointReference(torch.zeros(7),1000,0.02,0.1)
        for i in range(200):
            target=torch.ones(7)*i*0.01
            for a,b in zip(original(target,True),limited(target,True,torch.zeros(7),False)):
                self.assertTrue(torch.equal(a,b))

    def test_enabled_limit_requires_actual_pose_and_valid_configuration(self):
        reference=torch.jit.script(JointReference(torch.zeros(7),1000,0.02,0.1))
        with self.assertRaises(Exception):reference(torch.ones(7),True)
        for limit in [-0.1,float('nan'),0.31]:
            with self.assertRaises(ValueError):JointReference(torch.zeros(7),1000,0.02,limit)


if __name__ == '__main__':
    unittest.main()
