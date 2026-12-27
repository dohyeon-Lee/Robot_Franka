import unittest

from gripper import HOLD_STEPS, SAME_MOMENT_STEPS, Gripper


class GripperTests(unittest.TestCase):
    def setUp(self):
        self.gripper = Gripper()
        self.gripper.pulled(0.0)

    def policy(self, wish, steps=20):
        return sum(self.gripper.policy_step(wish) for _ in range(steps))

    def pull(self):
        """One full pull and release."""
        pulls = [self.gripper.pulled(trigger) for trigger in (0.5, 1.0, 0.94, 1.0, 1.0, 0.0)]
        self.assertEqual(sum(pulls), 1)
        return self.gripper.human_toggle()

    def test_a_pull_always_means_the_other_way_round(self):
        self.assertTrue(self.pull() and self.gripper.closed)
        self.assertTrue(self.pull() and not self.gripper.closed)
        self.policy(-1.0)
        self.policy(1.0)                          # The policy closed it
        self.assertTrue(self.gripper.closed)
        self.assertTrue(self.pull() and not self.gripper.closed)

    def test_a_trigger_held_at_the_start_does_nothing(self):
        gripper = Gripper()
        self.assertFalse(gripper.pulled(1.0))
        gripper.pulled(0.0)
        self.assertTrue(gripper.pulled(1.0))

    def test_policy_has_to_be_sure_for_a_few_steps(self):
        for _ in range(5):
            self.assertEqual(self.policy(1.0, HOLD_STEPS - 1), 0)
            self.policy(0.1, 1)
        self.assertEqual(self.policy(1.0, HOLD_STEPS), 1)
        self.assertTrue(self.gripper.closed)

    def test_policy_cannot_undo_the_human_before_agreeing_once(self):
        self.policy(1.0)
        self.pull()
        self.assertEqual(self.policy(1.0), 0)     # Insists on closing
        self.assertEqual(self.policy(0.0), 0)     # No opinion is not agreement
        self.assertEqual(self.policy(1.0), 0)
        self.policy(-1.0, 1)
        self.assertEqual(self.policy(1.0), 1)

    def test_human_and_policy_closing_at_the_same_moment_is_not_an_opening(self):
        self.policy(1.0, HOLD_STEPS)
        self.assertFalse(self.pull())
        self.assertTrue(self.gripper.closed)
        self.policy(1.0, SAME_MOMENT_STEPS + 1)
        self.assertTrue(self.pull())
        self.assertFalse(self.gripper.closed)


if __name__ == "__main__":
    unittest.main()
