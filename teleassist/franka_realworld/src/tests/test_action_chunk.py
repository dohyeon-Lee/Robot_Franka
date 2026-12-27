import unittest
from unittest.mock import Mock

import numpy as np

from action_chunk import ActionChunk


class ChunkTests(unittest.TestCase):
    def test_blends_only_aligned_motion_and_uses_new_gripper(self):
        a = np.arange(35, dtype=float).reshape(5, 7)
        b = a + 100
        predict = Mock(side_effect=[a, b])
        chunk = ActionChunk()
        out = np.array([chunk.next_action(step, predict) for step in range(6)])
        self.assertEqual(predict.call_count, 2)
        np.testing.assert_array_equal(out[:3], a[:3])
        np.testing.assert_allclose(out[3, :6], (20*a[3, :6] + 7*b[0, :6])/27)
        np.testing.assert_allclose(out[4, :6], (7*a[4, :6] + 20*b[1, :6])/27)
        np.testing.assert_array_equal(out[5], b[2])
        np.testing.assert_array_equal(out[3:, 6], b[:3, 6])

    def test_gap_restart_and_explicit_reset_clear_old_tail(self):
        chunk = ActionChunk()
        for step in (0, 1, 2, 4, 0):
            out = chunk.next_action(step, lambda: np.full((5, 7), step))
            np.testing.assert_array_equal(out, np.full(7, 4 if step == 4 else 0))
        chunk.reset()
        np.testing.assert_array_equal(chunk.next_action(1, lambda: np.ones((5, 7))), np.ones(7))

    def test_invalid_prediction_is_rejected(self):
        for bad in (np.zeros(7), np.full((5, 7), np.nan)):
            with self.assertRaises(ValueError):
                ActionChunk().next_action(0, lambda: bad)
