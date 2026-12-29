import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from delay import MAX_OFFSET_MM, PUSH_STEPS, PUSHES, WAIT_STEPS, Pushes
from report import delay_summary, reactions

CONFIG = {"control_hz": 15.0}


def session(delays, seed=0, tremor_mm=0.2):
    """Step records of a human who brings the robot back `delays` steps after each push began.
    delay None: does not react."""
    random = np.random.default_rng(seed)
    pushes, turn = Pushes(seed), Rotation.from_euler("xyz", [3.0, 0.2, 0.7])
    correction = np.array([1.5, 3, 5, 5, 3, 1.5, 1]) / 1000    # 20 mm in all
    offset, answer, records, planned, times = np.zeros(3), np.zeros(6), [], {}, iter(delays)
    while not pushes.finished:
        i = len(records)
        if answer.any() and not records[-1]["residual"].any():
            delay = next(times, None)
            if delay is not None:
                for k, size in enumerate(correction):
                    planned[i + delay + k] = -size * answer[:3] / np.linalg.norm(answer[:3])
        human = np.append(planned.get(i, np.zeros(3)) + random.normal(0, tremor_mm / 1000 / 2, 3), np.zeros(3))
        offset = offset + turn.apply(answer[:3])
        records.append({"step": [i], "residual_requested": answer, "residual": answer, "human": human,
                        "offset": offset})
        answer = pushes.next({"offset": offset, "target": np.append(np.zeros(3), turn.as_rotvec())})
    return {name: np.array([record[name] for record in records]) for name in records[0]}


class DelayTests(unittest.TestCase):
    def test_pushes_are_level_bounded_and_come_at_unequal_times(self):
        step = session([None] * PUSHES)
        starts = np.flatnonzero(np.diff(np.append(0, step["residual"].any(axis=1).astype(int))) == 1)
        self.assertEqual(len(starts), PUSHES)
        self.assertEqual(int(step["residual"].any(axis=1).sum()), PUSHES * PUSH_STEPS)
        self.assertGreater(len(set(np.diff(starts))), 10)
        self.assertGreaterEqual(np.diff(starts).min(), WAIT_STEPS[0])
        np.testing.assert_allclose(np.linalg.norm(step["residual"], axis=1).max(), 0.005)
        np.testing.assert_allclose(step["offset"][:, 2], 0, atol=1e-12)
        self.assertLessEqual(np.linalg.norm(step["offset"], axis=1).max(), MAX_OFFSET_MM / 1000 + 1e-9)

    def test_known_delays_are_found(self):
        delays = [5, 6, 7, 6, 8] * (PUSHES // 5)
        found = reactions(session(delays))
        self.assertEqual([onset for onset, _ in found], delays[:len(found)])
        self.assertGreaterEqual(len(found), PUSHES - 1)
        text = "\n".join(delay_summary(session(delays), CONFIG))
        self.assertIn("중앙값 6 step (400 ms)", text)
        self.assertIn("correction_steps: [5, 7]", text)

    def test_missing_early_and_unsteady_reactions_do_not_count(self):
        delays = [6] * PUSHES
        delays[3], delays[4] = None, 1
        found = reactions(session(delays))
        self.assertEqual([i for i, result in enumerate(found) if result is None], [3, 4])
        self.assertIn("계산하지 않음", delay_summary(session([None] * PUSHES), CONFIG)[0])
        still = {name: values[:60] for name, values in session(delays).items()}
        self.assertEqual(reactions(still), [])    # Stopped before the first push

    def test_a_push_during_which_following_stopped_is_left_out(self):
        step = session([6] * PUSHES)
        first = np.flatnonzero(step["residual"].any(axis=1))[0]
        step["step"][first + 10:] -= first + 10
        self.assertLess(len(reactions(step)), PUSHES)
        self.assertEqual({onset for onset, _ in reactions(step)}, {6})


if __name__ == "__main__":
    unittest.main()
