"""Consecutive evidence must not leak across low probabilities or skill starts."""
import unittest
from torch import nn

from termination import consecutive_runtime


class OriginalRuntime(nn.Module):
    def __init__(self):
        super().__init__()
        self.end_threshold=.9
        self.min_skill_steps=5
        self._executed_skill_steps=[5]
        self.reset()

    def reset(self):pass
    def _start_skill(self,index,codes):return codes[index]
    def _terminator_fired(self,progress,probability):return probability>=self.end_threshold


class ConsecutiveTerminationTests(unittest.TestCase):
    def runtime(self,n):
        return consecutive_runtime(OriginalRuntime)(termination_consecutive_steps=n)

    def test_one_is_exact_original_decision(self):
        r=self.runtime(1)
        for executed in [0,5]:
            r._executed_skill_steps=[executed]
            for p in [.89,.9,.99,float('nan')]:
                self.assertEqual(r._terminator_fired(0,p),OriginalRuntime._terminator_fired(r,0,p))

    def test_requires_consecutive_high_checks_and_keeps_raw_probabilities(self):
        r=self.runtime(3)
        probabilities=[.95,.99,.89,.99,.9,.98]
        self.assertEqual([r._terminator_fired(0,p) for p in probabilities],
                         [False,False,False,False,False,True])
        self.assertEqual(probabilities,[.95,.99,.89,.99,.9,.98])

    def test_minimum_dwell_does_not_accumulate_early_evidence(self):
        r=self.runtime(2)
        r._executed_skill_steps=[4]
        self.assertFalse(r._terminator_fired(0,.99))
        self.assertEqual(r.termination_streak,0)
        r._executed_skill_steps=[5]
        self.assertFalse(r._terminator_fired(0,.99))
        self.assertTrue(r._terminator_fired(0,.99))

    def test_new_skill_same_code_and_rollout_reset_clear_streak(self):
        r=self.runtime(2)
        self.assertFalse(r._terminator_fired(0,.99))
        self.assertEqual(r._start_skill(0,[18]),18)
        self.assertFalse(r._terminator_fired(0,.99))
        r.reset()
        self.assertFalse(r._terminator_fired(0,.99))

    def test_nonfinite_evidence_breaks_streak(self):
        r=self.runtime(2)
        for value in [float('nan'),float('inf')]:
            self.assertFalse(r._terminator_fired(0,.99))
            self.assertFalse(r._terminator_fired(0,value))
            self.assertEqual(r.termination_streak,0)

    def test_invalid_lengths_are_rejected(self):
        for n in [0,-1,True,1.5,'3']:
            with self.assertRaises(ValueError):self.runtime(n)


if __name__=='__main__':unittest.main()
