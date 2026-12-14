"""Logging must preserve existing commands, return values and RPC counts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

import numpy as np

from diagnostics import TraceBackend,droid_delta


class DiagnosticsTests(unittest.TestCase):
    def test_read_only_wrapper_preserves_send(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'trace.jsonl'
            state={'joint_positions':[.1]*7,'joint_velocities':[0.]*7}
            result={'joint_position':[.18]*7}
            backend=SimpleNamespace(state=Mock(return_value=state),send=Mock(return_value=result))
            cfg={'skill':{},'paths':{'predictor_checkpoint':'predictor','vsa_checkpoint':'vsa'}}
            trace=TraceBackend(backend,path,cfg,False)
            self.assertIs(trace.state(),state)
            action=np.array([.4]*7+[.5]);original=action.copy()
            self.assertIs(trace.send(action,'droid'),result)
            trace.close_trace()
            self.assertEqual(backend.state.call_count,1);self.assertEqual(backend.send.call_count,1)
            np.testing.assert_array_equal(action,original)
            event=json.loads(path.read_text().splitlines()[-1])
            np.testing.assert_allclose(event['expected_droid_delta_rad'],[.08]*7)
            np.testing.assert_allclose(event['nuc_target_joint_position'],[.18]*7)

    def test_droid_scaling_is_global_and_excludes_gripper(self):
        np.testing.assert_allclose(droid_delta([2,-1,0,0,0,0,0,100]),[.2,-.1,0,0,0,0,0])


if __name__=='__main__':unittest.main()
