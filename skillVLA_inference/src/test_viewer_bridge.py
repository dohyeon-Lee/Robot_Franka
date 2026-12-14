"""Use calibration only when its publication stamp matches the external image."""
import json
import threading
from types import SimpleNamespace
import unittest

from robot_bridge import node_class


class ExistingNode:
    def __init__(self):
        self._lock=threading.Lock();self._exterior_image=None;self._wrist_image=None
        self._running=False;self._episode_count=0;self._current_step=0;self._max_timesteps=3000
        self._last_episode_error=None;self._exterior_cam='side_view_1_left'


class ViewerBridgeTests(unittest.TestCase):
    def test_camera_metadata_is_matched_to_external_stamp(self):
        cfg={'_action_contract':{},'viewer':{'enabled':False}}
        node=node_class(SimpleNamespace(OpenPIInferenceNode=ExistingNode),cfg,None,False)()
        camera={'K':[[100,0,160],[0,100,90],[0,0,1]]}
        node._on_viewer_calibration(SimpleNamespace(data=json.dumps(
            {'stamp_ns':42,'cameras':{'side_view_1_left':camera}})))
        node._viewer_stamps['side_view_1_left']=41
        self.assertIsNone(node._viewer_snapshot()[1]['external_calibration'])
        node._viewer_stamps['side_view_1_left']=42
        self.assertEqual(node._viewer_snapshot()[1]['external_calibration'],camera)


if __name__=='__main__':unittest.main()
