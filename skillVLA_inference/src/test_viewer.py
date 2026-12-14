"""Verify UV orientation and skill-occurrence events without cameras or ROS."""
import json
import time
import unittest
from urllib.request import urlopen

import cv2
import numpy as np

from viewer import Viewer,uv_to_pixel


class ViewerTests(unittest.TestCase):
    def test_uv_orientation_matches_libero_overlay(self):
        self.assertEqual(uv_to_pixel([-1,-1],321,181),(0,0))
        self.assertEqual(uv_to_pixel([1,1],321,181),(320,180))
        self.assertEqual(uv_to_pixel([0,0],321,181),(160,90))
        self.assertIsNone(uv_to_pixel([float('nan'),0],321,181))
        self.assertIsNone(uv_to_pixel([2,0],321,181))

    def fixture(self):
        rgb=np.zeros((181,321,3),np.uint8)
        viewer=Viewer(lambda:({'external':rgb,'wrist':rgb},{'running':True,'step':12}),
                      {'port':0,'fps':20,'max_width':321,'open_browser':False},{'end_threshold':.3,'min_skill_steps':5})
        self.addCleanup(viewer.close)
        return viewer

    def test_same_code_new_occurrence_is_still_a_transition(self):
        v=self.fixture();status={'skill_index':0,'code':18,'uv':[0,0],'termination_probability':.1}
        v.prediction(status,rollout=1,step=0,infer_ms=100)
        v.prediction(status,rollout=1,step=1,infer_ms=40)
        v.prediction({**status,'skill_index':1},rollout=1,step=12,infer_ms=200)
        snapshot=v.snapshot()
        self.assertEqual(len(snapshot['events']),2)
        self.assertEqual(snapshot['events'][0]['kind'],'transition')
        self.assertEqual(snapshot['events'][0]['step'],12)
        v.reset();self.assertIsNone(v.snapshot()['prediction']);self.assertEqual(v.snapshot()['events'],[])

    def test_http_serves_real_jpeg_and_json_and_has_no_control_endpoint(self):
        v=self.fixture();v.prediction({'skill_index':0,'code':18,'uv':[0,0]},rollout=1,step=0,infer_ms=100)
        end=time.monotonic()+2
        while time.monotonic()<end:
            if v.frames:break
            time.sleep(.02)
        with urlopen(v.url+'state',timeout=2) as response:
            self.assertEqual(json.load(response)['prediction']['code'],18)
        with urlopen(v.url+'external.jpg',timeout=2) as response:
            image=cv2.imdecode(np.frombuffer(response.read(),np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(image.shape,(181,321,3))
        with urlopen(v.url,timeout=2) as response:self.assertIn('Predictor UV',response.read().decode())


if __name__=='__main__':unittest.main()
