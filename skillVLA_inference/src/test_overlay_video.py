"""Save/decode overlays and verify raw frames remain unchanged."""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from overlay_video import annotated_frame,save_overlay_video


class OverlayVideoTests(unittest.TestCase):
    def fixture(self):
        frame=np.full((90,320,3),30,np.uint8)
        camera={'valid':True,'image_size':[160,90],
                'K':[[100,0,80],[0,100,45],[0,0,1]],'T_base_camera':np.eye(4).tolist()}
        record={'step':0,'external_size':[160,90],'camera':camera,
                'prediction':{'skill_index':0,'code':18,'uv':[0,0],'termination_probability':.1},
                'trajectory':{'plan_step':0,'xyz_base_m':[[-.3,-.1,1],[0,0,1],[.3,.1,1]]}}
        return frame,record

    def test_overlay_contains_uv_path_and_keeps_original_pixels(self):
        raw,record=self.fixture();before=raw.copy()
        image,note=annotated_frame(raw,record,960)
        np.testing.assert_array_equal(raw,before)
        self.assertEqual(image.shape,(340,640,3));self.assertIn('3/3',note)
        # External pane has coloured overlays; the wrist pane remains grey.
        self.assertGreater(np.max(image[160:,:320,1]-image[160:,:320,0]),0)
        np.testing.assert_array_equal(image[160:,320:,0],image[160:,320:,1])

    def test_mp4_has_one_frame_per_original_step(self):
        raw,record=self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'overlay.mp4'
            report=save_overlay_video(path,[raw,raw],[record,{**record,'step':1,
                'prediction':{**record['prediction'],'skill_index':1}}],fps=15.)
            self.assertEqual(report['frames'],2)
            video=cv2.VideoCapture(str(path));frames=[]
            try:
                while True:
                    ok,frame=video.read()
                    if not ok:break
                    frames.append(frame)
            finally:video.release()
            self.assertEqual(len(frames),2);self.assertEqual(frames[0].shape,(340,640,3))

    def test_frame_alignment_error_is_rejected(self):
        raw,record=self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):save_overlay_video(Path(directory)/'bad.mp4',[raw],[],fps=15.)


if __name__=='__main__':unittest.main()
