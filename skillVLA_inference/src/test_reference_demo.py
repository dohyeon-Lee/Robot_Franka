"""Serve only fixed reference images, without affecting the live viewer."""
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from viewer import Viewer


class ReferenceDemoTests(unittest.TestCase):
    def fixture(self):
        folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        for camera in ['external','wrist']:(folder/(camera+'.png')).write_bytes(bytes(range(100)))
        (folder/'manifest.json').write_text(json.dumps({'episode_index':18,'fps':15,'frames':305,
            'dataset_path':'exact_training_dataset','videos':{'external':{},'wrist':{}}}))
        v=Viewer(lambda:({},{}),{'port':0,'open_browser':False,'reference_directory':str(folder),
            'reference_demo':{'enabled':True,'alpha':.5}}, {'end_threshold':.9,'min_skill_steps':5})
        self.addCleanup(v.close)
        return v

    def test_manifest_identifies_exact_episode_first_frame_and_serves_fixed_bytes(self):
        v=self.fixture()
        with urlopen(v.url+'reference.json') as response:
            info=json.load(response)
        self.assertEqual(info['episode_index'],18);self.assertEqual(info['frame_index'],0)
        for key in ['external','wrist']:
            with urlopen(v.url+'reference/'+key+'.png') as response:
                self.assertEqual(response.headers['Content-Type'],'image/png')
                self.assertEqual(response.read(),bytes(range(100)))

    def test_video_and_arbitrary_files_are_not_exposed(self):
        v=self.fixture()
        with self.assertRaises(HTTPError) as error:
            urlopen(v.url+'reference/external.mp4')
        self.assertEqual(error.exception.code,404)
        with self.assertRaises(HTTPError) as error:urlopen(v.url+'reference/manifest.json')
        self.assertEqual(error.exception.code,404)

    def test_missing_demo_does_not_disable_live_viewer(self):
        v=Viewer(lambda:({},{}),{'port':0,'open_browser':False,'reference_directory':'/missing/demo',
            'reference_demo':{'enabled':True}}, {'end_threshold':.9,'min_skill_steps':5})
        self.addCleanup(v.close)
        with urlopen(v.url+'reference.json') as response:self.assertFalse(json.load(response)['available'])
        with urlopen(v.url+'state') as response:self.assertIn('camera_age_s',json.load(response))


if __name__=='__main__':unittest.main()
