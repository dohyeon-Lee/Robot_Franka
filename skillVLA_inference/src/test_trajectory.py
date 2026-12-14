"""Projection checks cover camera-to-base direction and invalid metadata."""
import unittest
import numpy as np
from trajectory import project_plan


class ProjectionTests(unittest.TestCase):
    def fixture(self):
        T=np.eye(4);T[0,3]=.2
        camera={'valid':True,'image_size':[321,181],
                'K':[[100,0,160],[0,100,90],[0,0,1]],'T_base_camera':T.tolist()}
        plan={'plan_step':10,'xyz_base_m':[[.2,0,1],[.3,.1,1],[.2,0,-1]]}
        return plan,camera

    def test_inverse_extrinsics_and_behind_camera(self):
        plan,camera=self.fixture();pixels,note=project_plan(plan,camera,[321,181])
        np.testing.assert_allclose(pixels[:2],[[160,90],[170,100]])
        self.assertTrue(np.isnan(pixels[2]).all());self.assertIn('2/3',note)

    def test_missing_or_wrong_size_metadata_never_gets_a_fake_projection(self):
        plan,camera=self.fixture()
        self.assertIsNone(project_plan(plan,None,[321,181])[0])
        self.assertIsNone(project_plan(plan,camera,[640,360])[0])
        self.assertIsNone(project_plan(plan,{**camera,'valid':False},[321,181])[0])


if __name__=='__main__':unittest.main()
