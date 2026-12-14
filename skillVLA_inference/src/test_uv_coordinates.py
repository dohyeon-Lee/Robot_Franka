"""Check display mapping against real resized pixels and public crop inversion."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from uv_coordinates import native_display_uv, apply_predictor_uv_override


class UVCoordinatesTests(unittest.TestCase):
    def test_override_changes_public_predictor_inverse_and_auto_keeps_saved_frame(self):
        from lerobot.policies.skill_expert.modeling_skill_predictor import FrozenVLMSkillPredictor
        config=SimpleNamespace(skill_predictor_uv_coordinate_frame='native_corner',skill_predictor_image_size=224)
        predictor=object.__new__(FrozenVLMSkillPredictor)
        object.__setattr__(predictor,'config',config)
        image=torch.zeros(1,3,180,320)
        model_uv=torch.tensor([[.2,.3]])
        self.assertEqual(apply_predictor_uv_override(config,'auto'),'native_corner')
        legacy=predictor.focus_uv_in_original_frame(model_uv,image)
        apply_predictor_uv_override(config,'letterbox_edge')
        corrected=predictor.focus_uv_in_original_frame(model_uv,image)
        self.assertFalse(torch.allclose(corrected,legacy))
        np.testing.assert_allclose(native_display_uv(corrected[0].tolist(),[320,180],coordinate_frame='letterbox_edge'),
                                   legacy[0].tolist(),rtol=0,atol=1e-6)
        apply_predictor_uv_override(config,'native_corner')
        torch.testing.assert_close(predictor.focus_uv_in_original_frame(model_uv,image),legacy)

    def test_legacy_uv_is_unchanged(self):
        self.assertEqual(native_display_uv([.2,-.3],[320,180]),[.2,-.3])
        self.assertIsNone(native_display_uv(None,[320,180]))

    def test_letterbox_inverse_matches_rendered_crop_pixels(self):
        from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch
        from lerobot.policies.skill_expert.predictor_image_crop import PredictorTopCrop
        for height,width in [(180,320),(181,319)]:
            xx=torch.arange(width).float()[None].expand(height,-1)/(width-1)
            yy=torch.arange(height).float()[:,None].expand(-1,width)/(height-1)
            image=torch.stack((xx,yy,torch.zeros_like(xx)))[None]
            for training in [False,True]:
                torch.manual_seed(41)
                crop=PredictorTopCrop.sample(image,zoom=1.1,training=training,model_size=224,
                                             uv_coordinate_frame='letterbox_edge')
                rendered=resize_with_pad_torch(crop.apply(image),224,224)
                for x,y in [(111,108),(90,105),(140,120)]:
                    model_uv=torch.tensor([[x,y]]).float()*2/223-1
                    canonical=crop.to_original_uv(model_uv)[0].tolist()
                    actual=native_display_uv(canonical,[width,height],coordinate_frame='letterbox_edge')
                    expected=(2*rendered[0,:2,y,x]-1).numpy()
                    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)

    def test_unknown_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            native_display_uv([0,0],[320,180],coordinate_frame='unknown')


if __name__=='__main__':unittest.main()
