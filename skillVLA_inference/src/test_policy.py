"""Exercise reset/receipt ordering without loading models or a robot."""
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

import numpy as np
import torch

from policy import SkillPolicy, load_vsa_for_inference
from uv_coordinates import native_display_uv


class InferenceLoadingTests(unittest.TestCase):
    def test_skips_training_freeze_and_restores_saved_config(self):
        cfg=SimpleNamespace(newtask_ft_enabled=True)
        model=Mock()
        def load(checkpoint,**kwargs):
            self.assertFalse(cfg.newtask_ft_enabled)
            self.assertIs(kwargs['config'],cfg)
            self.assertTrue(kwargs['strict'])
            self.assertTrue(kwargs['local_files_only'])
            return model
        cls=SimpleNamespace(from_pretrained=load)
        self.assertIs(load_vsa_for_inference(cls,'saved',cfg),model)
        self.assertTrue(cfg.newtask_ft_enabled)
        model.requires_grad_.assert_called_once_with(False)

    def test_load_failure_restores_config_and_propagates(self):
        cfg=SimpleNamespace(newtask_ft_enabled=True)
        cls=SimpleNamespace(from_pretrained=Mock(side_effect=RuntimeError('bad weights')))
        with self.assertRaisesRegex(RuntimeError,'bad weights'):
            load_vsa_for_inference(cls,'saved',cfg)
        self.assertTrue(cfg.newtask_ft_enabled)


class ReceiptTests(unittest.TestCase):
    def fixture(self):
        p=object.__new__(SkillPolicy);p.torch=torch
        p.runtime=SimpleNamespace(reset=Mock(),record_executed_action=Mock(),
            select_action=Mock(return_value=torch.tensor([[.1]*7+[.8]])),
            get_skill_trace=lambda:[{'skill_index':0,'codebook_token':2,'end_probs':[{'prob':.1}],'focus_uv':[.2,.3]}])
        p.pre=lambda batch:batch;p.post=lambda action:action;p.image=lambda image:torch.zeros(3,4,4)
        p.reset()
        obs={'rollout_id':'one','ack_id':0,'executed_action':None,'prompt':'coffee',
             'observation/joint_position':np.zeros(7,dtype=np.float32),
             'observation/gripper_position':np.zeros(1,dtype=np.float32),
             'observation/exterior_image_1_left':np.zeros((4,4,3),np.uint8),
             'observation/wrist_image_left':np.zeros((4,4,3),np.uint8)}
        return p,obs

    def test_actual_command_receipt_updates_runtime(self):
        p,obs=self.fixture();p.infer(obs)
        actual=np.array([.02]*7+[.5],np.float32)
        p.infer({**obs,'ack_id':1,'executed_action':actual})
        torch.testing.assert_close(p.runtime.record_executed_action.call_args.args[0],torch.from_numpy(actual).view(1,8))

    def test_letterbox_display_conversion_preserves_vsa_uv_and_action(self):
        p,obs=self.fixture()
        p.image=lambda image:torch.zeros(3,180,320)
        p.uv_geometry={'coordinate_frame':'letterbox_edge','model_size':224}
        result=p.infer(obs)
        status=result['skill_status']
        self.assertEqual(status['uv'],[.2,.3])
        np.testing.assert_allclose(status['display_uv'],native_display_uv([.2,.3],[320,180],**p.uv_geometry))
        self.assertNotEqual(status['display_uv'],status['uv'])
        np.testing.assert_allclose(result['actions'],[[.1]*7+[.8]])

    def test_display_override_preserves_model_frame_actions_and_fullskill(self):
        outputs=[]
        trace={'skill_index':0,'codebook_token':2,'end_probs':[],'focus_uv':[.2,.3],
               'fullskill_plans':[{'xyz_world':[[0,0,1],[.1,.2,1]],'episode_timestep':0}]}
        for frame in ['native_corner','letterbox_edge']:
            p,obs=self.fixture()
            p.image=lambda image:torch.zeros(3,180,320)
            p.runtime.get_skill_trace=lambda:[trace]
            p.uv_geometry={'coordinate_frame':'native_corner','model_size':224}
            p.display_uv_geometry={**p.uv_geometry,'coordinate_frame':frame}
            outputs.append(p.infer(obs))
        before,after=outputs
        np.testing.assert_array_equal(before['actions'],after['actions'])
        self.assertEqual(before['full_skill_trajectory'],after['full_skill_trajectory'])
        for result in outputs:
            self.assertEqual(result['skill_status']['uv'],[.2,.3])
            self.assertEqual(result['skill_status']['uv_coordinate_frame'],'native_corner')
        self.assertNotEqual(before['skill_status']['display_uv'],after['skill_status']['display_uv'])
        self.assertEqual(after['skill_status']['display_uv_coordinate_frame'],'letterbox_edge')

    def test_no_second_action_without_receipt(self):
        p,obs=self.fixture();p.infer(obs)
        with self.assertRaisesRegex(ValueError,'실행 확인이 없습니다'):p.infer(obs)
        self.assertEqual(p.runtime.select_action.call_count,1)

    def test_skipped_receipt_is_rejected(self):
        p,obs=self.fixture();p.infer(obs)
        with self.assertRaises(ValueError):p.infer({**obs,'ack_id':2,'executed_action':np.zeros(8)})

    def test_new_rollout_clears_pending_action_and_history(self):
        p,obs=self.fixture();p.infer(obs);count=p.runtime.reset.call_count
        p.infer({**obs,'rollout_id':'two'})
        self.assertEqual(p.runtime.reset.call_count,count+1)
        p.runtime.record_executed_action.assert_not_called()

    def test_nonfinite_receipt_is_rejected(self):
        p,obs=self.fixture();p.infer(obs)
        with self.assertRaises(ValueError):p.infer({**obs,'ack_id':1,'executed_action':np.full(8,np.nan)})


if __name__=='__main__':unittest.main()
