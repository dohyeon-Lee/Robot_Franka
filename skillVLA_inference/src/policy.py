"""Reuse LIBERO's Predictor/VSA/termination runtime on live DROID observations."""
from pathlib import Path
import time

import numpy as np

from configuration import ROOT
from common import existing_module
from model import LeRobotPolicy
from uv_coordinates import native_display_uv, apply_predictor_uv_override
from termination import consecutive_runtime


def load_vsa_for_inference(policy_class, checkpoint, config):
    """Load saved weights without running training-only FT freezing rules.

    Keep the original config for runtime behavior. The FT initializer only sets
    requires_grad flags and logs; inference freezes every parameter instead.
    """
    training_ft = config.newtask_ft_enabled
    config.newtask_ft_enabled = False
    try:
        policy = policy_class.from_pretrained(
            checkpoint, config=config, strict=True, local_files_only=True)
    finally:
        config.newtask_ft_enabled = training_ft
    policy.requires_grad_(False)
    return policy


class SkillPolicy:
    image=LeRobotPolicy.image

    def __init__(self,cfg):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.cfg=cfg;self.torch=torch
        runtime=existing_module('dohyeon_skillvla_libero_runtime',Path(cfg['paths']['libero_eval_source']))
        vsa=Path(cfg['paths']['vsa_checkpoint']);predictor=Path(cfg['paths']['predictor_checkpoint'])
        config=PreTrainedConfig.from_pretrained(vsa)
        config.device=cfg['policy']['device'];config.tokenizer_path=cfg['paths']['tokenizer']
        config.pretrained_path=str(vsa);config.gradient_checkpointing=False
        print('VSA 로딩: '+str(vsa),flush=True)
        self.policy=load_vsa_for_inference(SkillExpertPolicy,vsa,config)
        self.policy.to(config.device).eval()
        print('외부 Predictor 로딩: '+str(predictor),flush=True)
        self.policy.load_external_skill_predictor(predictor)
        self.policy.eval()
        overrides={'device_processor':{'device':config.device},'rename_observations_processor':{'rename_map':{}}}
        if 'tokenizer_processor' in runtime._saved_preprocessor_step_names(vsa):
            overrides['tokenizer_processor']={'tokenizer_name':cfg['paths']['tokenizer']}
        self.pre,self.post=make_pre_post_processors(config,pretrained_path=vsa,
            preprocessor_overrides=overrides,postprocessor_overrides={'device_processor':{'device':'cpu'}})
        pc=self.policy.model.skill_predictor.config
        uv_override=cfg['skill'].get('predictor_uv_coordinate_frame_override','auto')
        saved_uv_frame=pc.skill_predictor_uv_coordinate_frame
        apply_predictor_uv_override(pc,uv_override)
        self.uv_geometry={'coordinate_frame':pc.skill_predictor_uv_coordinate_frame,
                          'model_size':pc.skill_predictor_image_size}
        self.display_uv_geometry=dict(self.uv_geometry)
        display_frame=cfg.get('viewer',{}).get('uv_coordinate_frame','auto')
        if display_frame!='auto':self.display_uv_geometry['coordinate_frame']=display_frame
        print('Predictor UV 좌표계: '+pc.skill_predictor_uv_coordinate_frame,flush=True)
        print('화면/저장 영상 UV 표시 좌표계: '+self.display_uv_geometry['coordinate_frame']+' (VSA 입력과 별도)',flush=True)
        if uv_override!='auto':
            print('UV 역변환 강제 적용: '+saved_uv_frame+' → '+uv_override+' (가중치/체크포인트 파일 유지)',flush=True)
        runtime._ensure_skill_runtime_steps(self.pre,config,needs_predictor=True,needs_terminator=True,
            predictor_state_quantiles=runtime._predictor_state_quantiles(predictor),
            predictor_mode=pc.skill_predictor_mode,predictor_spatial_target='uv')
        s=cfg['skill']
        self.runtime=consecutive_runtime(runtime.Stage1OraclePolicy)(self.policy,runtime.VLMCheckpointTerminator(self.policy),
            termination_consecutive_steps=s.get('termination_consecutive_steps',1),
            skill_source='external',focus_source='predictor',pose_source='predictor',
            advance_mode='own',end_mode='termination',end_threshold=s['end_threshold'],progress_threshold=1.,
            max_skill_length=s['max_skill_length'],n_action_steps=s['n_action_steps'],
            immediate_replan_on_skill_end=s['immediate_replan_on_skill_end'],
            min_skill_steps=s['min_skill_steps'],reject_same_skill_transition=s['reject_same_skill_transition'])
        if self.runtime._requires_any_end_pose_condition:
            raise ValueError('이 모델은 실환경에서 제공하지 않는 GT end-pose를 요구합니다.')
        self.runtime._runtime_preprocessor=self.pre
        # Batch bookkeeping only. No GT codes, durations, poses or UVs are supplied.
        self.runtime._references=[[]]
        self.runtime.eval();self.reset()
        self.trajectory_note='full-skill 표시 꺼짐'
        if cfg.get('viewer',{}).get('enabled',True) and cfg.get('viewer',{}).get('full_skill_trajectory',True):
            if config.bspline_trajectory=='eef_pose' and config.proprio_grounding=='none':
                self.runtime.set_capture_fullskill_video(True,max_batch_episodes=1)
                self.trajectory_note=('VSA 보조 full-skill 예측' if self.runtime.capture_fullskill_video
                                      else '이 모델에는 표시 가능한 full-skill head가 없습니다.')
            else:self.trajectory_note='이 모델의 trajectory 좌표계는 외부 투영을 지원하지 않습니다.'
        print('Predictor/VSA/종료 판단 준비 완료.',flush=True)
        self.metadata={'policy_type':'skillvla_predictor_vsa','action_space':'joint_velocity',
            'gripper_action_space':'position','chunk_size':1,'actions_per_chunk':1,
            'predictor_checkpoint':str(predictor),'vsa_checkpoint':str(vsa),'normalization':'checkpoint_processors'}

    def reset(self):
        self.runtime.reset();self.rollout_id=None;self.last_ack=0;self.pending=False

    def infer(self,obs):
        torch=self.torch;started=time.perf_counter()
        rollout=str(obs['rollout_id']);ack=int(obs.get('ack_id',0))
        if rollout!=self.rollout_id:
            self.reset();self.rollout_id=rollout
        if self.pending:
            if ack!=self.last_ack+1:raise ValueError('이전 로봇 action의 실행 확인이 없습니다.')
            previous=np.asarray(obs['executed_action'],np.float32)
            if previous.shape!=(8,) or not np.isfinite(previous).all():raise ValueError('실행 확인 action 형식 오류')
            self.runtime.record_executed_action(torch.from_numpy(previous.copy()).view(1,8))
            self.last_ack=ack;self.pending=False
        elif ack!=0:raise ValueError('새 rollout의 action 순서가 잘못됐습니다.')
        q=np.asarray(obs['observation/joint_position'],np.float32).reshape(-1)
        g=np.asarray(obs['observation/gripper_position'],np.float32).reshape(-1)
        if q.shape!=(7,) or g.shape!=(1,) or not np.isfinite(np.r_[q,g]).all():raise ValueError('관절각/그리퍼 관측 오류')
        batch={'observation.images.image':self.image(obs['observation/exterior_image_1_left']),
               'observation.images.wrist_image':self.image(obs['observation/wrist_image_left']),
               'observation.state':torch.from_numpy(np.r_[q,g]),'task':str(obs['prompt'])}
        with torch.inference_mode():
            batch=self.pre(batch)
            queue=getattr(self.runtime,'_action_queue',())
            before_queue=len(queue)
            action=self.runtime.select_action(batch)
            normalized_action=action.detach().float().cpu().numpy().copy()
            action=self.post(action)
        result=action.detach().float().cpu().numpy()
        if result.shape!=(1,8) or not np.isfinite(result).all():raise ValueError('SkillVLA action 출력 오류')
        self.pending=True
        trace=self.runtime.get_skill_trace();active=trace[-1]
        probability=active['end_probs'][-1]['prob'] if active['end_probs'] else None
        status={'skill_index':int(active['skill_index']),'code':int(active['codebook_token']),
                'uv':active.get('focus_uv'),'termination_probability':probability}
        status['termination_consecutive_steps']=getattr(self.runtime,'termination_consecutive_steps',1)
        status['termination_streak']=getattr(self.runtime,'termination_streak',0)
        model_geometry=getattr(self,'uv_geometry',{})
        geometry=getattr(self,'display_uv_geometry',model_geometry)
        image=batch['observation.images.image']
        status['display_uv']=native_display_uv(status['uv'],[image.shape[-1],image.shape[-2]],**geometry)
        status['uv_coordinate_frame']=model_geometry.get('coordinate_frame','native_corner')
        status['display_uv_coordinate_frame']=geometry.get('coordinate_frame','native_corner')
        plans=active.get('fullskill_plans',[])
        trajectory=None if not plans else {'xyz_base_m':plans[-1]['xyz_world'],
            'plan_step':plans[-1]['episode_timestep'],'skill_index':status['skill_index'],
            'source':'VSA visualization-only auxiliary full-skill prediction'}
        return {'actions':result,'skill_status':status,
                'full_skill_trajectory':trajectory,'trajectory_note':getattr(self,'trajectory_note',''),
                'diagnostics':{'normalized_action':normalized_action[0],
                    'normalized_state':batch['observation.state'].detach().float().cpu().numpy().reshape(-1),
                    'queue_before':before_queue,'queue_after':len(getattr(self.runtime,'_action_queue',()))},
                'policy_timing':{'infer_ms':(time.perf_counter()-started)*1000}}
