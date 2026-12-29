"""SkillVLA settings plus the existing Dohyeon robot-runtime configuration."""
from pathlib import Path
import math
import os
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
ROBOT_SRC=ROOT.parent/'policy_inference/src'
sys.path.insert(0,str(ROBOT_SRC))

from common import load_config as robot_config


def load_config(path):
    defaults = yaml.safe_load((ROOT / 'src/defaults.yaml').read_text())
    cfg = robot_config(path, defaults=defaults)
    step = os.environ.get('SKILLVLA_VSA_STEP')
    if step:
        checkpoints = {'5000': 'vsa_5k', '10000': 'vsa_10k'}
        if step not in checkpoints:
            raise ValueError('Invalid SKILLVLA_VSA_STEP')
        cfg['paths']['vsa_checkpoint'] = cfg['paths']['checkpoint'] = str(ROOT/'checkpoints'/checkpoints[step])
    cfg['_project_root']=str(ROOT)
    cfg['_policy_label']=Path(cfg['paths']['predictor_checkpoint']).name+'__'+Path(cfg['paths']['vsa_checkpoint']).name
    cfg['paths']['policy_worker']=str(ROOT/'src/worker.py')
    viewer=cfg.get('viewer',{})
    reference=viewer.get('reference_demo',{})
    alpha=reference.get('alpha',.5)
    if isinstance(alpha,bool) or not isinstance(alpha,(int,float)) or not math.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError('viewer.reference_demo.alpha는 0~1 사이의 값이어야 합니다.')
    if viewer.get('uv_coordinate_frame','auto') not in ('auto','native_corner','letterbox_edge'):
        raise ValueError('viewer.uv_coordinate_frame은 auto/native_corner/letterbox_edge 중 하나여야 합니다.')
    cfg['_publish_camera_metadata']=bool(viewer.get('enabled',True) and viewer.get('full_skill_trajectory',True))
    if cfg['policy']['actions_per_chunk']!=1:
        raise ValueError('SkillVLA는 매 step 관측/실행 확인을 위해 actions_per_chunk: 1을 사용합니다.')
    s=cfg['skill']
    consecutive=s.get('termination_consecutive_steps',1)
    if type(consecutive) is not int or consecutive<1:
        raise ValueError('termination_consecutive_steps는 1 이상의 정수여야 합니다.')
    if s.get('predictor_uv_coordinate_frame_override','auto') not in ('auto','native_corner','letterbox_edge'):
        raise ValueError('predictor_uv_coordinate_frame_override는 auto/native_corner/letterbox_edge 중 하나여야 합니다.')
    if not 1<=s['n_action_steps']<=15 or not 0<=s['end_threshold']<=1:
        raise ValueError('SkillVLA replan step 또는 종료 임계값을 확인하세요.')
    if not 0<=s['min_skill_steps']<s['max_skill_length']:
        raise ValueError('min_skill_steps/max_skill_length 설정을 확인하세요.')
    startup=cfg['policy'].get('startup_filter')
    if startup is not None:
        for key in ('hold_s','ramp_s'):
            value=startup.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError('startup_filter 시간은 유한한 숫자여야 합니다.')
        if startup['hold_s']<0 or startup['ramp_s']<=0:
            raise ValueError('hold_s는 0 이상, ramp_s는 0보다 커야 합니다.')
    return cfg
