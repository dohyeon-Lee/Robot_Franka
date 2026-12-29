"""Paths and imports for existing LeRobot/DROID components."""
import importlib.util
import math
import os
from pathlib import Path
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
PRIVATE_ROOT=ROOT.parent


def hf_settings(path):
    path=Path(path).resolve()
    settings=yaml.safe_load(path.read_text())['hf'].copy()
    if settings.get('token_config'):
        settings['token_config']=str((path.parent/settings['token_config']).resolve())
    return settings


def load_config(path, *, defaults=None):
    path=Path(path).resolve()
    try:cfg=yaml.safe_load(path.read_text())
    except yaml.YAMLError:raise ValueError('config.yaml 형식을 확인하세요.') from None
    if defaults is not None:
        def merge(base, overrides):
            if not isinstance(overrides, dict):
                raise ValueError('Expected a YAML mapping in config.yaml')
            result = base.copy()
            for key, value in overrides.items():
                result[key] = merge(base[key], value) if isinstance(base.get(key), dict) else value
            return result
        cfg = merge(defaults, cfg)
    if cfg.get('hf_config'):cfg['hf']=hf_settings(path.parent/cfg['hf_config'])
    if 'checkpoint' not in cfg['paths'] and 'vsa_checkpoint' in cfg['paths']:
        cfg['paths']['checkpoint']=cfg['paths']['vsa_checkpoint']
    for key,value in cfg['paths'].items():cfg['paths'][key]=str((path.parent/Path(value).expanduser()).resolve())
    for key in ('checkpoint','tokenizer','inference_env'):
        if not Path(cfg['paths'][key]).is_relative_to(PRIVATE_ROOT):
            raise ValueError('출력/환경 경로는 dohyeon 안에 두세요.')
    if cfg['policy']['server_host']!='127.0.0.1':raise ValueError('추론 서버는 localhost에서만 실행합니다.')
    if cfg['policy']['control_hz']!=15. or not 1<=cfg['policy']['actions_per_chunk']<=15:
        raise ValueError('제어는 15Hz, 실행 chunk는 1~15개여야 합니다.')
    maximum=cfg['policy'].setdefault('gripper_max_closure',1.0)
    if isinstance(maximum,bool) or not isinstance(maximum,(int,float)) or not math.isfinite(maximum) or not 0<=maximum<=1:
        raise ValueError('policy.gripper_max_closure는 0~1 사이의 숫자여야 합니다.')
    limit=cfg['robot']['max_original_target_error_rad']
    if isinstance(limit,bool) or not isinstance(limit,(int,float)) or not math.isfinite(limit) or not 0<limit<=.2:
        raise ValueError('robot.max_original_target_error_rad는 0보다 크고 0.2 이하이어야 합니다.')
    if cfg['transfer']['ignore_proxy']:
        for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):os.environ.pop(key,None)
    os.environ['HF_HUB_DISABLE_XET']='1' if cfg['transfer']['disable_xet'] else '0'
    return cfg


def load_pi05_config(path, step=None):
    cfg = load_config(path)
    if step is not None:
        name = {5000: 'pi05_ft_5k', 10000: 'pi05_ft_10k'}[step]
        cfg['paths']['checkpoint'] = str(ROOT / 'checkpoints' / name)
        cfg['hf'] = hf_settings(ROOT / 'download_checkpoint' / (name + '.yaml'))
        cfg['_ft_step'] = step
    return cfg


def existing_module(name,path):
    path=Path(path);sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def replay_backend():
    return existing_module('dohyeon_replay_backend',PRIVATE_ROOT/'convert_data/replay/src/main.py')


class SessionCleanupError(RuntimeError):
    """A previous session may still own resources. Do not reconnect."""
