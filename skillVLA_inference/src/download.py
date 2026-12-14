"""Download both retained checkpoints using the existing verified HF helper."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
from pathlib import Path

import yaml

from configuration import ROOT
from common import hf_settings
from setup_runtime import checkpoint


def run(cfg):
    path=ROOT/'download_checkpoint/config.yaml';settings=yaml.safe_load(path.read_text())
    hf=hf_settings(path);cache=ROOT/'.cache';cache.mkdir(exist_ok=True)
    def fetch(role,model):
        target=(path.parent/model['output_dir']).resolve()
        if not target.is_relative_to(ROOT/'checkpoints') or target==ROOT/'checkpoints':
            raise ValueError('모델 저장 위치는 skillVLA_inference/checkpoints 아래여야 합니다.')
        local=deepcopy(cfg);local['paths']['checkpoint']=str(target)
        local['hf']={**hf,**{key:model[key] for key in ('path_in_repo','revision')}}
        print(role+' → '+str(target),flush=True)
        checkpoint(local,path,prepare_tokenizer=False,work_root=ROOT)
    with (cache/'checkpoint_download.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('SkillVLA 체크포인트 다운로드가 이미 진행 중입니다.')
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(fetch,role,model) for role,model in settings['models'].items()]
            for job in jobs:job.result()
