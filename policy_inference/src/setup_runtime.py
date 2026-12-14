"""Prepare a private model environment and reuse the existing HF downloader."""
from pathlib import Path
import json
import os
import shutil
import subprocess

from common import ROOT,PRIVATE_ROOT,existing_module


def download_checkpoint(cfg,path):
    from copy import deepcopy
    from common import hf_settings
    import yaml
    path=Path(path).resolve();settings=yaml.safe_load(path.read_text())
    cfg=deepcopy(cfg);cfg['hf']=hf_settings(path)
    target=(path.parent/settings['output_dir']).resolve()
    if not target.is_relative_to(ROOT/'checkpoints') or target==ROOT/'checkpoints':
        raise ValueError('output_dir는 policy_inference/checkpoints 아래의 모델 폴더로 설정하세요.')
    cfg['paths']['checkpoint']=str(target)
    print('저장 위치: '+str(target),flush=True)
    checkpoint(cfg,path,prepare_tokenizer=False)


def environment(cfg):
    destination=Path(cfg['paths']['inference_env']);uv=shutil.which('uv') or str(Path.home()/'.local/bin/uv')
    env=os.environ.copy();env.update(UV_CACHE_DIR=str(PRIVATE_ROOT/'.cache/uv'),
        UV_PYTHON_INSTALL_DIR=str(PRIVATE_ROOT/'.cache/uv/python'),UV_SYSTEM_CERTS='true')
    # A model process does not need ROS's Python 3.10 packages on sys.path.
    env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
    env.pop('SETUPTOOLS_USE_DISTUTILS',None)
    python=destination/'bin/python'
    if not python.exists():subprocess.run([uv,'venv','--python','3.12',str(destination)],env=env,check=True)
    subprocess.run([uv,'pip','install','--python',str(python),'torch==2.10.0','torchvision==0.25.0',
                    '--index-url','https://download.pytorch.org/whl/cu128'],env=env,check=True)
    subprocess.run([uv,'pip','install','--python',str(python),'-e',cfg['paths']['lerobot_source']+'[pi]',
                    'websockets>=15','msgpack','dm-tree'],env=env,check=True)
    # This old transport package declares numpy<2, while modern LeRobot needs
    # numpy>=2. Its codec is checked end-to-end; do not downgrade model numpy.
    subprocess.run([uv,'pip','install','--python',str(python),'--no-deps',
                   '-e',str(PRIVATE_ROOT/'dependencies/openpi-client')],env=env,check=True)
    print('개인 추론 환경 준비 완료: '+str(destination),flush=True)


def checkpoint(cfg,config_path,*,prepare_tokenizer=True,work_root=None):
    work_root=Path(work_root or ROOT).resolve()
    if not work_root.is_relative_to(PRIVATE_ROOT):raise ValueError('다운로드 작업 폴더는 dohyeon 아래에 두세요.')
    helper=existing_module('dohyeon_hf_download',PRIVATE_ROOT/'convert_data/download/src/main.py')
    from huggingface_hub import HfApi,get_token,constants
    # Hub snapshots environment flags at import time. Respect this task's
    # explicit transport setting even if another caller imported Hub earlier.
    if cfg.get('transfer',{}).get('disable_xet',False):constants.HF_HUB_DISABLE_XET=True
    import yaml
    token=cfg['hf'].get('token','').strip()
    token_config=cfg['hf'].get('token_config')
    if not token and token_config:
        credential=(Path(config_path).parent/token_config).resolve()
        if credential.is_file():token=yaml.safe_load(credential.read_text()).get('hf',{}).get('token','').strip()
    api=HfApi(endpoint='https://huggingface.co',token=token or get_token())
    info=api.repo_info(cfg['hf']['repo_id'],repo_type='model',revision=cfg['hf']['revision'])
    repo=cfg['hf']['repo_id'];prefix=cfg['hf']['path_in_repo'];output=Path(cfg['paths']['checkpoint'])
    files=[e for e in api.list_repo_tree(repo,repo_type='model',revision=info.sha,
                  path_in_repo=prefix,recursive=True) if hasattr(e,'size')]
    if not files:raise ValueError('체크포인트 파일이 없습니다.')
    if output.exists():
        try:helper.verify(output,files,prefix)
        except ValueError:pass
        else:
            print('기존 체크포인트 해시 확인 완료.',flush=True)
            if prepare_tokenizer:copy_tokenizer(cfg)
            return
    stage=work_root/'.cache/model_download';stage.mkdir(parents=True,exist_ok=True)
    from huggingface_hub import hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    print('체크포인트 다운로드: %.2f GB'%(sum(e.size for e in files)/1e9),flush=True)
    def fetch(entry):
        return hf_hub_download(repo,entry.path,repo_type='model',revision=info.sha,token=token,local_dir=stage)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(fetch,files):pass
    source=stage/prefix;helper.verify(source,files,prefix)
    if output.exists():raise ValueError('기존 체크포인트와 원격 내용이 다릅니다. 원본은 변경하지 않았습니다.')
    output.parent.mkdir(parents=True,exist_ok=True)
    source.rename(output)
    provenance=json.dumps(dict(repo_id=repo,path_in_repo=prefix,revision=info.sha,verified=True),indent=2)+'\n'
    (output/'download_source.json').write_text(provenance)
    if prepare_tokenizer:
        (work_root/'.cache/checkpoint_source.json').write_text(provenance)
        copy_tokenizer(cfg)
    print('체크포인트 다운로드·해시 검증 완료.',flush=True)


def copy_tokenizer(cfg):
    target=Path(cfg['paths']['tokenizer']);target.mkdir(parents=True,exist_ok=True)
    candidates=sorted((Path(cfg['paths']['tokenizer_cache'])/'snapshots').glob('*'))
    source=next((p for p in candidates if (p/'tokenizer.json').is_file() and (p/'tokenizer_config.json').is_file()),None)
    if source is None:raise ValueError('로컬 PaliGemma tokenizer 캐시가 없습니다.')
    for name in ['tokenizer.json','tokenizer.model','tokenizer_config.json','special_tokens_map.json','added_tokens.json','config.json']:
        if (source/name).is_file():shutil.copy2(source/name,target/name)
