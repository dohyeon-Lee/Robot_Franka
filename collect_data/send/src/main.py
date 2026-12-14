"""Upload finalized local datasets into the private SkillVLA repository."""
import argparse
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

import yaml
from export_dataset import selection

ROOT=Path(__file__).resolve().parents[1]
PRIVATE_ROOT=ROOT.parents[1]


def load_config(path):
    path=Path(path).resolve()
    try:cfg=yaml.safe_load(path.read_text())
    except yaml.YAMLError:
        raise ValueError('config.yaml 형식이 잘못됐습니다. token은 따옴표 안에 입력하세요.') from None
    if not isinstance(cfg,dict) or not all(k in cfg for k in ('hf','dataset','transfer')):
        raise ValueError('config.yaml에 hf, dataset, transfer 설정이 필요합니다.')
    hf=cfg['hf']
    if not isinstance(hf.get('token',''),str):raise ValueError('hf.token은 문자열이어야 합니다.')
    if not isinstance(hf.get('repo_id'),str) or not re.fullmatch(r'[\w.-]+/[\w.-]+',hf['repo_id']):
        raise ValueError('hf.repo_id는 계정/저장소 형식이어야 합니다.')
    prefix=hf.get('path_in_repo')
    if not isinstance(prefix,str) or not prefix or prefix.startswith('/') or '..' in prefix.split('/'):
        raise ValueError('hf.path_in_repo에는 저장소 내부 상대 경로를 입력하세요.')
    if str(PurePosixPath(prefix)) in ('.','/'):
        raise ValueError('저장소 최상위에는 동기화하지 않습니다.')
    cfg['hf']['path_in_repo']=str(PurePosixPath(prefix))
    source=(path.parent/Path(cfg['dataset']['root']).expanduser()).resolve()
    if not source.is_relative_to(PRIVATE_ROOT/'datasets'):
        raise ValueError('dataset.root는 Dohyeon datasets 안의 경로여야 합니다.')
    cfg['dataset']['root']=source
    names=cfg['dataset'].get('names')
    if not isinstance(names,list) or not names or any(not isinstance(n,str) or not re.fullmatch(r'[\w.-]+',n) or n in ('.','..') for n in names):
        raise ValueError('dataset.names에 업로드할 폴더 이름을 적어주세요.')
    if len(set(names))!=len(names):raise ValueError('dataset.names에 중복된 이름이 있습니다.')
    for key in ('ignore_proxy','disable_xet'):
        if type(cfg['transfer'].get(key)) is not bool:raise ValueError('transfer 설정은 true/false여야 합니다.')
    return cfg


def configure_network(cfg):
    if cfg['transfer']['ignore_proxy']:
        for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
            os.environ.pop(key,None)
    os.environ['HF_HUB_DISABLE_XET']='1' if cfg['transfer']['disable_xet'] else '0'


def private_repo(api,repo,create=False):
    from huggingface_hub.errors import RepositoryNotFoundError
    try:info=api.repo_info(repo,repo_type='dataset')
    except RepositoryNotFoundError as exc:
        if getattr(exc.response,'status_code',None)!=404 or not create:raise
        api.create_repo(repo,repo_type='dataset',private=True,exist_ok=True)
        info=api.repo_info(repo,repo_type='dataset')
    if not info.private:raise ValueError('대상 저장소가 비공개가 아닙니다. 업로드하지 않았습니다.')
    return info


def upload_folder(api,cfg,source,name,mode,progress=None):
    repo=cfg['hf']['repo_id'];target=cfg['hf']['path_in_repo']+'/'+name
    info=private_repo(api,repo)
    # Atomic replacement inside THIS dataset folder only. This also removes
    # stale full-dataset videos when switching back to success-only mode.
    def send():
        return api.upload_folder(repo_id=repo,repo_type='dataset',folder_path=source,path_in_repo=target,
            delete_patterns=['*'],ignore_patterns=['.cache/**','**/.cache/**','**/__pycache__/**','*.tmp'],
            parent_commit=info.sha,commit_message='Upload '+target+' ('+mode+')')
    if progress is None:return send()
    from progress import observe_upload
    with observe_upload(api,source,progress):return send()


def run(args):
    cfg=load_config(args.config)
    configure_network(cfg)
    lock_path=PRIVATE_ROOT/'.cache/collect_data.lock';lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('수집 또는 업로드가 진행 중입니다. 수집기를 정상 종료한 뒤 실행하세요.')
        plans=[]
        for name in cfg['dataset']['names']:
            task=cfg['dataset']['root']/name
            if task.is_symlink() or not task.is_dir():raise ValueError('데이터셋 폴더가 없습니다: '+name)
            if (task/'lerobot/meta/info.json').exists():raise ValueError('기존 혼합 데이터의 success/failure 분리를 먼저 완료하세요.')
            found=False
            for outcome in (('success','failure') if args.full else ('success',)):
                source=task/outcome
                if not (source/'lerobot/meta/info.json').is_file():continue
                if any(p.is_symlink() for p in source.rglob('*')):raise ValueError('데이터셋 안의 심볼릭 링크는 지원하지 않습니다.')
                plan=selection(source/'lerobot',full=True)
                if (outcome=='success' and plan['success']!=plan['total']) or (outcome=='failure' and plan['success']):
                    raise ValueError('success/failure 폴더와 실제 라벨이 다릅니다.')
                destination=name+'/'+outcome
                plans.append((destination,source,plan));found=True
                print('%s: %d개 / %d프레임 · 원본 파일 그대로 전송'%(destination,plan['total'],plan['frames']),flush=True)
                print('  → '+cfg['hf']['repo_id']+'/'+cfg['hf']['path_in_repo']+'/'+destination+'/lerobot/',flush=True)
            if not found:raise ValueError('업로드할 '+('데이터' if args.full else '성공 데이터')+'가 없습니다: '+name)
        if args.check:
            print('로컬 확인 완료. 인증·변환·업로드 없음.');return 0
        from huggingface_hub import HfApi, get_token
        token=cfg['hf'].get('token','').strip() or get_token()
        if not token:raise ValueError('config.yaml의 hf.token에 쓰기 권한 HF 토큰을 입력하세요.')
        api=HfApi(endpoint='https://huggingface.co',token=token)
        identity=api.whoami()
        if identity.get('auth',{}).get('accessToken',{}).get('role')=='read':
            raise ValueError('읽기 전용 토큰입니다. 해당 저장소 쓰기 권한이 필요합니다.')
        print('HF 계정: '+identity['name'],flush=True)
        private_repo(api,cfg['hf']['repo_id'],create=not args.auth_check)
        if args.auth_check:
            print('인증 및 비공개 저장소 접근 확인 완료. 업로드 없음.');return 0
        mode='full' if args.full else 'success-only'
        print('업로드 범위: '+mode+' · 원격의 선택한 데이터셋 폴더만 교체합니다.',flush=True)
        from progress import OverallProgress
        print('재인코딩 없이 업로드합니다. 전체 %는 파일 처리량 기준이며 원격 반영 확인 후 100%가 됩니다.',flush=True)
        with OverallProgress(len(plans)) as progress:
            for name,source,plan in plans:
                progress.begin('HF 업로드 · '+name)
                result=upload_folder(api,cfg,source,name,mode,progress=progress)
                progress.finish()
                print('완료: '+name+' · '+str(result),flush=True)
        return 0


def main():
    parser=argparse.ArgumentParser(description='성공 데모만 HF private에 업로드. --full은 전체.')
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--full',action='store_true',help='성공·실패 전체 업로드')
    check=parser.add_mutually_exclusive_group()
    check.add_argument('--check',action='store_true',help='로컬 대상 확인만')
    check.add_argument('--auth-check',action='store_true',help='인증/비공개 접근 확인만')
    try:return run(parser.parse_args())
    except KeyboardInterrupt:
        print('\n업로드 중단. 로컬 원본은 유지됩니다.',file=sys.stderr);return 130
    except Exception as exc:
        # Never dump config, tokens, YAML parser snippets or HTTP headers.
        if isinstance(exc,ValueError):message=str(exc)
        else:
            code=getattr(getattr(exc,'response',None),'status_code',None)
            message='인증 실패. 새 HF 토큰과 권한을 확인하세요.' if code==401 else (
                'HF 쓰기 권한이 없습니다.' if code==403 else '실행 실패: '+type(exc).__name__+((' (HTTP %s)'%code) if code else ''))
        message=re.sub(r'hf_[A-Za-z0-9]{20,}','<HF_TOKEN>',message)
        print('ERROR: '+message,file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
