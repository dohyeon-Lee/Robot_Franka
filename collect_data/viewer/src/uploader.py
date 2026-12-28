"""Upload finalized local datasets into the private SkillVLA repository."""
import argparse
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

import yaml
from export_dataset import selection, validate_export

ROOT=Path(__file__).resolve().parents[1]
PRIVATE_ROOT=ROOT.parents[1]


def load_config(path):
    path=Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'Missing {path}. Copy config.example.yaml to config.yaml.')
    try:cfg=yaml.safe_load(path.read_text())
    except yaml.YAMLError:
        raise ValueError('config.yaml 형식이 잘못됐습니다. token은 따옴표 안에 입력하세요.') from None
    if not isinstance(cfg,dict) or not all(k in cfg for k in ('hf','transfer')):
        raise ValueError('config.yaml에 hf, transfer 설정이 필요합니다.')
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


def run(args):
    # Viewer supplies only the confirmed scope. Credentials stay in the sender.
    preview = getattr(args, 'viewer_plan', None)
    if preview is not None and (not isinstance(preview,dict) or not preview.get('folders')):
        raise ValueError('No folders selected.')
    names = getattr(args, 'names', None) or []
    if isinstance(names, str):
        names = [names]
    if preview and names:
        raise ValueError('Do not combine viewer selection with CLI folder names.')
    if preview:
        names = list(preview['folders'])
    if not names and not args.auth_check:
        raise ValueError('No folder selected. Usage: ./run.sh --send FOLDER [--full]')
    if any(not re.fullmatch(r'[\w-][\w.-]*', name) for name in names):
        raise ValueError('Specify folder names directly under datasets, not paths.')
    if len(names) > 1:
        raise ValueError('Select only one dataset folder per upload.')
    root = (PRIVATE_ROOT/'datasets').resolve()
    cfg = load_config(args.config)
    if preview:
        target = cfg['hf']['repo_id'] + '/' + cfg['hf']['path_in_repo']
        if preview['destination'] != target or preview['root'] != str(root):
            raise ValueError('Upload destination changed. Reopen the viewer upload dialog.')
    configure_network(cfg)
    lock_path=PRIVATE_ROOT/'.cache/collect_data.lock';lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Collection or upload is active. Wait for it to finish.')
        plans=[]
        for name in names:
            task=root/name
            if task.is_symlink() or not task.is_dir():raise ValueError('데이터셋 폴더가 없습니다: '+name)
            if (task/'lerobot/meta/info.json').exists():raise ValueError('기존 혼합 데이터의 success/failure 분리를 먼저 완료하세요.')
            found=False
            for outcome in (('success','failure') if args.full else ('success',)):
                source=task/outcome
                if not (source/'lerobot/meta/info.json').is_file():continue
                if source.is_symlink() or any(p.is_symlink() for p in source.rglob('*')):raise ValueError('데이터셋 안의 심볼릭 링크는 지원하지 않습니다.')
                plan=selection(source/'lerobot',full=True)
                if (outcome=='success' and plan['success']!=plan['total']) or (outcome=='failure' and plan['success']):
                    raise ValueError('success/failure 폴더와 실제 라벨이 다릅니다.')
                destination=name+'/'+outcome
                plans.append((destination,source,plan));found=True
                print('%s: %d개 / %d프레임 · 원본 파일 그대로 전송'%(destination,plan['total'],plan['frames']),flush=True)
                print('  → '+cfg['hf']['repo_id']+'/'+cfg['hf']['path_in_repo']+'/'+destination+'/lerobot/',flush=True)
            if not found:raise ValueError('업로드할 '+('데이터' if args.full else '성공 데이터')+'가 없습니다: '+name)
        if preview:
            actual = {key:plan['total'] for key, _, plan in plans}
            expected = {name+'/'+split:count for name, splits in preview['folders'].items()
                        for split, count in splits.items()}
            if actual != expected:
                raise ValueError('Recording counts changed. Refresh and reselect the folders.')
            for key, source, plan in plans:
                validate_export(source/'lerobot', plan['total'], plan['frames'], key.endswith('/success'))
            print('VIEWER validated', flush=True)
        if args.check:
            print('로컬 확인 완료. 인증·변환·업로드 없음.');return 0
        from huggingface_hub import HfApi, get_token
        token=cfg['hf'].get('token','').strip() or get_token()
        if not token:raise ValueError('Set HF_TOKEN or hf.token in config.yaml to a Hugging Face write token.')
        api=HfApi(endpoint='https://huggingface.co',token=token)
        identity=api.whoami()
        if identity.get('auth',{}).get('accessToken',{}).get('role')=='read':
            raise ValueError('읽기 전용 토큰입니다. 해당 저장소 쓰기 권한이 필요합니다.')
        print('HF 계정: '+identity['name'],flush=True)
        from incremental import compare, commit_changes
        repo = cfg['hf']['repo_id']
        dry = getattr(args, 'remote_check', False)
        info = private_repo(api, repo, create=not (args.auth_check or dry or preview))
        if args.auth_check:
            print('Private repository access confirmed. Nothing uploaded.');return 0
        if not preview:
            for key, source, plan in plans:
                validate_export(source/'lerobot', plan['total'], plan['frames'], key.endswith('/success'))
        print('VIEWER comparing local and remote files' if preview else 'Comparing local and remote files...', flush=True)
        report, changes = compare(api,repo,cfg['hf']['path_in_repo'],info.sha,plans)
        if preview:
            print('VIEWER_REPORT '+json.dumps(report),flush=True)
        for key, counts in report['folders'].items():
            print(key, counts, flush=True)
        if dry or not changes:
            print('Nothing uploaded.',flush=True)
            return 0
        if preview and preview.get('approval') != report['approval']:
            raise ValueError('The selection or repository changed. Review again.')
        print(('VIEWER ' if preview else '')+f'uploading {len(changes)} files',flush=True)
        result = commit_changes(api,repo,info.sha,changes)
        print('Committed', result.oid,flush=True)
        return 0


def main():
    parser=argparse.ArgumentParser(description='성공 데모만 HF private에 업로드. --full은 전체.')
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--full',action='store_true',help='성공·실패 전체 업로드')
    parser.add_argument('names', metavar='FOLDER', nargs='?', default=None, help='One dataset folder name')
    parser.add_argument('--viewer-plan',type=json.loads,help=argparse.SUPPRESS)
    check=parser.add_mutually_exclusive_group()
    check.add_argument('--remote-check',action='store_true',help='Compare local and remote files without uploading')
    check.add_argument('--check',action='store_true',help='로컬 대상 확인만')
    check.add_argument('--auth-check',action='store_true',help='인증/비공개 접근 확인만')
    try:return run(parser.parse_intermixed_args())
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
