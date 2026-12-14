"""Download one HF dataset folder without conversion or robot connections."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys

import yaml

ROOT=Path(__file__).resolve().parents[2]


def settings(path):
    try:
        cfg=yaml.safe_load(path.read_text())
    except yaml.YAMLError:
        raise ValueError('config.yaml 형식을 확인하세요.') from None
    prefix=cfg['hf']['path_in_repo']
    if not prefix or prefix.startswith('/') or any(p in ('','.','..') for p in prefix.split('/')):
        raise ValueError('hf.path_in_repo는 저장소 안의 폴더 경로여야 합니다.')
    output=(path.parent/cfg['download']['output_dir']).resolve()
    if not output.is_relative_to(ROOT) or output==ROOT or output.is_relative_to(ROOT/'download'):
        raise ValueError('output_dir는 convert_data 안의 별도 데이터 폴더여야 합니다.')
    workers=cfg['download']['max_workers']
    if type(workers) is not int or not 1<=workers<=16:raise ValueError('max_workers는 1~16이어야 합니다.')
    for key in ('ignore_proxy','disable_xet'):
        if type(cfg['transfer'][key]) is not bool:raise ValueError('transfer 설정은 true/false여야 합니다.')
    if cfg['transfer']['ignore_proxy']:
        for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
            os.environ.pop(key,None)
    os.environ['HF_HUB_DISABLE_XET']='1' if cfg['transfer']['disable_xet'] else '0'
    return cfg,output


def authenticated_repo(cfg,path):
    from huggingface_hub import HfApi,get_token
    tokens=[]
    if cfg['hf'].get('token','').strip():tokens.append(cfg['hf']['token'].strip())
    credential=cfg['hf'].get('token_config')
    if credential:
        credential=(path.parent/credential).resolve()
        if credential.is_file():
            try:token=yaml.safe_load(credential.read_text()).get('hf',{}).get('token','').strip()
            except (yaml.YAMLError,AttributeError):token=''
            if token:tokens.append(token)
    token=get_token()
    if token:tokens.append(token)
    standard=Path.home()/'.cache/huggingface/token'
    if standard.is_file():tokens.append(standard.read_text().strip())
    for token in dict.fromkeys(t for t in tokens if t):
        api=HfApi(endpoint='https://huggingface.co',token=token)
        try:
            info=api.repo_info(cfg['hf']['repo_id'],repo_type='dataset',revision=cfg['hf']['revision'])
            return api,info,token
        except Exception as exc:
            if getattr(getattr(exc,'response',None),'status_code',None) not in (401,403):raise
    raise ValueError('HF 인증이 필요합니다. config.yaml의 hf.token을 설정하거나 HF에 로그인하세요.')


def matches(path,entry):
    if not path.is_file() or path.is_symlink() or path.stat().st_size!=entry.size:return False
    lfs=getattr(entry,'lfs',None)
    if lfs:
        expected=lfs['sha256'] if isinstance(lfs,dict) else lfs.sha256
        digest=hashlib.sha256()
    else:
        expected=entry.blob_id
        digest=hashlib.sha1()
        digest.update(('blob '+str(entry.size)+'\0').encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()==expected


def verify(directory,files,prefix):
    failed=[entry.path for entry in files if not matches(directory/entry.path[len(prefix)+1:],entry)]
    if failed:raise ValueError('다운로드 파일 검증 실패: %d개'%len(failed))


def summarize(directory):
    import pyarrow.parquet as pq
    info=json.loads((directory/'meta/info.json').read_text())
    episodes=sum(pq.read_metadata(p).num_rows for p in (directory/'meta/episodes').rglob('*.parquet'))
    frames=sum(pq.read_metadata(p).num_rows for p in (directory/'data').rglob('*.parquet'))
    if episodes!=info['total_episodes'] or frames!=info['total_frames']:
        raise ValueError('데이터셋 메타데이터와 실제 에피소드/프레임 수가 다릅니다.')
    return dict(episodes=episodes,frames=frames,fps=info['fps'])


def run(args):
    path=args.config.resolve();cfg,output=settings(path)
    cache=ROOT/'.cache/download';cache.mkdir(parents=True,exist_ok=True)
    with (cache/'download.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('다른 다운로드가 진행 중입니다.')
        api,info,token=authenticated_repo(cfg,path)
        repo=cfg['hf']['repo_id'];prefix=cfg['hf']['path_in_repo']
        files=[e for e in api.list_repo_tree(repo,repo_type='dataset',revision=info.sha,
                    path_in_repo=prefix,recursive=True) if hasattr(e,'size')]
        if not files:raise ValueError('대상 폴더에 파일이 없습니다.')
        for entry in files:
            if not PurePosixPath(entry.path).is_relative_to(prefix) or '..' in PurePosixPath(entry.path).parts:
                raise ValueError('잘못된 원격 파일 경로입니다.')
        print('HF: '+repo+'/'+prefix,flush=True)
        print('버전: '+info.sha,flush=True)
        print('파일 %d개 · %.1f MB → %s'%(len(files),sum(e.size for e in files)/1e6,output),flush=True)
        if args.check:return
        marker=output/'.download.json'
        if output.exists():
            if not marker.is_file():raise ValueError('출력 폴더가 이미 존재하며 이 실행기의 다운로드 기록이 없습니다.')
            previous=json.loads(marker.read_text())
            if previous.get('repo_id')!=repo or previous.get('path_in_repo')!=prefix:
                raise ValueError('다른 데이터의 출력 폴더입니다. output_dir를 변경하세요.')
            if previous.get('revision')==info.sha:
                try:verify(output,files,prefix)
                except ValueError:pass
                else:
                    print('이미 다운로드 완료 · 전체 파일 해시 일치 · '+json.dumps(summarize(output)),flush=True)
                    return
        # A stable staging path retains HF's resumable cache after interruption.
        key=hashlib.sha256((repo+'/'+prefix).encode()).hexdigest()[:16]
        stage=cache/key;stage.mkdir(exist_ok=True)
        from huggingface_hub import snapshot_download,hf_hub_download
        snapshot_download(repo,repo_type='dataset',revision=info.sha,token=token,
                          allow_patterns=[prefix+'/**'],local_dir=stage,
                          max_workers=cfg['download']['max_workers'])
        dataset=stage/prefix
        for entry in files:
            if not matches(stage/entry.path,entry):
                hf_hub_download(repo,entry.path,repo_type='dataset',revision=info.sha,
                                token=token,local_dir=stage,force_download=True)
        verify(dataset,files,prefix)
        summary=summarize(dataset)
        # Remove only obsolete files inside this download's private staging copy.
        expected={e.path[len(prefix)+1:] for e in files}
        for p in dataset.rglob('*'):
            if p.is_file() and str(p.relative_to(dataset)) not in expected:p.unlink()
        (dataset/'.download.json').write_text(json.dumps(dict(repo_id=repo,path_in_repo=prefix,
            revision=info.sha,files=len(files),verified=True,**summary),indent=2)+'\n')
        output.parent.mkdir(parents=True,exist_ok=True)
        backup=stage/'previous_download'
        if backup.exists():raise ValueError('이전 다운로드 복구 폴더가 있습니다. 원본은 변경하지 않았습니다.')
        if output.exists():output.rename(backup)
        try:dataset.rename(output)
        except BaseException:
            if backup.exists():backup.rename(output)
            raise
        if backup.exists():shutil.rmtree(backup)
        print('다운로드 완료 · 용량/해시 검증 통과 · '+json.dumps(summary),flush=True)
        print('저장 위치: '+str(output),flush=True)


def main():
    parser=argparse.ArgumentParser(description='HF 학습용 변환 데이터 다운로드 (로봇 연결 없음)')
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config.yaml')
    parser.add_argument('--check',action='store_true',help='HF 대상과 용량만 확인')
    try:run(parser.parse_args());return 0
    except KeyboardInterrupt:
        print('\n중단됐습니다. 같은 명령으로 다시 실행하면 다운로드 캐시를 재사용합니다.',file=sys.stderr);return 130
    except Exception as exc:
        # HTTP errors may contain request URLs/credentials; never print them.
        status=getattr(getattr(exc,'response',None),'status_code',None)
        message=str(exc) if isinstance(exc,ValueError) else type(exc).__name__+((' (HTTP %s)'%status) if status else '')
        import re
        print('ERROR: '+re.sub(r'hf_[A-Za-z0-9]{20,}','<HF_TOKEN>',message),file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
