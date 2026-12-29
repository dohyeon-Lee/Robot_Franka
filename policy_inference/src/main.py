"""One launcher for existing LeRobot policy and DROID robot inference paths."""
import argparse
from contextlib import ExitStack
import errno
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

import yaml

from common import SessionCleanupError,ROOT,PRIVATE_ROOT,load_pi05_config,replay_backend


def model_environment():
    env=os.environ.copy();env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
    env.pop('SETUPTOOLS_USE_DISTUTILS',None)
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    return env


def model_args(cfg,path,command):
    python=Path(cfg['paths']['inference_env'])/'bin/python'
    if not python.is_file():raise ValueError('먼저 ./run.sh setup을 실행하세요.')
    worker=cfg['paths'].get('policy_worker',str(ROOT/'src/worker.py'))
    args = [str(python),'-B','-u',str(worker),command,'--config',str(path)]
    if '_ft_step' in cfg:
        args.extend(['--ft-step', str(cfg['_ft_step'])])
    return args


def check(cfg):
    checkpoint=Path(cfg['paths']['checkpoint'])
    needed=['config.json','model.safetensors','policy_preprocessor.json','policy_postprocessor.json',
            'policy_preprocessor_step_3_normalizer_processor.safetensors',
            'policy_postprocessor_step_0_unnormalizer_processor.safetensors']
    absent=[n for n in needed if not (checkpoint/n).is_file()]
    if absent:raise ValueError('모델 파일이 없습니다. ./run.sh setup 실행 필요: '+', '.join(absent))
    model=json.loads((checkpoint/'config.json').read_text())
    if model['type']!='pi05' or model['input_features']['observation.state']['shape']!=[8] or model['output_features']['action']['shape']!=[8]:
        raise ValueError('모델의 입출력 형식이 지원하는 coffee/DROID 형식과 다릅니다.')
    if cfg['policy']['actions_per_chunk']>model['chunk_size']:raise ValueError('실행 chunk가 모델 출력보다 깁니다.')
    if not (Path(cfg['paths']['tokenizer'])/'tokenizer.json').is_file():raise ValueError('로컬 토크나이저가 없습니다.')
    report=verify_action_stats(cfg);cfg['_action_contract']=report
    print('pi05 %s · 자동 action 형식: %s'%(checkpoint.name,report['action_space']),flush=True)
    print('예측 %d개 / 실행 %d개 · 정규화: 체크포인트 processor 그대로'%(
        model['chunk_size'],cfg['policy']['actions_per_chunk']),flush=True)
    print('모델 경로: '+str(checkpoint),flush=True)
    print('그리퍼 닫힘 상한: %.2f (0=열림, 1=완전 닫힘)'%cfg['policy'].get('gripper_max_closure',1.),flush=True)


def verify_action_stats(cfg):
    from contracts import validate_checkpoint
    report=validate_checkpoint(cfg['paths']['checkpoint'])
    (ROOT/'.cache/action_contract.json').write_text(json.dumps(report,indent=2)+'\n')
    print('action 통계: %s · 절대 그리퍼 형식 확인.'%report['action_space'],flush=True)
    return report


def stop(child):
    if child is None or child.poll() is not None:return
    for sig,timeout in [(signal.SIGINT,5),(signal.SIGTERM,2),(signal.SIGKILL,2)]:
        try:os.killpg(child.pid,sig);child.wait(timeout=timeout);return
        except ProcessLookupError:return
        except subprocess.TimeoutExpired:continue


def cleanup_runtime(backend,children):
    clean = True
    # A second Ctrl+C or failed RPC close must not orphan the camera/server.
    previous=signal.signal(signal.SIGINT,signal.SIG_IGN)
    try:
        if backend is not None:
            try:backend.hold()
            except Exception as exc:
                print(f'Hold unconfirmed ({type(exc).__name__}). Verify the robot is stationary.',flush=True)
            try:backend.close()
            except Exception as exc:
                clean = False
                print('NUC connection cleanup failed: '+type(exc).__name__,flush=True)
        for child in reversed(children):
            try:stop(child)
            except Exception as exc:
                clean = False
                print('Child cleanup failed: '+type(exc).__name__,flush=True)
    finally:signal.signal(signal.SIGINT,previous)
    return clean


def ensure_port_available(port):
    # Match asyncio's server socket: allow restart during TIME_WAIT, while
    # still rejecting an actual listener. This probe never listens/connects.
    try:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(('127.0.0.1',port))
    except OSError as exc:
        if exc.errno!=errno.EADDRINUSE:raise
        raise RuntimeError('정책 서버 포트가 이미 사용 중입니다. 기존 서버를 먼저 종료하세요.') from None


def write_parameters(cfg):
    root=Path(cfg.get('_project_root',ROOT))
    folder=root/'.cache/runtime';folder.mkdir(parents=True,exist_ok=True)
    observer={'action_space':cfg['_action_contract']['action_space'],'gripper_action_space':'position','control_hz':15.,
        'do_reset':False,'launch_robot_controller':False,'action_enabled':False,
        'action_topic':'/dohyeon/policy_inference/unused_action',
        'action_toggle_topic':'/dohyeon/policy_inference/unused_toggle','enable_home_subscriber':False,
        'publish_cameras':True,'async_image_publish':True,'camera_transport':'compressed',
        'compressed_jpeg_quality':90,'publish_timing_log_period_sec':0.,
        'publish_camera_metadata':cfg.get('_publish_camera_metadata',False),
        'camera_width':1280,'camera_height':720,'camera_side':'left'}
    policy={'policy_mode':'remote','policy_config':cfg.get('_policy_label','lerobot_pi05_'+Path(cfg['paths']['checkpoint']).name),
        'checkpoint_dir':cfg['paths']['checkpoint'],'remote_host':'127.0.0.1',
        'remote_port':cfg['policy']['server_port'],'instruction':cfg['policy']['instruction'],
        'control_hz':15.,'open_loop_horizon':cfg['policy']['actions_per_chunk'],
        'max_timesteps':cfg['policy']['max_steps'],'image_width':320,'image_height':180,
        'go_home_on_start':False,'go_home_between_rollouts':True,'go_home_wait_sec':0.,'confirm_home':False,
        'binarize_gripper':False,'clip_actions':False,'auto_start':False,
        'eval_video_dir':str(root/'success_video'),'eval_video_fps':15.}
    a=folder/'observer.yaml';b=folder/'policy.yaml'
    a.write_text(yaml.safe_dump({'droid_ros':{'ros__parameters':observer}}))
    b.write_text(yaml.safe_dump({'openpi_inference':{'ros__parameters':policy}}))
    return a,b


def robot_attempt(module, cfg, filter_enabled, bridge_runner, observer_log):
    from backend import OwnedBackend
    backend = None
    children = []
    try:
        backend = OwnedBackend(module.Backend, {
            'robot': cfg['robot'], 'replay': {'gripper_enabled': True},
            '_recover_j4': cfg.get('_recover_j4', False)})
        backend.validate_contract()
        if cfg['robot']['home_on_start']:
            backend.move_home(cfg['robot']['home_joints_rad'])
        observer_params, policy_params = write_parameters(cfg)
        children.append(subprocess.Popen(
            [sys.executable, '-B', '-u', str(ROOT/'src/observer.py'), '--params', str(observer_params)],
            stdin=subprocess.DEVNULL, stdout=observer_log, stderr=subprocess.STDOUT, start_new_session=True))
        print('Model ready. Waiting for cameras and robot state.', flush=True)
        bridge_runner(cfg, backend, policy_params, filter_enabled)
    finally:
        clean = cleanup_runtime(backend, children)
        if not clean or any(child.poll() is None for child in children):
            raise SessionCleanupError('Cleanup incomplete. Reconnection blocked.')


def retry_sessions(attempt, server, url, log, enabled):
    recover = False
    while True:
        try:
            return attempt(recover_j4=True) if recover else attempt()
        except SessionCleanupError:
            raise
        except Exception as exc:
            if not enabled or not sys.stdin.isatty() or server.poll() is not None:
                raise
            with log.open('a') as stream:
                traceback.print_exc(file=stream)
            recover = False
            eligible = (isinstance(exc, subprocess.CalledProcessError)
                        and exc.returncode == 3 and isinstance(exc.cmd, list)
                        and exc.cmd == [str(PRIVATE_ROOT / 'check_posture.sh'), '--home'])
            detail = str(exc)
            if 'StatusCode.UNAVAILABLE' in detail or 'failed to connect to all addresses' in detail:
                detail = 'Polymetis unavailable. Check Franka Desk and the NUC controller log.'
            else:
                detail = next((s for s in detail.splitlines() if s.strip()), '')[:250]
            print(f'Robot session stopped ({type(exc).__name__}): {detail}\nLog: {log}', flush=True)
        # Never retry a command or continue an interrupted rollout.
        print('Model kept loaded. Verify standstill, resolve the fault and check HOME and gripper clearance.',flush=True)
        if eligible:
            print('J4 inside lower soft margin. RECOVER = one return to HOME and OPEN gripper. '
                  'Confirm correct payload, clear path, stationary arm and supported object first.', flush=True)
        while True:
            try:
                recovery_option = 'RECOVER = J4 recovery | ' if eligible else ''
                answer = input(recovery_option + 'HOME = recheck, move HOME and OPEN gripper | q = exit: ').strip()
            except EOFError:
                return
            if answer.lower() == 'q':
                return
            if answer == 'RECOVER':
                if not eligible:
                    print('RECOVER unavailable for this stop. No command sent. '
                          'Resolve the reported condition before retrying HOME.', flush=True)
                    continue
                recover = True
                break
            if answer == 'HOME':
                break
        if server.poll() is not None:
            raise RuntimeError('Model server exited. Restart the launcher.')
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status != 200:
                raise RuntimeError('Model server not ready. Reconnection blocked.')


def rollout(cfg,path,filter_enabled,*,checker=check,bridge_runner=None,allow_retry=False):
    checker(cfg)
    if bridge_runner is None:
        from bridge import run as bridge_runner
    module = replay_backend()
    children = []
    with ExitStack() as stack:
        for name in ('collect_data.lock','cam_cali.lock'):
            handle=stack.enter_context((PRIVATE_ROOT/'.cache'/name).open('a'))
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('수집/보정/replay가 실행 중입니다. 먼저 종료하세요.')
        module.ensure_no_ros_controller()
        ensure_port_available(cfg['policy']['server_port'])
        cache=Path(cfg.get('_project_root',ROOT))/'.cache';cache.mkdir(exist_ok=True)
        server_log=stack.enter_context((cache/'server.log').open('w'))
        observer_log=stack.enter_context((cache/'observer.log').open('w'))
        try:
            child=subprocess.Popen(model_args(cfg,path,'server'),env=model_environment(),
                stdin=subprocess.DEVNULL,stdout=server_log,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(child)
            deadline=time.monotonic()+600;url='http://127.0.0.1:%d/healthz'%cfg['policy']['server_port']
            print('정책 로딩/워밍업 중: '+str(cache/'server.log'),flush=True)
            while True:
                if child.poll() is not None:raise RuntimeError('정책 서버 종료. '+str(cache/'server.log'))
                try:
                    with urllib.request.urlopen(url,timeout=.5) as response:
                        if response.status==200:break
                except (OSError,TimeoutError):pass
                if time.monotonic()>deadline:raise RuntimeError('정책 서버 준비 시간 초과.')
                time.sleep(.5)
            first = True
            def attempt(recover_j4=False):
                nonlocal first
                if not first:
                    module.ensure_no_ros_controller()
                first = False
                session_cfg = dict(cfg, _recover_j4=True) if recover_j4 else cfg
                robot_attempt(module, session_cfg, filter_enabled, bridge_runner, observer_log)

            retry_sessions(attempt, child, url, cache/'session_errors.log',
                           allow_retry and cfg['robot']['home_on_start'])
        finally:
            cleanup_runtime(None, children)


def main():
    parser=argparse.ArgumentParser(description='기존 LeRobot pi05 + DROID 추론 경로')
    parser.add_argument('command',nargs='?',choices=['setup','download','check','smoke','run'],default='run')
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--download-config',type=Path,default=ROOT/'download_checkpoint/config.yaml')
    parser.add_argument('--ft-step', type=int, choices=(5000,10000), help='SNU coffee Pi0.5 FT checkpoint')
    parser.add_argument('--filter',action='store_true',help='초반 2초: velocity 명령 램프 / 절대 관절각 시작 보간')
    args=parser.parse_args();path=args.config.resolve()
    try:
        cfg=load_pi05_config(path,args.ft_step);cache=ROOT/'.cache';cache.mkdir(exist_ok=True)
        with (cache/'launcher.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise ValueError('policy_inference가 이미 실행 중입니다.')
            if args.command=='setup':
                from setup_runtime import environment,checkpoint
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs=[pool.submit(environment,cfg),pool.submit(checkpoint,cfg,path)]
                    for job in jobs:job.result()
            elif args.command=='download':
                from setup_runtime import download_checkpoint
                manifest = args.download_config
                if args.ft_step:
                    manifest = ROOT/'download_checkpoint'/(Path(cfg['paths']['checkpoint']).name+'.yaml')
                download_checkpoint(cfg,manifest)
            elif args.command=='check':check(cfg);print('장치 연결/모터 명령 없음.')
            elif args.command=='smoke':
                check(cfg);subprocess.run(model_args(cfg,path,'smoke'),env=model_environment(),check=True)
            else:
                from openpi_client import websocket_client_policy
                camera = yaml.safe_load((PRIVATE_ROOT/'collect_data/config.yaml').read_text())
                fps = camera['pipeline']['camera_fps']
                if fps not in (15,30,60):
                    raise ValueError('Unsupported HD720 camera FPS')
                os.environ['FRANKA_ZED_CAPTURE_FPS'] = str(fps)
                rollout(cfg,path,args.filter)
        return 0
    except KeyboardInterrupt:print('\n추론 실행을 중단했습니다.');return 130
    except Exception as exc:
        import re
        message=str(exc) if isinstance(exc,(ValueError,RuntimeError)) else type(exc).__name__
        print('ERROR: '+re.sub(r'hf_[A-Za-z0-9]{20,}','<HF_TOKEN>',message),file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
