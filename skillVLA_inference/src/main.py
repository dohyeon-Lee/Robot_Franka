"""SkillVLA launcher. Reuse the existing Dohyeon robot/ROS launcher."""
import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import re
import os
import subprocess
import sys

from configuration import ROOT,load_config
import main as robot_launcher
from setup_runtime import copy_tokenizer,environment


def main():
    p=argparse.ArgumentParser();p.add_argument('command',nargs='?',choices=['setup','download','check','smoke','diagnose','run'],default='run')
    p.add_argument('--config',type=Path,default=ROOT/'config.yaml');p.add_argument('--filter',action='store_true')
    p.add_argument('--vsa-step', type=int, choices=(5000, 10000), help='Override VSA for this run only')
    args=p.parse_args();path=args.config.resolve()
    if args.vsa_step:
        os.environ['SKILLVLA_VSA_STEP'] = str(args.vsa_step)
    try:
        cfg=load_config(path);cache=ROOT/'.cache';cache.mkdir(exist_ok=True)
        with (cache/'launcher.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise ValueError('SkillVLA 실행기가 이미 실행 중입니다.')
            if args.command=='download':
                from download import run
                run(cfg)
            elif args.command=='setup':
                if not (Path(cfg['paths']['inference_env'])/'bin/python').is_file():environment(cfg)
                copy_tokenizer(cfg)
                from download import run
                run(cfg)
            else:
                from checker import check
                if args.command=='check':check(cfg);print('장치 연결/로봇 명령 없음.')
                elif args.command in ('smoke','diagnose'):
                    check(cfg)
                    with ExitStack() as stack:
                        for name in ('collect_data.lock','cam_cali.lock'):
                            handle=stack.enter_context((ROOT.parent/'.cache'/name).open('a'))
                            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            except BlockingIOError:raise RuntimeError('다른 로봇 작업을 먼저 종료하세요.')
                        subprocess.run(robot_launcher.model_args(cfg,path,args.command),
                            env=robot_launcher.model_environment(),check=True)
                else:
                    from robot_bridge import run
                    # Verify the ROS-side transport before any HOME request.
                    from openpi_client import websocket_client_policy
                    import yaml
                    camera = yaml.safe_load((ROOT.parent/'collect_data/config.yaml').read_text())
                    fps = camera['pipeline']['camera_fps']
                    if fps not in (15, 30, 60):
                        raise ValueError('Unsupported HD720 camera FPS')
                    os.environ['FRANKA_ZED_CAPTURE_FPS'] = str(fps)
                    robot_launcher.rollout(cfg,path,args.filter,checker=check,bridge_runner=run,allow_retry=True)
        return 0
    except KeyboardInterrupt:print('\nSkillVLA 실행 중단.');return 130
    except Exception as exc:
        message=str(exc) if isinstance(exc,(ValueError,RuntimeError)) else type(exc).__name__
        print('ERROR: '+re.sub(r'hf_[A-Za-z0-9]{20,}','<HF_TOKEN>',message),file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
