"""Explicit two-mode replay; check/list never connect to hardware."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from data import load_episode,episode_rows,droid_delta

ROOT=Path(__file__).resolve().parents[1]
PRIVATE_ROOT=ROOT.parents[1]


def settings(args):
    try:cfg=yaml.safe_load(args.config.read_text())
    except yaml.YAMLError:raise ValueError('config.yaml 형식을 확인하세요.') from None
    if args.mode:cfg['replay']['mode']=args.mode
    if args.episode is not None:cfg['dataset']['episode_index']=args.episode
    cfg['dataset']['root']=(args.config.parent/cfg['dataset']['root']).resolve()
    if cfg['replay']['mode'] not in ('original','droid','droid_reconstruct'):
        raise ValueError('mode는 original, droid, droid_reconstruct입니다.')
    if cfg['replay']['timeline'] not in ('output','source'):raise ValueError('timeline은 output 또는 source입니다.')
    if type(cfg['dataset']['episode_index']) is not int or cfg['dataset']['episode_index']<0:
        raise ValueError('episode_index는 0 이상의 정수입니다.')
    if not 0<float(cfg['replay']['speed'])<=1:raise ValueError('speed는 0 초과, 1 이하입니다.')
    for group,key in [('replay','gripper_enabled'),('robot','initialize_if_fresh'),
                      ('robot','home_on_start'),('robot','align_first_pose')]:
        if type(cfg[group][key]) is not bool:raise ValueError(key+'는 true/false입니다.')
    if type(cfg['replay'].get('allow_open_loop_droid',False)) is not bool:
        raise ValueError('allow_open_loop_droid는 true/false입니다.')
    # Only the explicit CLI flag enables the startup filter, including when an
    # older YAML still contains enabled:true. Other controller settings stay put.
    transition=cfg['replay'].setdefault('startup_transition',{})
    transition['enabled']=bool(getattr(args,'initial_filter',False))
    for key,default in [('duration_s',2.),('max_joint_speed_rad_s',.15)]:
        value=transition.get(key,default)
        if not math.isfinite(value) or value<=0:raise ValueError('startup_transition.'+key+'는 양수입니다.')
    for key in ('arrival_tolerance_rad','max_original_target_error_rad','state_max_age_s','rpc_timeout_s','max_lateness_s'):
        if not math.isfinite(cfg['robot'][key]) or cfg['robot'][key]<=0:raise ValueError(key+'는 양수여야 합니다.')
    if cfg['robot']['arrival_tolerance_rad']>.06 or cfg['robot']['max_original_target_error_rad']>.2:
        raise ValueError('기존 도착/목표오차 제한을 초과할 수 없습니다.')
    target=np.asarray(cfg['robot']['home_joints_rad'],float)
    if target.shape!=(7,) or not np.isfinite(target).all():raise ValueError('HOME은 7개의 유한한 관절각이어야 합니다.')
    if not cfg['robot']['nuc_endpoint'].startswith('tcp://'):raise ValueError('NUC endpoint를 확인하세요.')
    return cfg


def ensure_no_ros_controller():
    import rclpy
    rclpy.init(args=[]);node=rclpy.create_node('dohyeon_replay_preflight')
    try:
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
            if 'droid_ros' in node.get_node_names():
                raise RuntimeError('다른 franka_ros/record가 실행 중입니다. 먼저 종료하세요.')
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


class Backend:
    def __init__(self,cfg):
        sys.path.insert(0,str(PRIVATE_ROOT))
        from cam_cali.src.runtime import RobotConnection
        robot=cfg['robot']
        # Let RobotConnection perform the hardware preflight, including after recovery.
        self.robot=RobotConnection({'_recover_j4': cfg.get('_recover_j4', False), 'runtime':{'nuc_endpoint':robot['nuc_endpoint'],
            'rpc_timeout_s':robot['rpc_timeout_s'], 'heartbeat_s':10,
            'initialize_controller_if_needed':robot['initialize_if_fresh']},
            'motion':{'home_joints_rad':robot['home_joints_rad'],
                      'home_joint_tolerance_rad':robot['arrival_tolerance_rad']},
            'max_frame_age_s':robot['state_max_age_s']},allow_initialize=True)
        self.client=self.robot.client;self.cfg=cfg;self.motion_started=False

    def validate_contract(self):
        methods=set(self.client._zerorpc_list())
        if not {'update_command','create_action_dict','get_joint_smoothing_status'}.issubset(methods):
            raise RuntimeError('Check the NUC server in ~/franka_nuc.')
        state,_=self.robot.state()
        # create_action_dict only calculates a command; it does not move motors.
        probe=[2.,-1.,.5,0.,0.,0.,0.,.37]
        actual=self.client.create_action_dict(probe,'joint_velocity','position',state)
        expected=np.asarray(state['joint_positions'])+droid_delta(probe[:7])
        if not np.allclose(actual['joint_position'],expected,atol=1e-6) or abs(actual['gripper_position']-.37)>1e-6:
            raise RuntimeError('NUC DROID 명령 해석이 공식 0.2rad/전체비율 제한과 다릅니다.')
        status=self.client.get_joint_smoothing_status()
        print('NUC 제어 설정 유지: 스무딩=%s · 직렬화=%s'%(status['enabled'],status['serialization_enabled']),flush=True)

    def state(self):
        state,_=self.robot.state()
        if not self.client.is_running_policy():raise RuntimeError('로봇 제어기가 정지했습니다. 자동 복구하지 않습니다.')
        return state

    def move_to(self,target):
        if np.array_equal(target, self.cfg['robot']['home_joints_rad']):
            from cam_cali.src.runtime import check_home
            try:
                check_home(self.robot.config)
            finally:
                # Consume the operator's recovery request before dispatch.
                self.robot.config.pop('_recover_j4', None)
        self.motion_started=True
        self.client.update_joints(list(target),False,True,None,timeout=30)
        self.wait_settled(target)

    def wait_settled(self,target):
        deadline=time.monotonic()+5;stable=None
        while time.monotonic()<deadline:
            state=self.state()
            good=(np.max(np.abs(np.asarray(state['joint_positions'])-target))<=self.cfg['robot']['arrival_tolerance_rad']
                  and np.max(np.abs(state['joint_velocities']))<=.02)
            stable=(stable if stable is not None else time.monotonic()) if good else None
            if stable is not None and time.monotonic()-stable>=.3:return
            time.sleep(.05)
        error=np.asarray(target)-np.asarray(state['joint_positions']);joint=int(np.argmax(np.abs(error)))
        raise RuntimeError('시작 자세 정지 확인 실패: J%d 목표오차 %.4frad. 재생을 중단합니다.'%(joint+1,error[joint]))

    def prepare(self,episode):
        robot=self.cfg['robot']
        if robot['home_on_start']:
            print('HOME 이동을 시작합니다. 로봇 경로를 비워두세요.',flush=True)
            self.move_to(robot['home_joints_rad'])
        first=episode['measured'][0,:7]
        state=self.state()
        if np.max(np.abs(first-np.asarray(state['joint_positions'])))>robot['arrival_tolerance_rad']:
            if not robot['align_first_pose']:raise RuntimeError('로봇을 에피소드 첫 측정 자세에 맞춰야 합니다.')
            print('첫 프레임 측정 자세로 이동합니다.',flush=True);self.move_to(first)
        if self.cfg['replay']['gripper_enabled']:
            self.motion_started=True
            self.client.update_gripper(float(episode['original'][0,7]),False,True,timeout=15)

    def send(self,command,mode):
        self.motion_started=True
        space='joint_position' if mode=='original' else 'joint_velocity'
        if self.cfg['replay']['gripper_enabled']:
            # All live interpretation, including vector rescaling, is DROID's.
            return self.client.update_command(command.tolist(),space,'position',False)
        return self.client.update_joints(command[:7].tolist(),mode!='original',False,None)

    def hold(self):
        if not self.motion_started:return
        if not self.client.is_running_policy():
            print('제어기가 정지해 자세 유지 명령을 보내지 않았습니다.',flush=True);return
        state,_=self.robot.state()
        # Keep gripper untouched; never restart a controller or return HOME here.
        self.client.update_joints(list(state['joint_positions']),False,False,None)

    def close(self):self.robot.close()


def recorded_path_deviation(measured,times,index,current,max_lag_s):
    """Compare with ONE past pose inside a bounded lag window; never future poses."""
    first=int(np.searchsorted(times,times[index]-max_lag_s,side='left'))
    errors=np.asarray(current)-measured[first:index+1,:7]
    best=int(np.argmin(np.max(np.abs(errors),axis=1)))
    return errors[best],first+best


def playback(episode,cfg,backend,clock=time.monotonic,sleep=time.sleep,report=print):
    mode=cfg['replay']['mode'];commands=episode['original' if mode=='original' else 'action']
    if mode=='droid' and not cfg['replay'].get('allow_open_loop_droid',False):
        raise RuntimeError('저장 action 그대로의 droid 재생은 경로 이탈 사례로 기본 비활성화됐습니다. '
                           '원본 경로 재현에는 --mode droid_reconstruct를 사용하세요.')
    speed=float(cfg['replay']['speed']);times=episode['times']/speed
    due=clock();started=due;previous_time=0.;last_report=-math.inf
    transition=cfg['replay'].get('startup_transition',{})
    ramp_duration=transition.get('duration_s',2.) if mode=='droid' and transition.get('enabled',False) else 0.
    if ramp_duration:report('DROID 시작 램프 %.2f초 · 팔 action 0→100%% · 그리퍼 절대 위치 유지'%ramp_duration)
    for i,command in enumerate(commands):
        if i:due+=float(times[i]-previous_time)
        previous_time=float(times[i])
        wait=due-clock()
        if wait>0:sleep(wait)
        if clock()-due>cfg['robot']['max_lateness_s']:
            raise RuntimeError('재생 처리 지연이 제한을 넘었습니다. 밀린 명령을 몰아서 보내지 않습니다.')
        state=backend.state()
        if clock()-due>cfg['robot']['max_lateness_s']:
            raise RuntimeError('로봇 상태 조회가 지연됐습니다. 재생을 중단합니다.')
        if mode=='droid':
            # Replay-only monitor; never alter the saved action or replace it
            # with a command derived from the recorded target.
            # The startup ramp deliberately delays motion. Keep the same
            # spatial bound but allow at most its duration of reference lag.
            deviation,reference_index=recorded_path_deviation(episode['measured'],times,i,
                state['joint_positions'],ramp_duration)
            joint=int(np.argmax(np.abs(deviation)))
            if abs(deviation[joint])>cfg['robot']['max_original_target_error_rad']+1e-6:
                raise RuntimeError('DROID 재생 경로 이탈: 프레임 %d, 비교 프레임 %d, 허용 지연 %.2f초, '
                                   'J%d, 기록 경로 대비 %+.4frad, 제한=%.4frad. '
                                   '시작 램프 이후에도 저장 상대 명령 재생은 경로가 달라질 수 있습니다.'%
                                   (i,reference_index,ramp_duration,joint+1,deviation[joint],
                                    cfg['robot']['max_original_target_error_rad']))
            if ramp_duration:
                fraction=min(1.,max(0.,(clock()-started)/ramp_duration))
                gain=10*fraction**3-15*fraction**4+6*fraction**5
                command=command.copy();command[:7]*=gain
        if mode=='droid_reconstruct':
            # Do not normalize/clamp the stored action before undoing its
            # conversion: the source exporter retained commands above 1.
            target=episode['measured'][i,:7]+.2*episode['action'][i,:7]
            command=np.r_[(target-np.asarray(state['joint_positions']))/.2,episode['action'][i,7]]
        else:target=command[:7]
        if mode in ('original','droid_reconstruct') and np.max(np.abs(target-np.asarray(state['joint_positions'])))>cfg['robot']['max_original_target_error_rad']+1e-6:
            error=target-np.asarray(state['joint_positions']);joint=int(np.argmax(np.abs(error)))
            raise RuntimeError('목표오차 제한 초과: 프레임 %d, J%d, 오차=%+.4frad, 제한=%.4frad, 목표=%.4f, 측정=%.4f'%
                (i,joint+1,error[joint],cfg['robot']['max_original_target_error_rad'],target[joint],state['joint_positions'][joint]))
        backend.send(command,mode)
        if clock()-due>cfg['robot']['max_lateness_s']:
            raise RuntimeError('로봇 명령 처리가 지연됐습니다. 재생을 중단합니다.')
        if clock()-last_report>=1 or i==len(commands)-1:
            note=(' · 기록 경로 지연 %.2f초'%(times[i]-times[reference_index])) if mode=='droid' else ''
            report('재생 %d/%d · %.1f/%.1f초%s'%(i+1,len(commands),times[i],episode['duration_s']/speed,note))
            last_report=clock()
        # A delayed RPC shifts the timeline instead of emitting catch-up bursts.
        due=max(due,clock()-1/(episode['fps']*speed))
    sleep(1/(episode['fps']*speed))


def startup_transition(episode,cfg,backend,clock=time.monotonic,sleep=time.sleep,report=print):
    transition=cfg['replay'].get('startup_transition',{})
    mode=cfg['replay']['mode']
    if not transition.get('enabled',False) or mode=='droid':return
    initial=np.asarray(backend.state()['joint_positions'],float)
    target=(episode['original'][0,:7] if mode=='original' else
            episode['measured'][0,:7]+.2*episode['action'][0,:7])
    # Quintic smoothstep has zero endpoint velocity/acceleration and peak
    # normalized velocity 1.875. Increase duration for larger displacements.
    duration=max(transition.get('duration_s',2.),
                 1.875*float(np.max(np.abs(target-initial)))/transition.get('max_joint_speed_rad_s',.15))
    report('첫 목표 연결 %.2f초 · 최대 변화 %.4frad'%(duration,float(np.max(np.abs(target-initial)))))
    start=clock();period=1/episode['fps']
    while True:
        cycle=clock();fraction=min(1.,max(0.,(cycle-start)/duration))
        alpha=10*fraction**3-15*fraction**4+6*fraction**5
        waypoint=initial+alpha*(target-initial)
        state=backend.state();current=np.asarray(state['joint_positions'])
        if np.max(np.abs(waypoint-current))>cfg['robot']['max_original_target_error_rad']+1e-6:
            raise RuntimeError('첫 목표 연결 중 목표오차 제한을 초과했습니다.')
        if clock()-cycle>cfg['robot']['max_lateness_s']:raise RuntimeError('첫 목표 연결 중 상태 조회가 지연됐습니다.')
        arm=waypoint if mode=='original' else (waypoint-current)/.2
        backend.send(np.r_[arm,episode['action'][0,7]],mode)
        if clock()-cycle>cfg['robot']['max_lateness_s']:raise RuntimeError('첫 목표 연결 중 명령 처리가 지연됐습니다.')
        if fraction>=1:break
        sleep(max(period-(clock()-cycle),0.))
    backend.wait_settled(target)
    report('첫 목표 도착·정지 확인 완료. frame 0부터 재생합니다.')


def execute(episode,cfg):
    # Reject this mode before connecting, initializing controllers or HOME.
    if cfg['replay']['mode']=='droid' and not cfg['replay'].get('allow_open_loop_droid',False):
        raise RuntimeError('droid 원본 상대 명령 재생은 기본 비활성화됐습니다. '
                           '--mode droid_reconstruct를 사용하세요. 로봇에는 연결하지 않았습니다.')
    with ExitStack() as stack:
        for name in ('collect_data.lock','cam_cali.lock'):
            path=PRIVATE_ROOT/'.cache'/name;path.parent.mkdir(exist_ok=True)
            handle=stack.enter_context(path.open('a'))
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('수집/보정/다른 replay가 실행 중입니다. 먼저 종료하세요.')
        ensure_no_ros_controller()
        backend=Backend(cfg)
        try:
            backend.validate_contract();backend.prepare(episode)
            startup_transition(episode,cfg,backend)
            playback(episode,cfg,backend)
            print('재생 완료. 현재 자세를 유지합니다.',flush=True)
        finally:
            try:backend.hold()
            except Exception as exc:print('자세 유지 확인 실패: '+type(exc).__name__,flush=True)
            backend.close()


def main():
    parser=argparse.ArgumentParser(description='원본 목표각 / 공식 DROID joint_velocity replay')
    parser.add_argument('command',nargs='?',choices=['run','check','list'],default='run')
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--mode',choices=['original','droid','droid_reconstruct'])
    parser.add_argument('--episode',type=int)
    parser.add_argument('--filter',dest='initial_filter',action='store_true',
                        help='초기 보간/original·reconstruct 또는 DROID 시작 action 램프 적용')
    try:
        args=parser.parse_args();cfg=settings(args);root=cfg['dataset']['root']
        if args.command=='list':
            for row in episode_rows(root):print('episode %d · %d프레임'%(row['episode_index'],row['length']))
            return 0
        episode=load_episode(root,cfg['dataset']['episode_index'],cfg['replay']['timeline'])
        print('모드 %s · episode %d · %d프레임 · %.1f초 · %s 시간축'%(
            cfg['replay']['mode'],episode['index'],episode['length'],episode['duration_s']/cfg['replay']['speed'],cfg['replay']['timeline']),flush=True)
        print('초기 필터: '+('ON (--filter)' if cfg['replay']['startup_transition']['enabled'] else 'OFF'),flush=True)
        print('저장 action 중 절댓값 1 초과 프레임: %d'%episode['rescaled_frames'],flush=True)
        if cfg['replay']['mode']=='droid':
            transition=cfg['replay'].get('startup_transition',{})
            print('DROID 시작 램프: %s · 기록 측정 경로 이탈 제한 %.3frad'%(
                (str(transition.get('duration_s',2.))+'초') if transition.get('enabled',False) else 'OFF',
                cfg['robot']['max_original_target_error_rad']),flush=True)
            if transition.get('enabled',False):
                print('기록 경로 비교: 과거 최대 %.2f초 지연 허용(미래 프레임 제외)'%transition.get('duration_s',2.),flush=True)
        if cfg['replay']['mode']=='droid_reconstruct':
            restored=episode['measured'][:,:7]+.2*episode['action'][:,:7]
            print('DROID 목표 복원 모드 · 원본 목표각 복원 최대오차: %.3g rad'%
                  np.max(np.abs(restored-episode['original'][:,:7])),flush=True)
        if args.command=='check':print('검증 완료. NUC·카메라·GELLO 연결/모터 명령 없음.');return 0
        execute(episode,cfg);return 0
    except KeyboardInterrupt:
        print('\n재생을 중단했습니다.');return 130
    except Exception as exc:
        # RPC errors can include remote traces; expose no credentials/config.
        print('ERROR: '+(str(exc) if isinstance(exc,(ValueError,RuntimeError)) else type(exc).__name__),file=sys.stderr);return 1


if __name__=='__main__':sys.exit(main())
