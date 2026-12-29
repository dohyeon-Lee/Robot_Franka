"""Subclass the existing DROID inference node; retain its rollout/chunk loop."""
from pathlib import Path
import select
import sys
import threading
import time

import numpy as np

from common import SessionCleanupError,PRIVATE_ROOT,ROOT,existing_module


def node_class(module,cfg,backend,filter_enabled):
    class LeRobotInferenceNode(module.OpenPIInferenceNode):
        def __init__(self):
            self.receipts={};self.backend=backend;self.filter_started=0.;self.filter_origin=None
            self.filter_first_command=None
            self.contract=cfg['_action_contract']
            super().__init__()

        def _load_remote_policy(self):
            super()._load_remote_policy()
            if self._policy is not None and self._policy.get_server_metadata().get('action_space')!=self.contract['action_space']:
                self._policy=None
                raise RuntimeError('모델 서버와 로봇 실행기의 action 형식이 다릅니다.')

        def create_subscription(self,msg_type,topic,callback,qos_profile,*args,**kwargs):
            if '/camera/' in topic or topic.endswith(('/joint_positions','/gripper_position')):
                original=callback
                def callback(msg):
                    original(msg);self.receipts[topic]=time.monotonic()
                if msg_type.__name__ in ('Image','CompressedImage'):
                    from rclpy.qos import QoSProfile,ReliabilityPolicy
                    qos_profile=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
            return super().create_subscription(msg_type,topic,callback,qos_profile,*args,**kwargs)

        def stale_topics(self):
            topics=['/droid_ros/joint_positions','/droid_ros/gripper_position',
                    '/droid_ros/camera/side_view_1_left/image_raw/compressed',
                    '/droid_ros/camera/wrist_left/image_raw/compressed']
            return [t for t in topics if time.monotonic()-self.receipts.get(t,-1e20)>cfg['policy']['observation_max_age_s']]

        def _observation_ready(self):return super()._observation_ready() and not self.stale_topics()

        def _get_current_observation(self):
            stale=self.stale_topics()
            if stale:raise RuntimeError('관측 수신 중단: '+', '.join(stale))
            # Existing callbacks already decode RGB. Send native images to the
            # LeRobot adapter so it reproduces the training storage resize.
            with self._lock:
                ext=self._exterior_image.copy();wrist=self._wrist_image.copy()
                snapshot=getattr(self,'_capture_viewer_camera_metadata',None)
                camera_snapshot=snapshot() if snapshot is not None else None
            state=self.backend.state()
            obs={'observation/exterior_image_1_left':ext,'observation/wrist_image_left':wrist,
                    'observation/joint_position':np.asarray(state['joint_positions'],np.float32),
                    'observation/gripper_position':np.asarray([state['gripper_position']],np.float32),
                    'prompt':self._instruction}
            if camera_snapshot is not None:obs['_viewer_camera_metadata']=camera_snapshot
            return obs

        def _start_inference(self):
            if self._running:return
            self.filter_started=time.monotonic();self.filter_origin=None
            self.filter_first_command=None
            super()._start_inference()

        def _publish_action(self,action):
            if self._stop_event.is_set():return
            stale=self.stale_topics()
            if stale:raise RuntimeError('명령 전 관측 수신 중단: '+', '.join(stale))
            action=np.asarray(action,float).reshape(-1)
            if action.shape!=(8,) or not np.isfinite(action).all():raise ValueError('정책 action 형식 오류')
            state=self.backend.state()  # Fresh hardware timestamp + running controller check.
            action=action.copy()
            action[7]=np.clip(action[7],0.,cfg['policy'].get('gripper_max_closure',1.))
            if filter_enabled:
                now=time.monotonic();settings=cfg['policy'].get('startup_filter')
                if settings is not None:
                    if self.filter_first_command is None:self.filter_first_command=now
                    fraction=(now-self.filter_first_command-settings['hold_s'])/settings['ramp_s']
                else:fraction=(now-self.filter_started)/2.
                fraction=min(1.,max(0.,fraction))
                gain=10*fraction**3-15*fraction**4+6*fraction**5
                if self.contract['action_space']=='joint_position':
                    if self.filter_origin is None:self.filter_origin=np.asarray(state['joint_positions'],float).copy()
                    action[:7]=self.filter_origin+gain*(action[:7]-self.filter_origin)
                else:action[:7]*=gain
            if self.contract['action_space']=='joint_position':
                error=action[:7]-np.asarray(state['joint_positions'])
                limit=cfg['robot']['max_original_target_error_rad']
                joint=int(np.argmax(np.abs(error)))
                if abs(error[joint])>limit:
                    raise RuntimeError('절대 목표각 오차 초과: J%d %.4frad (제한 %.4f)'%(joint+1,error[joint],limit))
            # The state RPC above may have blocked while Enter/Ctrl+C stopped
            # the rollout. Do not send its late command after that stop.
            if self._stop_event.is_set():return
            self.backend.send(action,self.contract['backend_mode'])
            on_sent=getattr(self,'_on_action_sent',None)
            if on_sent is not None:on_sent(action.copy())

        def _stop_inference(self):
            super()._stop_inference()
            self.backend.hold()

        def request_home(self):
            if self._running:raise RuntimeError('rollout을 중지한 후 HOME을 요청하세요.')
            self.backend.move_home(cfg['robot']['home_joints_rad'])

        def save_last_episode_video(self,success,instruction):
            if not cfg['policy']['record_video'] or not success:
                self._episode_video_frames=[]
                return None
            return super().save_last_episode_video(success,instruction)

        def _video_frame_from_observation(self,obs):
            if not cfg['policy']['record_video']:return None
            return super()._video_frame_from_observation(obs)

    return LeRobotInferenceNode


def prompt_line(prompt,finished):
    print(prompt,end='',flush=True)
    while not finished.is_set():
        readable,_,_=select.select([sys.stdin],[],[],.1)
        if readable:
            line=sys.stdin.readline()
            if not line:raise EOFError
            return line.strip()
    raise EOFError


def repeat_eval(module,node,finished):
    """Keep the existing rollout loop; ask only result + next start."""
    node._load_policy()
    if node._policy is None:raise RuntimeError('정책을 로딩하지 못했습니다.')
    instruction=prompt_line('Language instruction [%s]: '%node._instruction,finished) or node._instruction
    if not instruction:raise ValueError('언어 지시가 비어 있습니다.')
    node._instruction=instruction
    while not finished.is_set():
        prompt_line('Press Enter to start evaluation. (Ctrl+C: 종료) ',finished)
        if finished.is_set():return
        node._start_inference()
        module._monitor_rollout(node)
        node._stop_inference()
        thread=getattr(node,'_inference_thread',None)
        if thread is not None and thread.is_alive():
            raise RuntimeError('추론 스레드가 아직 종료되지 않아 다음 HOME 복귀를 중단합니다.')
        if finished.is_set():return
        if getattr(node, '_last_episode_error', None):
            raise RuntimeError(f'Rollout failed. Automatic HOME blocked: {node._last_episode_error}')
        while True:
            answer=prompt_line('Was this rollout successful? [y/N] (Enter: 실패) ',finished).lower()
            if answer in ('y','yes','s','success'):success=True;break
            if answer in ('','n','no','f','failure','fail'):success=False;break
            print('성공이면 y, 실패이면 Enter를 누르세요.',flush=True)
        path=node.save_last_episode_video(success,instruction)
        if path is not None:print('Saved video: '+str(path),flush=True)
        if finished.is_set():return
        print('결과: %s. 같은 지시문으로 다음 실험 준비 · HOME 복귀.'%('성공' if success else '실패'),flush=True)
        node.backend.state()  # Do not restart a stopped controller for automatic HOME.
        node.request_home()


def run(cfg,backend,params,filter_enabled,*,factory=node_class):
    module=existing_module('dohyeon_existing_inference',PRIVATE_ROOT/'droid/ros2/droid_robot_env/droid_robot_env/openpi_inference_node.py')
    import rclpy
    rclpy.init(args=['--ros-args','--params-file',str(params)])
    node=None;finished=threading.Event()
    thread = None
    failures = []
    try:
        node=factory(module,cfg,backend,filter_enabled)()
        deadline=time.monotonic()+45
        while not node._observation_ready():
            if time.monotonic()>deadline:raise RuntimeError('카메라/상태 준비 시간 초과: '+', '.join(node.stale_topics()))
            rclpy.spin_once(node,timeout_sec=.1)
        def interact():
            try:repeat_eval(module,node,finished)
            except (EOFError,KeyboardInterrupt):pass
            except Exception as exc:failures.append(exc)
            finally:finished.set()
        thread=threading.Thread(target=interact,daemon=True);thread.start()
        while rclpy.ok() and not finished.is_set():rclpy.spin_once(node,timeout_sec=.1)
        if failures:
            raise failures[0]
    except KeyboardInterrupt:pass
    finally:
        finished.set()
        try:
            if node is not None:
                node._stop_event.set()
                if thread is not None:
                    thread.join(timeout=5)
                try:
                    # An RPC error in hold must not mask the original failure.
                    if not failures:
                        node._stop_inference()
                finally:
                    worker = getattr(node, '_inference_thread', None)
                    if worker is not None:
                        worker.join(timeout=5)
                    if any(t and t.is_alive() for t in (thread, worker)):
                        raise SessionCleanupError('Previous session thread still running. Retry blocked.')
                    try:
                        ws = getattr(getattr(node, '_policy', None), '_ws', None)
                        if ws is not None:
                            ws.close()
                    finally:
                        node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
