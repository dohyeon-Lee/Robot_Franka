"""Extend the existing ROS bridge with per-episode reset and action receipts."""
import json
from collections import OrderedDict
from pathlib import Path
import time
import uuid

import numpy as np

from configuration import ROOT
import bridge as robot_bridge


def node_class(module,cfg,backend,filter_enabled):
    Base=robot_bridge.node_class(module,cfg,backend,filter_enabled)
    class SkillNode(Base):
        def __init__(self):
            self.ack_id=0;self.executed_action=None;self.skill_status=[];self.last_skill=None
            # Episode numbers restart at 1 on reconnect. Reset the warm server's queue too.
            self._session_id = uuid.uuid4().hex
            self.viewer=None
            self._viewer_stamps={};self._viewer_calibration=OrderedDict()
            self._overlay_frames=[];self._overlay_pending={}
            super().__init__()
            options=dict(cfg.get('viewer',{}))
            options['reference_directory']=cfg.get('paths',{}).get('reference_demo','')
            if options.get('enabled',True):
                from viewer import Viewer
                try:self.viewer=Viewer(self._viewer_snapshot,options,cfg['skill'])
                except Exception as exc:print('카메라 화면 시작 실패: '+str(exc),flush=True)
                if options.get('full_skill_trajectory',True):
                    from std_msgs.msg import String
                    self.create_subscription(String,'/droid_ros/camera_calibration',self._on_viewer_calibration,1)

        def create_subscription(self,msg_type,topic,callback,qos_profile,*args,**kwargs):
            if '/camera/' in topic and msg_type.__name__ in ('Image','CompressedImage'):
                camera=topic.split('/camera/',1)[1].split('/',1)[0];original=callback
                def callback(msg):
                    original(msg)
                    stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
                    with self._lock:self._viewer_stamps[camera]=stamp
            return super().create_subscription(msg_type,topic,callback,qos_profile,*args,**kwargs)

        def _on_viewer_calibration(self,msg):
            try:
                packet=json.loads(msg.data);stamp=int(packet['stamp_ns'])
                with self._lock:
                    self._viewer_calibration[stamp]=packet
                    camera=packet.get('cameras',{}).get(self._exterior_cam)
                    for record in self._overlay_pending.pop(stamp,[]):record['camera']=camera
                    while len(self._viewer_calibration)>60:self._viewer_calibration.popitem(last=False)
            except (ValueError,KeyError,TypeError):pass

        def _viewer_snapshot(self):
            with self._lock:
                frames={'external':self._exterior_image,'wrist':self._wrist_image}
                stamp=self._viewer_stamps.get(self._exterior_cam)
                packet=self._viewer_calibration.get(stamp,{})
                calibration=packet.get('cameras',{}).get(self._exterior_cam)
            return frames,{'running':bool(self._running),'rollout':int(self._episode_count),
                'step':int(self._current_step),'max_steps':int(self._max_timesteps),
                'error':self._last_episode_error or '', 'external_calibration':calibration}

        def _capture_viewer_camera_metadata(self):
            # Called by the existing bridge under the same lock as RGB copies.
            stamp=self._viewer_stamps.get(self._exterior_cam)
            packet=self._viewer_calibration.get(stamp,{})
            return {'external_stamp_ns':stamp,
                    'camera':packet.get('cameras',{}).get(self._exterior_cam)}

        def _start_inference(self):
            if self._running:return
            self.ack_id=0;self.executed_action=None;self.skill_status=[];self.last_skill=None
            self._overlay_frames=[]
            with self._lock:self._overlay_pending={}
            if self.viewer is not None:self.viewer.reset()
            backend.begin_rollout()
            super()._start_inference()

        def _get_current_observation(self):
            obs=super()._get_current_observation()
            obs.update(rollout_id=f'{self._session_id}:{self._episode_count}',ack_id=self.ack_id,
                       executed_action=self.executed_action)
            backend.context={'rollout':self._episode_count,'step':self._current_step,
                'observation_monotonic_s':time.monotonic(),
                'observation_joint_position':obs['observation/joint_position'],
                'observation_gripper_position':obs['observation/gripper_position']}
            return obs

        def _on_action_sent(self,action):
            self.executed_action=np.asarray(action,np.float32);self.ack_id+=1

        def _load_remote_policy(self):
            super()._load_remote_policy()
            if self._policy is None:return
            meta=self._policy.get_server_metadata()
            if meta.get('policy_type')!='skillvla_predictor_vsa':
                self._policy=None;raise RuntimeError('SkillVLA 서버가 아닙니다.')
            infer=self._policy.infer
            def tracked(obs):
                started=time.monotonic()
                try:
                    result = infer(obs)
                except Exception as exc:
                    self._last_episode_error = f'Inference failed: {exc}'
                    raise
                status=result.get('skill_status',{})
                backend.context.update(inference_roundtrip_ms=(time.monotonic()-started)*1000,
                    policy_timing=result.get('policy_timing'),skill=status,
                    model_diagnostics=result.get('diagnostics'),raw_policy_action=result['actions'][0])
                self.skill_status.append(status)
                frame_index=obs.get('_overlay_frame_index')
                if frame_index is not None:
                    self._overlay_frames[frame_index].update(prediction=status,
                        trajectory=result.get('full_skill_trajectory'))
                if self.viewer is not None:
                    self.viewer.prediction(status,rollout=self._episode_count,step=self._current_step,
                        infer_ms=float(result.get('policy_timing',{}).get('infer_ms',0.)),
                        trajectory=result.get('full_skill_trajectory'),trajectory_note=result.get('trajectory_note',''))
                if status.get('skill_index')!=self.last_skill:
                    self.last_skill=status.get('skill_index')
                    print('[SkillVLA] skill %s · code %s · UV %s'%(
                        self.last_skill,status.get('code'),status.get('uv')),flush=True)
                return result
            self._policy.infer=tracked

        def destroy_node(self):
            if self.viewer is not None:
                try:self.viewer.close()
                except Exception as exc:print('카메라 화면 정리 실패: '+str(exc),flush=True)
                self.viewer=None
            return super().destroy_node()

        def _publish_action(self,action):
            try:return super()._publish_action(action)
            except Exception as exc:
                backend.event('command_error',error=str(exc),**backend.context)
                raise

        def _video_frame_from_observation(self,obs):
            frame=super()._video_frame_from_observation(obs)
            if frame is not None and cfg['policy'].get('record_overlay_video',True):
                image=obs['observation/exterior_image_1_left']
                record={'step':int(self._current_step),'external_size':[image.shape[1],image.shape[0]],
                    **obs.get('_viewer_camera_metadata',{}),'prediction':None,'trajectory':None}
                obs['_overlay_frame_index']=len(self._overlay_frames)
                self._overlay_frames.append(record)
                if record.get('camera') is None and record.get('external_stamp_ns') is not None:
                    stamp=record['external_stamp_ns']
                    with self._lock:
                        record['camera']=self._viewer_calibration.get(stamp,{}).get('cameras',{}).get(self._exterior_cam)
                        if record['camera'] is None:
                            self._overlay_pending.setdefault(stamp,[]).append(record)
                            while len(self._overlay_pending)>120:self._overlay_pending.pop(next(iter(self._overlay_pending)))
            return frame

        def save_last_episode_video(self,success,instruction):
            video=super().save_last_episode_video(success,instruction)
            if video is not None:
                path=Path(video).with_suffix('.json');data=json.loads(path.read_text())
                data.update(predictor_checkpoint=cfg['paths']['predictor_checkpoint'],
                            vsa_checkpoint=cfg['paths']['vsa_checkpoint'],
                            skill_settings=cfg['skill'],skill_status=self.skill_status)
                if cfg['policy'].get('record_overlay_video',True):
                    from overlay_video import save_overlay_video
                    overlay=Path(video).with_name(Path(video).stem+'_overlay.mp4')
                    try:
                        print('UV/full-skill 표시 영상 저장 중...',flush=True)
                        data['overlay_video']=save_overlay_video(overlay,self._episode_video_frames,
                            self._overlay_frames,fps=self._eval_video_fps,
                            max_width=cfg.get('viewer',{}).get('max_width',960))
                        print('Saved overlay video: '+str(overlay),flush=True)
                    except Exception as exc:
                        data['overlay_error']=str(exc)
                        print('표시 영상 저장 실패 (원본은 저장됨): '+str(exc),flush=True)
                path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
            self._overlay_frames=[]
            with self._lock:self._overlay_pending={}
            return video
    return SkillNode


def run(cfg,backend,params,filter_enabled):
    from diagnostics import TraceBackend
    path=ROOT/'.cache/control_trace.jsonl'
    # Append a session marker on reconnect. TraceBackend bounds the log size.
    trace=TraceBackend(backend,path,cfg,filter_enabled)
    print('명령/시간 진단 기록: '+str(path),flush=True)
    try:return robot_bridge.run(cfg,trace,params,filter_enabled,factory=node_class)
    finally:trace.close_trace()
