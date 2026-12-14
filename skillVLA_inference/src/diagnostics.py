"""Bounded local diagnostics; observe existing RPCs without issuing new ones."""
import json
from logging.handlers import RotatingFileHandler
import logging
import time

import numpy as np


def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def droid_delta(action):
    arm=np.asarray(action,dtype=float)[:7]
    return .2*arm/max(1.,float(np.max(np.abs(arm))))


class TraceBackend:
    def __init__(self,backend,path,cfg,filter_enabled):
        self.backend=backend;self.context={};self.state_value=None
        self.last_send=None;self.last_q=None;self.log_warning=False
        self.handler=RotatingFileHandler(path,mode='a',maxBytes=8*1024*1024,backupCount=1)
        self.handler.setFormatter(logging.Formatter('%(message)s'))
        self.event('session',skill=cfg['skill'],filter_enabled=filter_enabled,
                   predictor=cfg['paths']['predictor_checkpoint'],vsa=cfg['paths']['vsa_checkpoint'])

    def __getattr__(self,name):return getattr(self.backend,name)

    def event(self,event,**fields):
        try:
            record={'event':event,'monotonic_s':time.monotonic(),**fields}
            self.handler.emit(logging.LogRecord('skillvla_diagnostics',logging.INFO,'',0,
                json.dumps(record,default=json_value,ensure_ascii=False),(),None))
        except Exception as exc:
            if not self.log_warning:print('진단 기록 실패: '+str(exc),flush=True)
            self.log_warning=True

    def begin_rollout(self):
        self.last_send=None;self.last_q=None;self.context={}
        self.event('rollout_start')

    def state(self):
        value=self.backend.state();self.state_value=value
        return value

    def send(self,action,mode):
        started=time.monotonic();state=self.state_value or {}
        q=np.asarray(state.get('joint_positions',[]),float)
        result=self.backend.send(action,mode)
        ended=time.monotonic()
        target=result.get('joint_position') if isinstance(result,dict) else None
        self.event('command',**self.context,
            send_start_s=started,rpc_ms=(ended-started)*1000,
            command_interval_ms=None if self.last_send is None else (started-self.last_send)*1000,
            observation_to_send_ms=(started-self.context.get('observation_monotonic_s',started))*1000,
            measured_before_send=q,measured_velocity=state.get('joint_velocities'),
            measured_change=None if self.last_q is None else q-self.last_q,
            sent_action=np.asarray(action),backend_mode=mode,
            expected_droid_delta_rad=droid_delta(action) if mode=='droid' else None,
            nuc_target_joint_position=target,
            target_minus_pc_measured=None if target is None or q.shape!=(7,) else np.asarray(target)-q)
        self.last_send=started;self.last_q=q.copy()
        return result

    def close_trace(self):self.handler.close()
