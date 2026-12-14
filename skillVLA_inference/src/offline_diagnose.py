"""Compare actual model outputs on identical saved inputs, without robot IO."""
import gc
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from configuration import ROOT
from common import load_config as load_pi05_config
from model import LeRobotPolicy
from policy import SkillPolicy
from diagnostics import droid_delta,json_value


def samples(cfg):
    root=Path(cfg['paths']['sample_dataset'])
    info=json.loads((root/'meta/info.json').read_text())
    table=pq.read_table(sorted((root/'data').rglob('*.parquet'))[0],
                        columns=['observation.state','action'],use_threads=False)
    indices=cfg.get('diagnostics',{}).get('sample_frames',[0,30,90,180])
    indices=sorted(set(int(i) for i in indices if 0<=i<table.num_rows))
    if not indices:raise ValueError('비교할 저장 관측이 없습니다.')
    rows=table.to_pylist();images={}
    for key in ('image','wrist_image'):
        path=root/info['video_path'].format(video_key='observation.images.'+key,chunk_index=0,file_index=0)
        frames={}
        with av.open(str(path)) as container:
            for index,frame in enumerate(container.decode(video=0)):
                if index in indices:frames[index]=frame.to_ndarray(format='rgb24')
                if index>=max(indices):break
        if len(frames)!=len(indices):raise ValueError('영상과 관측 프레임 수가 일치하지 않습니다.')
        images[key]=frames
    result=[]
    for index in indices:
        state=np.asarray(rows[index]['observation.state'],np.float32)
        obs={'observation/joint_position':state[:7],
             'observation/gripper_position':state[7:8],
             'observation/exterior_image_1_left':images['image'][index],
             'observation/wrist_image_left':images['wrist_image'][index],
             'prompt':cfg['policy']['instruction']}
        result.append((index,obs,np.asarray([r['action'] for r in rows[index:index+15]],np.float32)))
    return result


def metrics(actions):
    arm=np.asarray(actions)[:,:7]
    return {'max_abs_action':float(np.max(np.abs(arm))),
            'mean_abs_action':float(np.mean(np.abs(arm))),
            'max_abs_per_joint':np.max(np.abs(arm),axis=0),
            'max_target_delta_rad':float(np.max(np.abs([droid_delta(a) for a in actions])))}


def run(cfg):
    data=samples(cfg);steps=cfg['skill']['n_action_steps']
    report={'motor_commands_sent':False,'input_dataset':cfg['paths']['sample_dataset'],
            'note':'Identical fixed observations; no dynamics, no robot, no speed tuning. Not a live rollout diagnosis.',
            'compared_steps_per_sample':steps,'samples':[],
            'predictor':cfg['paths']['predictor_checkpoint'],'vsa':cfg['paths']['vsa_checkpoint']}
    skill=SkillPolicy(cfg)
    for index,original,recorded in data:
        obs={**original,'rollout_id':'diagnose_'+str(index),'ack_id':0,'executed_action':None}
        torch.manual_seed(0);actions=[];normalized=[];timing=[];statuses=[]
        for i in range(steps):
            result=skill.infer(obs);a=result['actions'][0]
            actions.append(a.copy());normalized.append(result['diagnostics']['normalized_action'])
            timing.append(result['policy_timing']['infer_ms']);statuses.append(result['skill_status'])
            obs.update(ack_id=i+1,executed_action=a)
        report['samples'].append({'frame':index,'recorded_actions':recorded[:steps],
            'recorded_metrics':metrics(recorded[:steps]),'skillvla_actions':np.array(actions),
            'skillvla_normalized_actions':np.array(normalized),'skillvla_metrics':metrics(actions),
            'skillvla_inference_ms':timing,'skill_status':statuses})
    del skill;gc.collect();torch.cuda.empty_cache()
    pi_cfg=load_pi05_config(cfg['paths']['pi05_config'])
    # Both adapters see exactly the same task/images/state. Only the policy and
    # its own saved normalization differ; do not transplant either one's stats.
    report['pi05_checkpoint']=pi_cfg['paths']['checkpoint']
    pi_cfg['policy'].update(image_width=cfg['policy']['image_width'],image_height=cfg['policy']['image_height'])
    pi=LeRobotPolicy(pi_cfg)
    if pi.contract['action_space']!='joint_velocity':
        raise ValueError('비교 대상 pi05도 joint_velocity 체크포인트여야 합니다.')
    for sample,(_,obs,_) in zip(report['samples'],data,strict=True):
        torch.manual_seed(0);normalized=[];post=pi.post
        def capture(action):
            normalized.append(action.detach().float().cpu().numpy().copy())
            return post(action)
        pi.post=capture
        try:result=pi.infer(obs)
        finally:pi.post=post
        actions=result['actions'][:steps]
        sample.update(pi05_actions=actions,pi05_normalized_actions=np.concatenate(normalized)[:steps],
                      pi05_metrics=metrics(actions),pi05_inference_ms=result['policy_timing']['infer_ms'])
        print('frame %d | 평균|action| SkillVLA %.4f / pi05 %.4f / 기록 %.4f | 최대 목표변화 %.4f / %.4f rad'%(
            sample['frame'],sample['skillvla_metrics']['mean_abs_action'],
            sample['pi05_metrics']['mean_abs_action'],sample['recorded_metrics']['mean_abs_action'],
            sample['skillvla_metrics']['max_target_delta_rad'],sample['pi05_metrics']['max_target_delta_rad']),flush=True)
    output=ROOT/'.cache/model_comparison.json'
    output.write_text(json.dumps(report,default=json_value,ensure_ascii=False,indent=2)+'\n')
    print('로봇 명령 없이 비교 완료: '+str(output),flush=True)
