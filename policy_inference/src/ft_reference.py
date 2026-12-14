"""Audit FT normalization against the selected local raw coffee episodes."""
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

REFERENCE='action_reference.json'
MODEL_FILES=('train_config.json','policy_preprocessor.json','policy_postprocessor.json',
             'policy_preprocessor_step_3_normalizer_processor.safetensors',
             'policy_postprocessor_step_0_unnormalizer_processor.safetensors')


def signatures(checkpoint):
    return {name:hashlib.sha256((checkpoint/name).read_bytes()).hexdigest() for name in MODEL_FILES}


def validate_primary(saved,reference):
    for prefix in ('action','observation.state'):
        stats=reference.get('stats',{}).get(prefix,{})
        for name in ('count','min','max','mean','std'):
            if name not in stats:raise ValueError('FT 검증 기록에 필수 통계가 없습니다: '+prefix+'.'+name)
            value=stats[name]
            actual=np.asarray(saved.get(prefix+'.'+name,[]))
            expected=np.asarray(value)
            if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.allclose(actual,expected,atol=1e-6,rtol=1e-6):
                raise ValueError('FT 선택 에피소드 통계 불일치: '+prefix+'.'+name)


def load_reference(checkpoint,saved):
    path=checkpoint/REFERENCE
    if not path.is_file():return None
    ref=json.loads(path.read_text())
    if ref.get('version')!=1 or ref.get('model_signatures')!=signatures(checkpoint):
        raise ValueError('FT 통계 검증 기록이 현재 체크포인트와 다릅니다.')
    if ref.get('action_space')!='joint_velocity' or ref.get('formula')!='(target - measured) / 0.2':
        raise ValueError('지원하지 않는 FT 검증 기록입니다.')
    training=json.loads((checkpoint/'train_config.json').read_text())
    if ref.get('episodes')!=training['dataset'].get('episodes'):
        raise ValueError('FT 검증 기록의 에피소드 선택이 다릅니다.')
    validate_primary(saved,ref)
    return ref


def build_reference(checkpoint,dataset):
    import pyarrow as pa
    import pyarrow.parquet as pq
    checkpoint=Path(checkpoint);dataset=Path(dataset)
    training=json.loads((checkpoint/'train_config.json').read_text())
    episodes=training['dataset'].get('episodes')
    if training.get('normalization_stats')!='ft' or not episodes:
        raise ValueError('명시적으로 선택한 FT 에피소드가 필요합니다.')
    rows=[];sources=[]
    columns=['episode_index','frame_index','action','observation.joint_positions','observation.gripper_position']
    for path in sorted((dataset/'data').rglob('*.parquet')):
        table=pq.read_table(path,columns=columns)
        selected=table.filter(pa.compute.is_in(table['episode_index'],value_set=pa.array(episodes)))
        if not len(selected):continue
        rows.extend(selected.to_pylist())
        sources.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if set(r['episode_index'] for r in rows)!=set(episodes):raise ValueError('선택한 원본 에피소드가 없습니다.')
    rows.sort(key=lambda r:(r['episode_index'],r['frame_index']))
    target=np.asarray([r['action'] for r in rows],np.float32)
    q=np.asarray([r['observation.joint_positions'] for r in rows],np.float32)[:,:7]
    g=np.asarray([r['observation.gripper_position'] for r in rows],np.float32).reshape(-1,1)
    state=np.c_[q,g];action=np.c_[(target[:,:7]-q)/.2,target[:,7]]
    episode=np.asarray([r['episode_index'] for r in rows]);keep=np.ones(len(rows),bool)
    # Converter's sustained_joint_and_command_and_gripper_pause/v1:
    # a stationary frame has quiet transitions on BOTH sides; retain two edges.
    for ep in episodes:
        ix=np.flatnonzero(episode==ep);a=action[ix];s=state[ix]
        quiet=(np.max(np.abs(np.diff(s[:,:7],axis=0)),axis=1)<.002)&(np.max(np.abs(np.diff(a[:,:7],axis=0)),axis=1)<.02)&(np.abs(np.diff(s[:,7]))<.005)&(np.abs(np.diff(a[:,7]))<.005)
        idle=np.r_[False,quiet]&np.r_[quiet,False]
        edges=np.diff(np.r_[False,idle,False].astype(int))
        for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if end-start>=8:keep[ix[start+2:end-2]]=False
    stats={}
    for prefix,array in [('action',action[keep]),('observation.state',state[keep])]:
        stats[prefix]={name:value.tolist() for name,value in {
            'count':np.array([len(array)]),'min':array.min(0),'max':array.max(0),
            'mean':array.mean(0,dtype=np.float64),'std':array.std(0,dtype=np.float64)}.items()}
    ref={'version':1,'model_signatures':signatures(checkpoint),'action_space':'joint_velocity',
         'formula':'(target - measured) / 0.2','episodes':episodes,'raw_rows':len(rows),
         'retained_rows':int(keep.sum()),'stats':stats,'source_files':sources,
         'target_mean':target[keep].mean(0,dtype=np.float64).tolist(),
         'pause_filter':'sustained_joint_and_command_and_gripper_pause/v1',
         'frame_digest':hashlib.sha256(np.array([(r['episode_index'],r['frame_index']) for i,r in enumerate(rows) if keep[i]],dtype=np.int64).tobytes()).hexdigest()}
    saved=load_file(checkpoint/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
    validate_primary(saved,ref)  # Never install a reference that fails to match.
    output=checkpoint/REFERENCE;temporary=checkpoint/(REFERENCE+'.tmp')
    temporary.write_text(json.dumps(ref,indent=2)+'\n');temporary.replace(output)
    return ref
