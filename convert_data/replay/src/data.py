"""Read one finalized episode, without importing robot or camera drivers."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def episode_rows(root):
    rows=[]
    for path in sorted((root/'meta/episodes').rglob('*.parquet')):
        rows.extend(pq.read_table(path,columns=['episode_index','length'],use_threads=False).to_pylist())
    return sorted(rows,key=lambda row:row['episode_index'])


def droid_delta(command):
    """Offline reference only; live commands are interpreted by NUC DROID."""
    command=np.asarray(command,dtype=float)
    return .2*command/max(1.,float(np.max(np.abs(command))))


def load_episode(root,index,timeline):
    info=json.loads((root/'meta/info.json').read_text())
    if info['features']['action'].get('names')!=['joint_velocity_'+str(i) for i in range(7)]+['gripper_position']:
        raise ValueError('데이터셋 action이 지원하는 DROID 7관절+그리퍼 형식이 아닙니다.')
    candidates=[row for row in episode_rows(root) if row['episode_index']==index]
    if len(candidates)!=1:raise ValueError('해당 에피소드가 없거나 중복됩니다: '+str(index))
    columns=['episode_index','frame_index','action','source.action.recorded',
             'observation.state','timestamp','source.timestamp']
    rows=[]
    for path in sorted((root/'data').rglob('*.parquet')):
        rows.extend(pq.read_table(path,columns=columns,filters=[('episode_index','=',index)],
                                  use_threads=False).to_pylist())
    rows.sort(key=lambda row:row['frame_index'])
    if len(rows)!=candidates[0]['length'] or [r['frame_index'] for r in rows]!=list(range(len(rows))):
        raise ValueError('에피소드의 프레임 수/순서가 메타데이터와 다릅니다.')
    if not rows:raise ValueError('빈 에피소드입니다.')
    action=np.asarray([r['action'] for r in rows],float)
    original=np.asarray([r['source.action.recorded'] for r in rows],float)
    measured=np.asarray([r['observation.state'] for r in rows],float)
    if any(a.shape!=(len(rows),8) or not np.isfinite(a).all() for a in (action,original,measured)):
        raise ValueError('관절/그리퍼 데이터는 유한한 8차원 값이어야 합니다.')
    if not np.allclose(action[:,:7],(original[:,:7]-measured[:,:7])/.2,rtol=1e-5,atol=2e-6):
        raise ValueError('action이 저장된 원본 목표각·측정각의 DROID 변환식과 다릅니다.')
    if not np.array_equal(action[:,7],original[:,7]) or np.any((action[:,7]<0)|(action[:,7]>1)):
        raise ValueError('그리퍼 명령은 두 모드에서 동일한 0~1 절대 위치여야 합니다.')
    times=np.asarray([r['timestamp' if timeline=='output' else 'source.timestamp'] for r in rows],float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('재생 timestamp가 유효하지 않습니다.')
    fps=float(info['fps'])
    if not np.isclose(fps,15.):raise ValueError('현재 replay는 DROID의 15Hz 데이터셋을 지원합니다.')
    return dict(index=index,action=action,original=original,measured=measured,
                times=times-times[0],fps=fps,length=len(rows),
                duration_s=float(times[-1]-times[0]+1/fps),
                rescaled_frames=int(np.sum(np.max(np.abs(action[:,:7]),axis=1)>1)))
