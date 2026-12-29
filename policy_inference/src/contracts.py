"""Check the saved DROID action statistics without assuming one dataset version."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def validate_stats(saved,training_dataset,reference=None,*,allow_recomputed_quantiles=False):
    if not training_dataset.startswith('droid/'):
        raise ValueError('지원하는 DROID 학습 데이터가 아닙니다.')
    spaces=[name for name in ('joint_velocity','joint_position') if re.search(r'(?:^|_)'+name+r'(?:_|$)',training_dataset.split('/')[-1])]
    if len(spaces)!=1:raise ValueError('체크포인트의 action 형식을 자동 판별할 수 없습니다.')
    space=spaces[0]
    def values(key,shape):
        value=np.asarray(saved.get(key,[]),dtype=np.float64)
        if value.shape!=shape or not np.isfinite(value).all():
            raise ValueError('체크포인트 통계 형식 오류: '+key)
        return value
    def same(a,b,label):
        if not np.allclose(a,b,rtol=1e-6,atol=1e-6):
            raise ValueError('DROID action 스케일 검증 실패: '+label)
    count=values('action.count',(1,))
    if count[0]<=0:raise ValueError('action 통계의 프레임 수가 비어 있습니다.')
    same(count,values('observation.state.count',(1,)),'observation.state count')
    if reference is not None:
        from ft_reference import validate_primary
        if space!=reference['action_space']:raise ValueError('학습 설정과 FT 검증 기록의 action 형식이 다릅니다.')
        validate_primary(saved,reference)
    else:
        same(count,values('source.action.recorded.count',(1,)),'source.action.recorded count')
        if space=='joint_velocity':same(count,values('derived.action.joint_velocity.count',(1,)),'derived count')
    for key in ('min','max','mean','std','q01','q10','q50','q90','q99'):
        action=values('action.'+key,(8,))
        if reference is not None:continue
        if key.startswith('q') and allow_recomputed_quantiles:continue
        if space=='joint_velocity':
            same(action[:7],values('derived.action.joint_velocity.'+key,(7,)),key+' joint command')
            same(action[7:],values('source.action.recorded.'+key,(8,))[7:],key+' absolute gripper')
        elif key in ('min','max','mean','std'):
            # FT quantiles can be recomputed on the non-idle subset, while
            # these saved moments still describe the original target column.
            same(action,values('source.action.recorded.'+key,(8,)),key+' absolute joint/gripper target')
    target=(np.asarray(reference['target_mean'])[:7] if reference is not None else values('source.action.recorded.mean',(8,))[:7])
    measured=values('observation.state.mean',(8,))[:7]
    actual=values('action.mean',(8,))[:7]
    expected=(target-measured)/.2 if space=='joint_velocity' else target
    if not np.allclose(actual,expected,rtol=1e-5,atol=3e-6):
        raise ValueError('action 평균이 판별된 '+space+' 형식과 일치하지 않습니다.')
    if values('action.min',(8,))[7]<0 or values('action.max',(8,))[7]>1:
        raise ValueError('절대 gripper 통계가 0~1 범위를 벗어납니다.')
    if allow_recomputed_quantiles:
        bounds=np.stack([values('action.'+key,(8,)) for key in ('min','q01','q10','q50','q90','q99','max')])
        if np.any(np.diff(bounds,axis=0)<-1e-5):raise ValueError('action quantile 순서가 잘못됐습니다.')
    return {'training_dataset':training_dataset,'frames':int(count[0]),
            'action_space':space,
            'backend_mode':'droid' if space=='joint_velocity' else 'original',
            'action_format':('DROID_normalized_joint_command7' if space=='joint_velocity' else 'absolute_joint_position7')+'_absolute_gripper1',
            'formula':'(recorded_target_joint_position - measured_joint_position) / 0.2' if space=='joint_velocity' else 'recorded_target_joint_position (radians)',
            'mean_identity_max_error':float(np.max(np.abs(actual-expected))),
            'saved_action_stats_consistent':True,
            'statistics_scope':'verified_selected_episodes' if reference is not None else 'source_corpus',
            'quantiles_recomputed':allow_recomputed_quantiles,
            'evidence':'Saved aggregate statistics are consistent; this is not a row-by-row training data audit.'}


def validate_checkpoint(checkpoint):
    checkpoint=Path(checkpoint)
    training=json.loads((checkpoint/'train_config.json').read_text())
    saved=load_file(checkpoint/'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
    from ft_reference import load_reference
    reference=load_reference(checkpoint,saved)
    dataset = training['dataset']['repo_id']
    # Both SNU FT snapshots use the PT normalizer. Its action quantiles
    # differ from the auxiliary derived column. Only accept this audited pair.
    snu_pt = (dataset == 'droid/coffee_making_snu_2_noops_joint_velocity_pi05_sel46b1884167c4edd3'
              and training.get('normalization_stats') == 'pt'
              and training.get('droid_idle_filter', {}).get('stage') == 'FT_PI05'
              and reference is None)
    if snu_pt:
        expected = '6c9bdea6ef5a6080f721fb6675e31ec06a343d797914085c599daff8f97dcf24'
        for filename in ('policy_preprocessor_step_3_normalizer_processor.safetensors',
                         'policy_postprocessor_step_0_unnormalizer_processor.safetensors'):
            if hashlib.sha256((checkpoint / filename).read_bytes()).hexdigest() != expected:
                raise ValueError('Unexpected SNU Pi0.5 PT normalization statistics')
    report = validate_stats(saved, dataset, reference, allow_recomputed_quantiles=snu_pt)
    if snu_pt:
        report['statistics_scope'] = 'pretraining'
        report['normalization_stats'] = 'pt'
    for name,registry in [('policy_preprocessor.json','relative_actions_processor'),
                          ('policy_postprocessor.json','absolute_actions_processor')]:
        for step in json.loads((checkpoint/name).read_text())['steps']:
            if step.get('registry_name')==registry and step.get('config',{}).get('enabled'):
                raise ValueError('활성 relative/absolute action 변환이 있는 체크포인트는 지원하지 않습니다.')
    pre=load_file(checkpoint/'policy_preprocessor_step_3_normalizer_processor.safetensors')
    for key,value in saved.items():
        if key.startswith('action.') and (key not in pre or not np.array_equal(value,pre[key])):
            raise ValueError('전처리와 역정규화의 action 통계가 다릅니다: '+key)
    report['checkpoint']=str(checkpoint)
    return report
