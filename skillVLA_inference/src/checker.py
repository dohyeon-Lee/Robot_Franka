"""Check skill-code identity, action units and saved processor coordinates."""
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from configuration import ROOT
from contracts import validate_stats


def processor_stats(folder,name,registry):
    steps=json.loads((folder/name).read_text())['steps']
    allowed = (registry,) if isinstance(registry, str) else registry
    matches = [s for s in steps if s.get('registry_name') in allowed]
    if len(matches) != 1 or not matches[0].get('state_file'):
        raise ValueError(f'Expected exactly one saved processor for {allowed} in {folder}')
    return load_file(folder / matches[0]['state_file'])


def check(cfg,*,require_weights=True):
    models={};reports={}
    for role,kind in [('predictor','skill_aux'),('vsa','skill_expert')]:
        folder=Path(cfg['paths'][role+'_checkpoint'])
        for name in ['config.json','train_config.json','policy_preprocessor.json','policy_postprocessor.json']+(['model.safetensors'] if require_weights else []):
            if not (folder/name).is_file():raise ValueError('다운로드가 필요합니다: '+str(folder/name))
        model=json.loads((folder/'config.json').read_text());models[role]=model
        if model['type']!=kind:raise ValueError(role+' 모델 형식이 다릅니다.')
        if model['input_features']['observation.state']['shape']!=[8] or model['output_features']['action']['shape']!=[8]:
            raise ValueError('DROID 관절각7+그리퍼1 입출력이 필요합니다.')
        training=json.loads((folder/'train_config.json').read_text())
        dataset=training['dataset']['repo_id']
        if dataset.split('/')[0] not in ('droid','dohyeon'):raise ValueError('DROID 데이터셋 체크포인트가 아닙니다.')
        saved=processor_stats(folder,'policy_postprocessor.json','unnormalizer_processor')
        # Skill FT preserves original moments but may refit quantiles. Verify
        # action units from moments; use its own saved quantiles unmodified.
        report=validate_stats(saved,'droid/'+dataset.split('/')[-1],allow_recomputed_quantiles=True)
        report['training_dataset']=dataset
        if report['action_space']!='joint_velocity':raise ValueError('이 SkillVLA 실행기는 DROID joint_velocity용입니다.')
        # New DROID Predictor exports use the same normalizer class as VSA.
        registry = ('skill_expert_normalizer_processor_step',)
        if role == 'predictor':
            registry += ('normalizer_processor',)
        pre=processor_stats(folder,'policy_preprocessor.json',registry)
        for key,value in saved.items():
            if key.startswith(('action.','observation.state.')) and (key not in pre or not np.array_equal(value,pre[key])):
                raise ValueError(role+'의 전처리/역정규화 좌표계가 다릅니다: '+key)
        reports[role]=report
    a,b=models['predictor'],models['vsa']
    if not a.get('train_skill_predictor') or not a.get('skill_predictor_focus_uv_enabled'):
        raise ValueError('스킬/UV를 예측하는 Predictor가 필요합니다.')
    for key in ['skill_code_space_id','skill_fsq_levels','bimanual_spatial_auxiliary']:
        if a.get(key)!=b.get(key) or (key=='skill_code_space_id' and not a.get(key)):
            raise ValueError('Predictor/VSA 스킬 코드 공간 불일치: '+key)
    if not b.get('vlm_termination_enabled') or b.get('train_terminator'):
        raise ValueError('이 실행기는 VSA 내장 VLM 종료 판단을 사용합니다.')
    if cfg['skill']['n_action_steps']>b['chunk_size']:raise ValueError('실행할 step이 모델 chunk보다 큽니다.')
    if not (Path(cfg['paths']['tokenizer'])/'tokenizer.json').is_file():raise ValueError('먼저 ./run.sh setup을 실행하세요.')
    cfg['_action_contract']=reports['vsa']
    cache=ROOT/'.cache';cache.mkdir(exist_ok=True)
    (cache/'contracts.json').write_text(json.dumps({'models':reports,'code_space_id':a['skill_code_space_id']},indent=2)+'\n')
    print('SkillVLA: %s → %s · FSQ333 동일 코드 공간 · DROID joint_velocity'%(
        Path(cfg['paths']['predictor_checkpoint']).name,Path(cfg['paths']['vsa_checkpoint']).name),flush=True)
    print('VSA replan=%d · 종료 임계값=%.2f · 최소 스킬 길이=%d'%(
        cfg['skill']['n_action_steps'],cfg['skill']['end_threshold'],cfg['skill']['min_skill_steps']),flush=True)
    print('종료 임계값 연속 확인: %d step (1=기존 동작)'%cfg['skill'].get('termination_consecutive_steps',1),flush=True)
    return reports
