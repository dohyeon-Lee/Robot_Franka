"""LeRobot policy adapter for the existing OpenPI websocket/ROS interface."""
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


def compatible_metadata(root):
    """Older local LeRobot needs absent optional prompts, rather than nulls."""
    from common import ROOT
    config=json.loads((root/'config.json').read_text())
    pre=json.loads((root/'policy_preprocessor.json').read_text())
    changes={}
    if 'language_prompt' in config:
        if config['language_prompt'] is not None:
            raise ValueError('이 로컬 LeRobot은 별도 language_prompt 설정을 지원하지 않습니다.')
        config.pop('language_prompt');changes['config.json']=config
    for step in pre['steps']:
        if step.get('registry_name')=='pi05_prepare_state_tokenizer_processor_step' and 'language_prompt' in step.get('config',{}):
            if step['config']['language_prompt'] is not None:raise ValueError('지원하지 않는 language_prompt 설정입니다.')
            step['config'].pop('language_prompt');changes['policy_preprocessor.json']=pre
    if not changes:return root
    target=ROOT/'.cache/runtime/compatible'/root.name;target.mkdir(parents=True,exist_ok=True)
    for source in root.iterdir():
        if not source.is_file():continue
        destination=target/source.name
        if source.name in changes:
            destination.write_text(json.dumps(changes[source.name],indent=2)+'\n')
        elif not destination.exists():destination.symlink_to(source.resolve())
    return target


class LeRobotPolicy:
    def __init__(self,cfg):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.factory import make_pre_post_processors
        self.cfg=cfg;self.torch=torch;self.device=cfg['policy']['device']
        root=Path(cfg['paths']['checkpoint'])
        from contracts import validate_checkpoint
        self.contract=validate_checkpoint(root)
        compatible=compatible_metadata(root)
        config=PreTrainedConfig.from_pretrained(compatible)
        if config.type!='pi05' or config.output_features['action'].shape!=(8,):
            raise ValueError('pi05 / 8차원 action 체크포인트가 아닙니다.')
        if config.input_features['observation.state'].shape!=(8,):raise ValueError('상태는 관절각7+그리퍼1이어야 합니다.')
        config.device=self.device;config.compile_model=False;config.gradient_checkpointing=False
        config.tokenizer_path=cfg['paths']['tokenizer'];config.pretrained_path=str(root)
        # The existing loader logs some errors and returns an uninitialized
        # policy. Require its strict weight load to actually have succeeded.
        class VerifiedPI05Policy(PI05Policy):
            weights_loaded=False
            def load_state_dict(self,*args,**kwargs):
                result=super().load_state_dict(*args,**kwargs)
                self.weights_loaded=not result.missing_keys and not result.unexpected_keys
                return result
        self.policy=VerifiedPI05Policy.from_pretrained(compatible,config=config,local_files_only=True)
        if not self.policy.weights_loaded:raise RuntimeError('체크포인트 전체 가중치 로딩을 확인하지 못했습니다.')
        self.policy.eval()
        self.pre,self.post=make_pre_post_processors(config,pretrained_path=compatible,
            preprocessor_overrides={'device_processor':{'device':self.device},
                                   'tokenizer_processor':{'tokenizer_name':cfg['paths']['tokenizer']}},
            postprocessor_overrides={'device_processor':{'device':'cpu'}})
        self.metadata=dict(policy_type='lerobot_pi05',chunk_size=config.chunk_size,
            actions_per_chunk=cfg['policy']['actions_per_chunk'],action_space=self.contract['action_space'],
            gripper_action_space='position',checkpoint=str(root),normalization='checkpoint_processors')

    def image(self,value):
        value=np.asarray(value)
        if value.ndim!=3 or value.shape[2]!=3 or value.dtype!=np.uint8:raise ValueError('카메라는 RGB uint8 HWC여야 합니다.')
        size=(self.cfg['policy']['image_width'],self.cfg['policy']['image_height'])
        image=Image.fromarray(value)
        if image.size!=size:image=image.resize(size,Image.Resampling.BICUBIC)
        # Match the converted dataset's 320x180 storage. PI05's own image
        # preprocessing subsequently applies 224x224 aspect-preserving padding.
        return self.torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255.

    def infer(self,obs):
        torch=self.torch
        q=np.asarray(obs['observation/joint_position'],np.float32).reshape(-1)
        gripper=np.asarray(obs['observation/gripper_position'],np.float32).reshape(-1)
        if q.shape!=(7,) or gripper.shape!=(1,) or not np.isfinite(np.r_[q,gripper]).all():
            raise ValueError('실시간 proprio 형식이 잘못됐습니다.')
        prompt=str(obs['prompt']).strip()
        if not prompt:raise ValueError('언어 지시가 비어 있습니다.')
        batch={'observation.images.image':self.image(obs['observation/exterior_image_1_left']),
               'observation.images.wrist_image':self.image(obs['observation/wrist_image_left']),
               'observation.state':torch.from_numpy(np.r_[q,gripper]),'task':prompt}
        start=time.perf_counter()
        with torch.inference_mode():
            batch=self.pre(batch)
            actions=self.policy.predict_action_chunk(batch)
            # Reuse the same per-action postprocessing as LeRobot's policy server.
            actions=torch.stack([self.post(actions[:,i,:]) for i in range(actions.shape[1])],dim=1)
        result=actions.squeeze(0).detach().float().cpu().numpy()
        if result.shape!=(self.policy.config.chunk_size,8) or not np.isfinite(result).all():
            raise ValueError('정책 출력의 크기 또는 값이 잘못됐습니다.')
        return {'actions':result,'policy_timing':{'infer_ms':(time.perf_counter()-start)*1000}}


def dataset_observation(cfg):
    import av
    import pyarrow.parquet as pq
    root=Path(cfg['paths']['sample_dataset']);info=json.loads((root/'meta/info.json').read_text())
    # Raw DROID stores a padded state, with gripper position in a separate field.
    # Converted training data already has the seven joints and gripper in order.
    features = info['features']
    raw = features['observation.state']['shape'] == [24]
    columns = ['observation.joint_positions', 'observation.gripper_position'] if raw else ['observation.state']
    row = pq.read_table(sorted((root/'data').rglob('*.parquet'))[0],
                        columns=columns, use_threads=False).slice(0, 1).to_pylist()[0]
    if raw:
        joints = np.asarray(row[columns[0]], np.float32)[:7]
        grip = np.asarray(row[columns[1]], np.float32).reshape(-1)
        state = np.concatenate((joints, grip))
    else:
        state = np.asarray(row['observation.state'], np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError('Expected seven joint positions and one gripper position.')
    result={'observation/joint_position':state[:7], 'observation/gripper_position':state[7:8],
            'prompt':cfg['policy']['instruction']}
    cameras = ('side_view_1_left', 'wrist_left') if raw else ('image', 'wrist_image')
    for key, field in zip(cameras, ('observation/exterior_image_1_left', 'observation/wrist_image_left')):
        path=root/info['video_path'].format(video_key='observation.images.'+key,chunk_index=0,file_index=0)
        with av.open(str(path)) as video:result[field]=next(video.decode(video=0)).to_ndarray(format='rgb24')
    return result
