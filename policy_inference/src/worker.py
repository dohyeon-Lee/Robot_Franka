"""Python 3.12 model process: existing LeRobot loader and OpenPI server."""
import argparse
import json
from pathlib import Path
import sys

from common import ROOT,load_pi05_config,existing_module
from model import LeRobotPolicy,dataset_observation


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['smoke','server'])
    parser.add_argument('--ft-step',type=int,choices=(5000,10000))
    parser.add_argument('--config',type=Path,required=True);args=parser.parse_args()
    cfg=load_pi05_config(args.config,args.ft_step)
    policy=LeRobotPolicy(cfg)
    obs=dataset_observation(cfg)
    runs=[policy.infer(obs) for _ in range(3)]
    import torch
    result=runs[-1];actions=result['actions']
    summary=dict(shape=list(actions.shape),action_space=policy.metadata['action_space'],
        checkpoint=cfg['paths']['checkpoint'],inference_ms=[r['policy_timing']['infer_ms'] for r in runs],
        action_min=float(actions[:,:7].min()),action_max=float(actions[:,:7].max()),
        gripper_min=float(actions[:,7].min()),gripper_max=float(actions[:,7].max()),
        cuda_memory_gb=torch.cuda.max_memory_allocated()/1e9,first_action=actions[0].tolist(),
        motor_commands_sent=False)
    (ROOT/'.cache').mkdir(exist_ok=True)
    (ROOT/'.cache/smoke.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('GPU 추론 확인: '+json.dumps(summary),flush=True)
    if args.command=='smoke':return
    module=existing_module('dohyeon_existing_websocket_server',Path(cfg['paths']['openpi_source'])/
                           'src/openpi/serving/websocket_policy_server.py')
    server=module.WebsocketPolicyServer(policy,host=cfg['policy']['server_host'],port=cfg['policy']['server_port'],
                                       metadata=policy.metadata)
    (ROOT/'.cache/server_ready.json').write_text(json.dumps(policy.metadata)+'\n')
    print('기존 OpenPI websocket 서버 시작',flush=True)
    server.serve_forever()


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
