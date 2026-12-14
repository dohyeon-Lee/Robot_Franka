"""Model-only process; existing LIBERO SkillVLA runtime and OpenPI server."""
import argparse
import json
from pathlib import Path

from configuration import ROOT,load_config
from common import existing_module
from model import dataset_observation
from policy import SkillPolicy
from checker import check


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['smoke','server','diagnose'])
    p.add_argument('--config',type=Path,required=True);args=p.parse_args()
    cfg=load_config(args.config);check(cfg)
    if args.command=='diagnose':
        from offline_diagnose import run
        run(cfg);return
    policy=SkillPolicy(cfg)
    obs=dataset_observation(cfg);obs.update(rollout_id='offline_warmup',ack_id=0,executed_action=None)
    results=[]
    for i in range(6):
        result=policy.infer(obs);results.append(result)
        obs.update(ack_id=i+1,executed_action=result['actions'][0])
    import torch
    summary={'action_shape':list(results[-1]['actions'].shape),
             'inference_ms':[r['policy_timing']['infer_ms'] for r in results],
             'skill_status':[r['skill_status'] for r in results],
             'cuda_memory_gb':torch.cuda.max_memory_allocated()/1e9,
             'predictor_checkpoint':cfg['paths']['predictor_checkpoint'],
             'vsa_checkpoint':cfg['paths']['vsa_checkpoint'],'motor_commands_sent':False}
    (ROOT/'.cache/smoke.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SkillVLA GPU 검사: '+json.dumps(summary),flush=True)
    policy.reset()
    if args.command=='smoke':return
    module=existing_module('dohyeon_skillvla_websocket',Path(cfg['paths']['openpi_source'])/'src/openpi/serving/websocket_policy_server.py')
    module.WebsocketPolicyServer(policy,host='127.0.0.1',port=cfg['policy']['server_port'],metadata=policy.metadata).serve_forever()


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
