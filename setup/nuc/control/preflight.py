"""Read-only NUC checks. Never start a controller or activate a gripper."""
import json
import math
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / 'droid/droid/fairo/polymetis/polymetis'


def check_joints(label, q, cfg):
    limits = cfg['limits']
    low, high = limits['joint_pos_lower'], limits['joint_pos_upper']
    margin = cfg['safety_controller']['margins']['joint_pos']
    if not (len(q) == len(low) == len(high) == 7 and math.isfinite(margin) and margin >= 0):
        raise ValueError('Invalid joint data or margin')
    ok = True
    for i, (value, lo, hi) in enumerate(zip(q, low, high), 1):
        if not all(map(math.isfinite, (value, lo, hi))):
            raise ValueError('Nonfinite joint data')
        gap = min(value - lo, hi - value)
        status = 'OUTSIDE' if gap <= 0 else 'IN MARGIN' if gap <= margin else ''
        if status:
            ok = False
            print(f'{label} J{i}: {value:.5f} rad [{lo}, {hi}] {status} (margin {margin})')
    print(label, 'rad', [round(v, 5) for v in q])
    return ok


def direct_sample(ip):
    lib = ROOT / 'src/clients/franka_panda_client/third_party/libfranka'
    env = dict(os.environ, LD_LIBRARY_PATH=f"{lib}/build:{os.environ['CONDA_PREFIX']}/lib")
    if ip + ':' in sp.check_output(['ss', '-nt'], text=True):
        raise RuntimeError('NUC already connected to Franka')
    result = sp.check_output([str(HERE / 'sample'), ip], env=env, text=True, timeout=8)
    angles, info = result.split('\n', 1)
    print(info.strip())
    return list(map(float, angles.split()))


def active_sample():
    import grpc
    import polymetis_pb2 as pb
    import polymetis_pb2_grpc as rpc

    with grpc.insecure_channel('127.0.0.1:50051') as arm, grpc.insecure_channel('127.0.0.1:50052') as hand:
        robot = rpc.PolymetisControllerServerStub(arm)
        gripper = rpc.GripperServerStub(hand)
        previous = (0, 0)
        for index in range(6):
            if index:
                time.sleep(.05)
            state = robot.GetRobotState(pb.Empty(), timeout=1)
            grip = gripper.GetState(pb.Empty(), timeout=1)
            stamps = (state.timestamp.ToNanoseconds(), grip.timestamp.ToNanoseconds())
            if state.error_code or grip.error_code or grip.is_moving:
                raise RuntimeError(f'Arm error={state.error_code}, gripper error={grip.error_code}, moving={grip.is_moving}')
            for name, stamp, last in zip(('Franka', 'Robotiq'), stamps, previous):
                age = (time.time_ns() - stamp) / 1e6
                if stamp <= last or not 0 <= age <= 250:
                    raise RuntimeError(f'{name} stale state (age {age:.1f} ms). Check NUC controller logs. HOME blocked.')
            previous = stamps
        return list(state.joint_positions)


def main():
    cfg = yaml.safe_load((ROOT / 'conf/robot_client/franka_hardware.yaml').read_text())['robot_client']['executable_cfg']
    ip = cfg['robot_ip']
    if ip != '192.168.0.102':
        raise RuntimeError('Check robot address')
    rows = sp.check_output(['ss', '-H', '-lnt'], text=True)
    ports = {line.split()[3].rsplit(':', 1)[1] for line in rows.splitlines()}
    busy = ports & {'50051', '50052', '50151'}
    if busy == {'50051', '50052'}:
        q = active_sample()
        ready = True
    elif busy:
        raise RuntimeError('Incomplete or unexpected server configuration')
    else:
        ready = sp.run([sys.executable, '-B', str(HERE / 'gripper_startup.py')], timeout=8).returncode == 0
        q = direct_sample(ip)
    ok = check_joints('Current', q, cfg)
    if '--home' in sys.argv:
        ok = check_joints('HOME', json.load(sys.stdin), cfg) and ok
    if not (ready and ok):
        raise RuntimeError('Check gripper and joint limits before startup')
    print('Snapshot OK. Tool parameters and path clearance require separate verification.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        sys.exit(f'Preflight stopped: {exc}')
