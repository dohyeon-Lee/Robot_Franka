"""Explain receive timeouts; USB failures require matching kernel evidence."""
import json
from pathlib import Path
import re
import subprocess
import time


LABELS={'wrist_left':'손목 카메라','side_view_1_left':'외부 카메라'}


def read_wrist_camera_outcome(folder,default='failure'):
    try:
        outcome=json.loads((Path(folder)/'wrist_camera_outcome.json').read_text()).get('outcome')
        if outcome in ('success','failure'):return outcome
    except (OSError,ValueError,AttributeError):pass
    return default


def write_wrist_camera_outcome(folder,outcome):
    if outcome not in ('success','failure'):raise ValueError('Invalid wrist camera outcome')
    path=Path(folder)/'wrist_camera_outcome.json';temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'outcome':outcome})+'\n');temporary.replace(path)


def usb_camera_ports():
    ports={}
    for path in Path('/sys/bus/usb/devices').glob('*'):
        try:
            if (path/'idVendor').read_text().strip()!='2b03':continue
            product=(path/'product').read_text().strip().lower()
            if 'zed-m' in product:ports[path.name]='손목 카메라'
            elif 'zed 2i' in product or 'zed-2i' in product:ports[path.name]='외부 카메라'
        except OSError:pass
    return ports


def recent_usb_disconnects(ports, since):
    if not ports:return []
    try:
        result=subprocess.run(['journalctl','-k','--since','@%.3f'%since,
                               '--no-pager','-o','cat'],capture_output=True,text=True,timeout=.5)
        if result.returncode:return []
        disconnected=[]
        for port in re.findall(r'usb ([\d.-]+): USB disconnect',result.stdout):
            if port in ports and ports[port] not in disconnected:disconnected.append(ports[port])
        return disconnected
    except (OSError,subprocess.TimeoutExpired):return []


def timeout_message(ages, limit, camera_ages=None, usb_disconnected=()):
    stale={name:age for name,age in ages.items() if age>limit}
    detail=', '.join('%s=%.2fs'%(name,age) for name,age in stale.items())
    cameras={LABELS.get(name,name):age for name,age in (camera_ages or {}).items() if age>1.}
    if usb_disconnected:
        reason=' · '.join(usb_disconnected)+' USB 연결 해제 확인. 카메라 케이블·포트를 확인하세요.'
        if 'GELLO' in stale:reason+=' GELLO 관절값 수신도 중단됐습니다.'
    elif set(stale)=={'GELLO'}:
        reason='GELLO 관절값 수신 중단. GELLO 장치·Wi-Fi/ROS2 경로를 확인하세요(원인 미확정).'
    elif cameras and 'GELLO' not in stale:
        reason=' · '.join(cameras)+' 영상과 로봇 상태 수신 지연. 카메라/USB 읽기 경로가 의심됩니다(USB 연결 해제는 미확인).'
    elif 'GELLO' in stale and len(stale)>1:
        reason='GELLO와 로봇 상태 수신이 함께 중단됐습니다. 네트워크·작업 PC 처리 지연 등 원인 확인이 필요합니다.'
    else:
        reason='로봇 상태/추종 상태 수신 중단. 로봇 노드·NUC 통신/처리 상태를 확인하세요(원인 미확정).'
    if cameras:detail+='; 영상 '+', '.join('%s=%.2fs'%(name,age) for name,age in cameras.items())
    return reason+(' ('+detail+')' if detail else '')+' HOME을 시작하지 않습니다.'


def session_failure(folder):
    """Retain the collector diagnosis when the supervisor stops its children."""
    folder=Path(folder)
    try:
        flow=json.loads((folder/'episode_flow.json').read_text())
        if flow.get('error'):return flow['error']
    except (OSError,ValueError):pass
    disconnected=recent_usb_disconnects(usb_camera_ports(),time.time()-8)
    if disconnected:return timeout_message({},2.,usb_disconnected=disconnected)
    return '수집 연결 감시가 종료됐습니다. teleop.log 및 카메라·로봇·GELLO 로그를 확인하세요.'
