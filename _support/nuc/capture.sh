#!/usr/bin/env bash
# Run on the workstation. Reads NUC code only; never starts a robot/server.
set -euo pipefail
_nuc_capture_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_nuc_capture_host="${1:-droid@192.168.0.127}"
_nuc_capture_archive="$(mktemp)"
trap 'rm -f -- "$_nuc_capture_archive"' EXIT

# Keep configured/default identities, without offering every key in ssh-agent.
ssh -o IdentitiesOnly=yes "$_nuc_capture_host" 'tar -czf - -C "$HOME" \
  dohyeon/start_server.sh \
  dohyeon/control/run_server.py dohyeon/control/gain_defaults.py \
  dohyeon/control/launch_robot.sh dohyeon/control/latest_joints.py \
  dohyeon/control/smoothing.py dohyeon/control/interpolated_policy.py \
  dohyeon/control/reference.py dohyeon/control/collection_home.py \
  dohyeon/control/quiet_live_logs.py \
  droid/droid/franka/robot.py droid/droid/franka/launch_robot.sh \
  droid/droid/franka/launch_gripper.sh droid/droid/misc/subprocess_utils.py' > "$_nuc_capture_archive"

python3 - "$_nuc_capture_root" "$_nuc_capture_archive" "$_nuc_capture_host" <<'PY'
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

root, archive = Path(sys.argv[1]), Path(sys.argv[2])
control = ('run_server.py', 'gain_defaults.py', 'launch_robot.sh', 'latest_joints.py',
           'smoothing.py', 'interpolated_policy.py', 'reference.py',
           'collection_home.py', 'quiet_live_logs.py')
expected = {'dohyeon/start_server.sh'} | {'dohyeon/control/'+name for name in control}
expected |= {'droid/droid/franka/'+name for name in ('robot.py', 'launch_robot.sh', 'launch_gripper.sh')}
expected.add('droid/droid/misc/subprocess_utils.py')
with tempfile.TemporaryDirectory(prefix='.capture-', dir=root) as temporary:
    staged = Path(temporary)/'snapshot'
    staged.mkdir()
    manifest = {'captured_at_utc': datetime.now(timezone.utc).isoformat(),
                'source': sys.argv[3], 'files': {}}
    with tarfile.open(archive, 'r:gz') as bundle:
        members = bundle.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != expected:
            raise RuntimeError('NUC 코드 파일 목록이 예상과 다릅니다. 기존 snapshot은 유지합니다.')
        for member in members:
            if not member.isfile() or member.size > 4*1024*1024:
                raise RuntimeError('예상하지 않은 파일 형식/크기: '+member.name)
            relative = member.name if member.name.startswith('dohyeon/') else 'base_droid/'+member.name[len('droid/'):]
            destination = staged/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as stream:
                data = stream.read()
            destination.write_bytes(data)
            destination.chmod(0o755 if relative.endswith('.sh') else 0o644)
            manifest['files'][relative] = hashlib.sha256(data).hexdigest()
    (staged/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    destination = root/'snapshot'
    if destination.exists():
        backup = root.parents[1]/'.cache/nuc_snapshots'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(destination), str(backup))
    staged.replace(destination)
print('NUC 코드 보관 완료:', destination)
print('복사용 전용 설정:', destination/'dohyeon')
print('공유 DROID 비교용:', destination/'base_droid')
PY
