# NUC 전용 설정 보관과 복사

기록일: 2026-12-14 (한국 시간). NUC에서 Git을 쓰지 않고 작업 PC의 Robot_Franka 저장소를 통해 NUC 코드를 보관·전달한다.

## 실제 설치본 가져오기

작업 PC에서 실행한다. NUC 코드 파일만 읽으며 서버 시작·종료·로봇 이동 명령을 보내지 않는다. SSH 인증은 터미널에서 입력하며 비밀번호를 파일에 저장하지 않는다.

SSH에는 IdentitiesOnly=yes를 적용해 에이전트의 불필요한 키 시도를 제한한다. 로봇 RPC 통신과 별도의 SSH 인증이므로 NUC 로그인 비밀번호를 물을 수 있다.

```bash
cd /home/rllab2/dohyeon/Robot_Franka
bash _support/nuc/capture.sh
# 다른 주소: bash _support/nuc/capture.sh 사용자@주소
```

성공하면 다음 구조가 생긴다. 실패하면 기존 snapshot은 유지한다.

```text
_support/nuc/snapshot/
├── manifest.json              # 가져온 시각·출처·파일별 SHA256
├── dohyeon/                   # NUC의 ~/dohyeon과 같은 구조
│   ├── start_server.sh
│   └── control/
│       ├── run_server.py
│       ├── gain_defaults.py
│       ├── launch_robot.sh
│       ├── latest_joints.py
│       ├── smoothing.py
│       ├── interpolated_policy.py
│       ├── reference.py
│       ├── collection_home.py
│       └── quiet_live_logs.py
└── base_droid/                # 공유 DROID 코드의 비교·보존용 사본
    └── droid/
        ├── franka/{robot.py,launch_robot.sh,launch_gripper.sh}
        └── misc/subprocess_utils.py
```

14개 코드 파일만 선택적으로 가져온다. 비밀번호 설정 파일인 parameters.py, 로그, 데이터, 환경, 가중치, NUC의 백업 폴더는 포함하지 않는다. 이전 snapshot은 저장소의 .cache/nuc_snapshots/에 보존한다. 완료된 snapshot 소스를 확인한 뒤 사용자가 Git add·commit·push한다.

이 폴더에 원래 있던 평평한 .py·.sh 파일과 installation.json은 과거 설치용 보관본이다. **새로 성공적으로 가져온 snapshot이 실제 NUC에서 추출한 사본**이다. capture를 실행하기 전에는 최신 설치본을 백업했다고 간주하지 않는다.

## 다른 NUC로 옮기기

새 NUC에 DROID·Polymetis·libfranka·실시간 제어 환경이 설치돼 있다는 전제다. 전체 OS나 Conda 환경을 복제하는 백업은 아니다.

기존 작업과 서버를 종료하고 대상에 이미 dohyeon 폴더가 있으면 먼저 백업한다. 작업 PC에서 파일만 복사한다. 주소는 실제 새 NUC 주소로 바꾼다.

```bash
scp -r _support/nuc/snapshot/dohyeon droid@<새_NUC_주소>:~/
```

SCP를 못 쓰면 snapshot/dohyeon 폴더를 USB로 옮겨 새 NUC의 홈 아래에 둬도 된다. **base_droid는 비교용이며 공유 소스를 무조건 덮어쓰는 용도가 아니다.**

확인할 차이:

- 현재 NUC 계정은 droid, 홈은 /home/droid다.
- Conda 초기화는 /home/droid/anaconda3/etc/profile.d/conda.sh, 환경은 polymetis-local이다. 기존 로그의 Python은 3.8이다.
- DROID는 /home/droid/droid, 실행 작업 디렉터리는 /home/droid/droid/scripts/server다.
- start_server.sh와 launch_robot.sh의 절대 경로를 새 NUC에 맞춘다.
- 로봇 IP·그리퍼 연결·비밀번호는 새 장비의 기존 DROID 설정을 사용한다. 기존 비밀번호 파일을 Git으로 옮기지 않는다.
- 실제 NUC의 공유 robot.py는 저장소의 droid/droid/franka/robot.py와 다르며 update_teleop_pose 등의 API가 필요하다. 새 NUC의 기반 코드와 snapshot/base_droid를 비교한다. 전용 설정만 복사한다고 기반 API까지 같아지는 것은 아니다.
- 작업 PC의 NUC 접속 주소도 변경한다. 기존 주소는 192.168.0.127:4242다.
- 다른 로봇·카메라 배치에서 기존 캘리브레이션이 유효한지는 별도로 확인한다.

## 파일 역할과 기본값

| 파일 | 역할 |
|---|---|
| start_server.sh | Conda 활성화 후 control/run_server.py 실행 |
| run_server.py | 기존 FrankaRobot에 전용 기능을 결합하고 ZeroRPC 제공 |
| gain_defaults.py, launch_robot.sh | DROID 하위 백엔드 실행, gain 지정·검증 |
| latest_joints.py | 최신 관절 목표를 한 처리 경로로 전달, 적용 오류 기록 |
| smoothing.py, interpolated_policy.py, reference.py | 임피던스 제어기의 관절 목표 보간 |
| collection_home.py | 비동기 HOME 시작·진행·취소 |
| quiet_live_logs.py | 기존 로깅 보조 코드. 현재 run_server의 직접 import는 아님 |

2026-12-14 보관본의 기본값은 직렬화 ON, 보간 ON, 시간 상수 0.02초, 목표 오차 제한 OFF다. 실제 가져온 snapshot의 코드도 확인한다. gain은 다음과 같다.

```text
default_Kq  = [40, 30, 50, 25, 35, 25, 10]
default_Kqd = [4, 6, 5, 5, 3, 2, 1]
default_Kx  = [750, 750, 750, 15, 15, 15]
default_Kxd = [37, 37, 37, 2, 2, 2]
```

HOME 최대 관절 도착 오차는 0.06 rad, 이동 전 측정 자세 유지 기준은 0.04 rad, 정지 확인은 0.02 rad/s 이하가 0.3초 연속이다. 시작 HOME의 blocking update_joints와 수집 종료 등의 비동기 HOME API는 다른 호출 경로다. 자동 오류 복구는 하지 않는다.

설치 후 경로·의존성·실행 권한을 확인하고 사용자가 NUC에서 실행한다.

```bash
chmod +x ~/dohyeon/start_server.sh ~/dohyeon/control/launch_robot.sh
~/dohyeon/start_server.sh
```

이후 작업 PC의 수집·보정·teleassist가 초기화/HOME을 요청하면 로봇이 움직인다. launch_robot.sh는 하위 프로세스를 종료·시작할 수 있으므로 확인용으로 단독 실행하지 않는다.

## 보관 범위와 남은 사항

- 2026-12-14 22:42 KST 사용자가 capture.sh로 실제 NUC 설치본을 가져왔다. snapshot의 14개 코드 파일이 모두 존재하고 manifest의 SHA256과 일치함을 확인했다. 이는 해당 시점의 코드 백업이며 이후 NUC 변경은 capture를 다시 실행해야 반영된다. 기존 설치용 사본은 그대로 있다.
- NUC 제어기가 멈춘 최초 원인은 미확정이다. 보관 코드에서 하위 제어기의 stdout/stderr를 DEVNULL로 보내므로 원인 로그 보존이 필요하다. 이번에는 제어·gain·로그 동작을 바꾸지 않았다.
- 새 NUC 설치·실기 검증은 아직 하지 않았다. 실험 기록은 teleassist/EXPERIMENTS.md를 참조한다.
