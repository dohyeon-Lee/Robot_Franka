# 다운로드한 데모 재생

NUC에서 개인용 `~/dohyeon/start_server.sh`를 켜두고 작업 PC에서 실행합니다.
수집·보정·다른 record/replay를 먼저 종료하고 HOME과 첫 자세 이동 경로를 비워둡니다.
GELLO·카메라는 필요하지 않습니다. 이 replay는 데이터를 새로 수집하지 않습니다.

```bash
cd /home/rllab2/dohyeon/Robot_Franka/convert_data/replay
./run.sh check
./run.sh --mode original --episode 0
./run.sh --mode droid_reconstruct --episode 0
./run.sh --mode droid --episode 0
# 초기 필터를 사용할 때만:
./run.sh --mode droid --episode 0 --filter
./run.sh --mode droid_reconstruct --episode 0 --filter
```

`config.yaml`에서 모드, 에피소드, 시간축, 그리퍼 사용 여부를 설정합니다.
기본 실행은 에피소드 0의 원본 목표각을 실제 로봇에 보냅니다.
`check`, `list`는 장치와 연결하지 않습니다. 실행 시 HOME → 첫 측정 자세 → 재생,
`--filter`를 붙이면 첫 측정 자세에서 첫 목표까지 기본 2초 이상 부드럽게 연결하고
정지 확인 후 frame 0부터 재생합니다(`original`, `droid_reconstruct`).
옵션 없이 실행하면 초기 연결/램프 없이 선택한 모드의 명령을 그대로 재생합니다.
종료/Ctrl+C 시 측정 관절각 유지 요청 순서입니다.
오류 복구·종료 후 HOME은 하지 않습니다.
원본 목표각이 현재 측정각에서 0.2rad 이상 벌어지거나, 제어기/상태/통신에 문제가 생기면 중단합니다.

## 두 모드

| 모드 | 데이터 필드 | NUC 호출 |
| --- | --- | --- |
| original | `source.action.recorded` | `update_command(..., 'joint_position', 'position', False)` |
| droid_reconstruct | `action` + 기록 당시 측정각으로 목표 복원 후 현재 측정각 기준 재계산 | `update_command(..., 'joint_velocity', 'position', False)` |
| droid | `action` | `update_command(..., 'joint_velocity', 'position', False)` |

그리퍼는 두 모드 모두 절대 위치(0=열림, 1=닫힘)입니다.
`gripper_enabled: false`이면 그리퍼를 건드리지 않고 기존 `update_joints`를 사용합니다.
팔/그리퍼 게인, NUC 스무딩·직렬화, 하드웨어 한도는 변경하지 않습니다.
따라서 **명령 해석은 공식 DROID**, 하위 제어기는 **현재 NUC의 개인용 서버 설정**입니다.

공식 기준:
- https://github.com/droid-dataset/droid/blob/main/droid/robot_ik/robot_ik_solver.py
- https://github.com/droid-dataset/droid/blob/main/droid/franka/robot.py

공식 solver는 `max(abs(action[:7])) > 1`이면 7개 전체를 같은 비율로 축소하고,
0.2rad를 곱한 관절 변화량을 **실시간 측정 관절각**에 더합니다.
이 replay는 실행 시 해당 로직을 복제하지 않고 NUC의 기존 함수를 호출합니다.
시작 전 순수 계산 RPC로 0.2rad 기준·전체비율 축소·절대 그리퍼 해석도 확인합니다.
명령에 dt를 곱해 rad/s처럼 적분하지 않습니다.

변환본에는 1을 넘는 값이 있으므로 이 프레임들은 공식 solver의 전체비율 축소를 거칩니다.
데이터 변환 당시에는 clipping을 하지 않았으며 replay가 데이터를 수정하지도 않습니다.
실제 관절 오차와 접촉 조건은 수집 당시와 달라질 수 있어, 두 모드가 같은 경로를
정확히 재현한다고 보장할 수는 없습니다.

### 경로 이탈 사례 이후의 기본 동작

`droid`는 기록 당시의 상대 명령을 그대로 현재 관절각에 반복 적용합니다.
에피소드 0의 실제 실행에서 목표가 원본 경로를 벗어나고 제어기가 종료된 사례가 있습니다.
현재는 사용자의 시작 전환 실험 요청에 따라 `allow_open_loop_droid: true`이며,
시작 action 램프는 `--filter`를 붙일 때만 적용합니다. 기록 측정 경로 이탈 감시는 유지합니다. false로 되돌리면
HOME/로봇 연결 전에 종료합니다. `check --mode droid`는 장치 없이 검사합니다.

원본 경로를 DROID 명령 경로로 재현하려면 `droid_reconstruct`를 선택합니다:

```text
고정된 프레임 목표 = 기록 당시 측정각 + 0.2 × 저장 action
현재 보낼 명령 = (고정된 프레임 목표 − 현재 측정각) / 0.2
```

목표 복원 전 저장 action에 clipping을 하지 않습니다. 실제 실행할 명령의 전체비율
제한은 기존 NUC DROID가 적용합니다. 이 모드는 **저장 action 그대로의 재생과 다르며**,
변환 역산과 DROID 실행 경로를 확인하는 용도입니다. 기존 원본 목표오차 제한도 적용됩니다.
측정과 명령 RPC 사이에는 작은 시간차가 있으며 실제 로봇 검증은 별도로 필요합니다.

### 시작 전환

초기 필터는 CLI `--filter`로만 켭니다. YAML에 예전 `enabled: true`가 남아 있어도
옵션 없이 실행하면 OFF입니다. `replay.startup_transition`에는 필터의 시간/속도 설정만 둡니다.
이 옵션은 NUC의 기존 스무딩·직렬화나 다운로드한 데이터의 no-op 필터를 바꾸지 않습니다.

`--filter`를 사용한 `original`, `droid_reconstruct`는 첫 목표까지 속도·가속도가 0으로 시작/종료하는 quintic
보간을 적용합니다. 기본 최소 2초, 계획상 관절속도 최대 0.15rad/s이며 큰 이동은 시간을 늘립니다.
기존 0.2rad 목표오차 검사, 정책/상태/처리 지연 검사는 유지합니다. 원본 데이터/프레임을
삭제하거나 masking하지 않으며 첫 목표를 미리 맞춘다는 점에서 초기 동작 조건은 달라집니다.
첫 프레임 이후의 추종 오차가 계속 커지는 문제까지 해결한다고 보장하지 않습니다.
`droid`는 첫 목표로 미리 이동하지 않습니다. 같은 `duration_s` 동안 재생하면서
quintic 계수를 저장된 팔 action에 0→1로 곱합니다. 그리퍼 절대 위치에는 곱하지 않습니다.
시간축/프레임은 진행하므로 초반 action은 변경되며, duration_s 이후에는 저장 action 그대로입니다.
큰 명령의 전체비율 제한은 기존 NUC DROID가 처리합니다. 이 램프는 관절속도 상한을 보장하지 않습니다.

`droid`에서는 시작 램프로 생긴 시간 지연을 고려해 현재 프레임부터 과거 최대
`duration_s`(기본 2초) 사이의 기록 자세 중 가장 가까운 **하나의 7관절 자세**와 비교합니다.
미래 자세는 비교하지 않고, 그 과거 구간을 넘어선 지연도 허용하지 않습니다.
이 경로에서 기존 `max_original_target_error_rad`(0.2rad)를 넘으면 다음 명령을 보내지 않고 중단합니다.
램프 OFF이면 같은 프레임과 비교합니다. 진행/오류 메시지에 선택한 시간 지연을 표시합니다.
이는 고정된 데이터 재생을 위한 감시 기능이며 공식 DROID 정책 인터페이스의 일부가 아닙니다.
첫 충격을 완화해도 저장 상대 명령의 경로 이탈이 해결됐다고 가정하지 않습니다.

## 시간축

- `output`: 필터링된 학습 데이터의 15Hz 시간축(기본).
- `source`: 남아 있는 프레임의 원본 timestamp 간격. 제거된 명령 자체를 복원하지는 않습니다.
- `speed`: 명령 재생 간격 배율(1=원래 시간축). 낮추더라도 DROID delta 크기는 재정의하지 않습니다.

지연된 명령을 한꺼번에 따라잡지 않으며 큰 지연에서는 중단합니다.
터미널에 진행 프레임 수를 출력하고 별도의 대용량 로그는 쌓지 않습니다.
