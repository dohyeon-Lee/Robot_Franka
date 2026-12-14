# teleassist

GELLO teleop 중간에서 `q_cmd = q_gello + b`를 로봇에 보냅니다. 설계는 [DESIGN.md](../DESIGN.md)에 있습니다.

손목 영상을 보는 policy가 `b`를 움직이며, 조종하는 동안 온라인 RL로 학습합니다. 학습 전에는 출력이 0입니다.

## 실행

NUC에서 `~/dohyeon/start_server.sh`를 켜고, 다른 수집·추론은 종료합니다. **시작하면 로봇이 HOME으로 이동합니다.**

```bash
cd /home/rllab2/dohyeon/Robot_Franka/teleassist
./run.sh test     # 로봇 없이 검사
./run.sh          # UI 열기 → HOME → record 버튼으로 시작/정지. 종료는 UI 버튼 또는 Ctrl+C
./run.sh probe    # 위와 같고, 추종 중 residual을 자동으로 보내 반응을 측정
./run.sh policy   # 위와 같고, policy를 함께 실행. 학습하지 않음
./run.sh learn    # 위와 같고, 조종하면서 학습
./run.sh simulate # 로봇 없이 가상의 사람으로 학습 코드 검사
./run.sh report   # 최근 세션의 측정 결과를 다시 계산
```

정상 종료하면 측정 결과가 화면에 나오고 `teleassist/reports/<세션>.txt`에 저장됩니다. 이 폴더는 git에 포함되므로 push하면 다른 곳에서도 볼 수 있습니다. 원본 기록(`datasets/`)은 포함되지 않습니다.

### residual 반응 측정 (`./run.sh probe`)

record로 추종을 시작한 뒤 **78초 동안 GELLO를 가만히 들고 있으면** 됩니다. 처음 10초는 손떨림을 재고, 이후 로봇이 앞뒤·좌우·위아래로 1, 3, 5 mm씩 1회와 5회 연속으로 움직였다가 돌아옵니다. 시작 위치에서 최대 25 mm 벗어나며, 첫 이동은 앞·왼쪽·위 방향입니다. 언제든 record로 멈출 수 있습니다.

리포트에는 보낸 거리와 실제로 움직인 거리가 나옵니다. 손이 움직인 만큼은 빼고 계산하며, 손이 2 mm 넘게 움직인 동작은 제외합니다. 원본 신호도 `reports/<세션>.jsonl.gz`로 저장됩니다.

### policy 실행 (`./run.sh policy`)

assist 노드가 매 step(15 Hz) 로봇 상태를 보내면 policy가 residual로 답하고, 그 값은 다음 step에 적용됩니다.
손목 영상이 0.3초 넘게 끊기면 residual을 보내지 않습니다. 사람의 명령은 policy를 기다리지 않습니다.

| policy 입력 | 크기 |
|---|---|
| 손목 왼쪽 영상 → 흑백 224×224 → 고정 ResNet-18 | 512 |
| 최근 5 step의 관절각, gripper, 최종 명령 − 측정 관절각, gripper 명령 | 80 |
| 현재 EE 위치와 자세 | 9 |

`b`는 넣지 않습니다. 실제 적용된 residual로 학습하므로 한도에 막힌 것은 데이터에 이미 나타나고, 시뮬레이션에서도 차이가 없었습니다.

`config.yaml`의 `policy.noise_mm`을 0보다 크게 하면 **로봇이 스스로 흔들립니다.** 원점 근처의 임의의 점으로 3~8 step 동안 이동하고 새 점을 뽑습니다. 축마다 표준편차가 `noise_mm`인 가우시안으로 점을 뽑습니다. 매번 방향을 바꾸면 마찰에 묻히고, 이동을 계속 더하기만 하면 `b`가 금방 한도에 닿기 때문입니다.

화면 아래의 `보정 누적`은 GELLO 자세에서 벗어난 거리입니다. 너무 커지면 record로 멈추면 됩니다. HOME으로 돌아가며 0이 됩니다.

### 학습 (`./run.sh learn`)

조종하는 동안 학습합니다. `policy`와 같지만 learner 프로세스가 함께 돌며 2초마다 새 가중치를 policy에 넘깁니다. **학습이 시작되면 로봇이 policy의 판단으로도 움직입니다.** 한 step 최대 5 mm, 누적 최대 `max_offset_mm`입니다.

| 화면 표시 | 뜻 |
|---|---|
| 데이터 모으는 중 | 조종 약 70초(1000 step)까지. residual은 노이즈뿐 |
| critic 준비 중 | 평가 모델만 학습. residual은 노이즈뿐 |
| 학습 중 | policy가 바뀌기 시작 |

- 이상하게 움직이면 record로 멈추면 됩니다. HOME으로 돌아가며 보정은 0이 되고, 그때까지의 데이터는 남습니다.
- 종료해도 `learning.name`이 같으면 다음 실행에서 이어서 학습합니다. 처음부터 하려면 이름을 바꿉니다.
- `residual` 한도는 한 학습 안에서 고정입니다. 바꾸면 실행되지 않으므로 이름도 바꿉니다.
- 배운 policy만 써 보려면 `noise_mm: 0`으로 `./run.sh policy`를 실행합니다.

학습 코드만 로봇 없이 검사하려면 `./run.sh simulate`를 실행합니다. 가상의 사람이 임의의 목표로 움직이며, `목표당 시간`이 3.1초에서 2.2~2.4초로 줄어야 정상입니다(정답을 아는 residual이 2.2초).

### 일반 측정

추종 ON 상태에서 GELLO를 10초쯤 가만히 들고 있다가, 평소처럼 1분 정도 움직이면 됩니다.

화면에는 손목·외부 카메라, 관절별 GELLO와 로봇의 차이, 현재 상태가 나옵니다. Esc로 전체 화면을 해제합니다.

| 상태 | record 버튼 |
|---|---|
| 시작 대기, 모든 관절이 초록(0.2 rad 이내) | 추종 시작 |
| 시작 대기, 빨간 관절 있음 | 시작하지 않음. GELLO를 맞춘 뒤 다시 누름 |
| 추종 중 | 추종 정지 → `b` 초기화 → HOME 복귀 |
| HOME 이동 중 | 무시 |

`collect_data`의 흐름에서 녹화와 저장만 뺀 것이며, success/failed 버튼은 쓰지 않습니다.

## 구조

| 파일 | 역할 |
|---|---|
| `launch.py` | 기존 HOME·GELLO·Franka 실행 흐름에 assist 노드를 끼워 실행 |
| `teleop_flow.py` | record 버튼, 자세 확인, HOME 복귀. 수집기의 `EpisodeFlow`를 재사용 |
| `ui.py` | 카메라와 상태 화면. 종료 요청 외에는 표시만 함 |
| `assist_node.py` | GELLO 명령 전달, 고정 주기 residual 적용, 기록 |
| `paths.py` | 폴더 위치, 기존 모듈 import 경로 |
| `residual.py` | residual 합(EE 거리)을 유지하는 `b` 계산, 크기와 관절 한계 제한 |
| `kinematics.py` | Franka FK와 Jacobian |
| `policy_node.py` | 매 step policy를 실행해 residual 발행 |
| `policy.py` | actor와 탐색 노이즈 |
| `observation.py` | policy가 받는 상태 메시지와 최근 5 step 기록 |
| `vision.py` | 손목 영상 전처리와 ResNet-18 |
| `experience.py` | step마다 특징, 상태, 사람 움직임, residual을 파일에 저장 |
| `reward.py` | 조종 시간과 반대 방향 감점 |
| `replay.py` | 학습 데이터 버퍼 |
| `sac.py` | critic과 SAC 업데이트 |
| `learner.py` | 새 데이터를 읽어 학습하고 가중치를 저장하는 프로세스 |
| `simulate.py` | 가상의 사람으로 학습 코드 검사 |
| `probe.py` | residual 반응 실험의 순서와 발행 |
| `report.py` | 수신 주기, 손떨림, 지연, 추종 오차 계산 |

각 프로세스의 로그는 세션 폴더의 `assist_node.log`, `policy_node.log`, `teleop_flow.log`, `learner.log`, `ui.log`에 남습니다.
assist 노드가 멈추면 로봇은 마지막 목표에서 정지하고 실행기가 종료 절차를 시작합니다.

## residual 입력

`/teleassist/residual`에 로봇 base 기준 `[dx, dy, dz]`(m)를 보냅니다. 한 메시지는 한 번만 적용합니다.
추종이 꺼져 있거나 로봇 상태가 0.5초 넘게 오래되면 적용하지 않습니다.

## 기록

`datasets/teleassist/<날짜>/signals.jsonl`에 한 줄에 하나씩 저장합니다. 시각 `t`는 작업 PC의 수신 시각입니다.

| `kind` | 내용 |
|---|---|
| `command` | 사람 명령 `human`, 로봇으로 보낸 명령 `command` |
| `applied` | 시작 ramp까지 거쳐 실제 실행된 `action` |
| `state` | 측정 관절각 `joints`, EE 자세 `ee_pose` |
| `step` | 사람의 EE 이동량 `human_motion`, residual 요청값과 적용값, `b`와 그 EE 거리 `offset` |

`policy.jsonl`에는 step마다 policy 출력, 노이즈, 계산 시간, 영상 지연을 저장합니다.
`probe`, `policy`, `learn` 실행은 신호를 압축해(`learn`은 `step`과 학습 상태만) `reports/`에도 저장합니다.

`learn` 실행은 `experience.f32`(학습 데이터), `images/`(step마다 손목 왼쪽 컬러 JPEG), `learner.jsonl`(2초마다 학습 상태)도 저장합니다.
가중치는 `datasets/teleassist_learning/<learning.name>/`에 있습니다.
