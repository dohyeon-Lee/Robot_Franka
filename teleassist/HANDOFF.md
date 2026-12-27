# teleassist 인수인계 (2026-12-15)

로봇 PC에서 이어서 작업할 에이전트(Codex)를 위한 문서입니다.
설계는 [DESIGN.md](DESIGN.md), 사용법과 기록 형식은 [src/README.md](src/README.md)에 있습니다.

## 1. 현재 상태

GELLO teleop 중간에서 작은 residual을 더하는 연구입니다. 2026-12-14 실제 로봇에서 첫 온라인 학습을 실행했고(결과 [EXPERIMENTS.md](EXPERIMENTS.md)), 그 뒤 **입출력과 학습 방식을 바꿨습니다**(DESIGN.md 맨 위 "2026-12-15 결정 요약"). 새 코드는 서버에서 테스트(가짜 ROS 포함)만 통과했고 **실기에서는 아직 실행하지 않았습니다.**

| 항목 | 상태 |
|---|---|
| GELLO 명령 전달, 손 기준 이동·회전 누적, 작업 공간 제한, IK | 구현 (2026-12-15 새 구조, 실기 미확인) |
| 신호 기록과 측정 리포트 | 구현 |
| UI: 카메라 2개, 관절 정렬, record 시작/정지, 종료 | 구현 |
| 실제 ROS 통신, 로봇, 카메라, GELLO, NUC 연결 | 2026-12-14 첫 실행. teleop과 기록 정상 |
| residual 반응 실험 `./run.sh probe` | 2026-12-14 실행. 결과는 4절 |
| policy 연결과 탐색 노이즈 `./run.sh policy` | 옛 구조로 실기 실행. 새 구조는 실기 미확인. NUC 제어기 정지 원인 미확정 |
| 모방 학습 `./run.sh learn` | 새 구조로 구현, 실기 미확인. 옛 구조(RL)는 실기 235초 실행 후 손목 USB 단절로 중단 |
| 방아쇠와 policy gripper | 구현, 실기 미확인 |

코드는 ROS가 없는 서버에서 작성했습니다. 계산은 단위 테스트로, 노드와 record/HOME 흐름은 모의 ROS·NUC로, UI는 가상 화면에서 확인했습니다.

## 2. 반드시 지킬 것

- `./run.sh`는 **시작하면 로봇을 HOME으로 움직입니다.** 로봇이 움직이는 실행은 사용자가 직접 하거나, 매번 사용자에게 확인받은 뒤에만 합니다.
- `./run.sh test`와 `./run.sh report`는 로봇을 움직이지 않습니다.
- 안전 제한(시작 자세 0.2 rad, HOME 허용 오차, 토픽 신선도)을 문제 해결을 위해 늘리지 않습니다. 로봇 오류를 자동으로 복구하거나 재시도하게 만들지 않습니다.
- `.cache/gello_motion_inhibit.json` 때문에 실행이 막히면 지우지 말고 사용자에게 알립니다.
- `collect_data/send/config.yaml`(토큰)과 `droid/droid/misc/parameters.py`(비밀번호)는 열거나 출력하지 않습니다.
- 기존 폴더(`collect_data`, `gello_cali`, `droid`, `_support`)의 코드는 지금까지 수정하지 않았습니다. 수집 기능이 깨지지 않게 먼저 `teleassist` 안에서 해결합니다.
- 사용자가 이미 거절한 방향은 다시 제안하지 않습니다: 주도권 스케줄이나 모드 전환, GELLO 조종을 EE delta로 바꾸는 것.
- 사용자에게는 한국어로 간결하게 답합니다. 코드는 짧고 읽기 쉽게, `config.yaml`에는 사용자가 바꿀 값만 둡니다.

## 3. 구조

```text
GELLO 장비 ── /gello/joint_command ──> assist_node ── /teleassist/joint_command ──> Franka 노드 ── RPC ──> NUC
                                          ^                                           (기존 코드)
                          /teleassist/residual (policy_node 또는 probe)

record 버튼 ──> teleop_flow ── 추종 ON/OFF 토픽 ──> Franka 노드
                           └─ HOME 요청 ── RPC ──> NUC
```

`launch.py`가 `ui.py` → HOME → `assist_node.py` → GELLO 드라이버 → Franka 노드 → `teleop_flow.py` 순서로 띄웁니다. HOME, GELLO 드라이버, Franka 노드는 기존 `gello_cali` 코드를 호출합니다.

알아둘 점:

- **명령은 절대 joint position**입니다. assist 노드는 residual의 누적(손 위치 차이와 회전)을 기억하고, GELLO 메시지마다 GELLO 관절에서 출발하는 IK로 명령 관절을 구합니다. 누적이 0이면 GELLO 명령을 그대로 보냅니다.
- **Franka 노드의 입력은 ROS remap으로 바꿉니다**(`launch.py`의 `route_robot_through_assist`). 기존의 최신 값만 받는 QoS가 토픽 이름 `/gello/joint_command`를 보고 적용되기 때문에, `action_topic` 값을 바꾸면 이 QoS가 빠집니다.
- **record 흐름은 수집기의 `EpisodeFlow`를 그대로 씁니다.** `teleop_flow.py`는 녹화 부분만 비워 둔 껍데기입니다.
- `import main`은 `gello_cali/src/main.py`를 뜻합니다. 경로 순서는 `paths.py`에서 정하므로 `teleassist/src`에 `main.py`를 만들지 않습니다.
- 추종이 꺼지면 누적과 gripper(열림)가 초기화됩니다. record로 정지하면 HOME으로 돌아갑니다.
- GELLO 방아쇠 값은 그대로 보내지 않습니다. 끝까지 당길 때마다 gripper를 반대로 바꿉니다(`gripper.py`).
- 기존 수집기의 `action`은 실행 명령이 아니라 사람 명령입니다. 실행 명령은 `/droid_ros/applied_action`입니다.

## 4. 지금 할 일

**새 구조를 실기에서 단계별로 확인합니다.** 각 단계는 사용자가 실행합니다.

0. 먼저 해결할 것: NUC 제어기가 조종 중 멈춘 원인(세션 205926), 손목 카메라 USB 끊김, GELLO 공백(최대 720 ms), HOME `update_joints` 시간 초과.
1. `./run.sh test`: 실패와 `skipped`가 없어야 합니다.
2. `./run.sh`: policy 없이 조종감이 전과 같은지, 방아쇠로 gripper가 한 번씩 바뀌는지.
3. `./run.sh probe`: 손 기준 세 축 이동이 맞는 방향으로 나오는지. 리포트의 `residual 반응`.
4. `./run.sh policy`, `noise_mm: 2`: 회전 노이즈가 함께 들어갑니다. 조종할 만한지, 작업 공간 경계(`residual 막힘`)가 적절한지.
5. `./run.sh learn`: 같은 작업을 10분 이상. 리포트의 `물체당 조종 시간`, `모방 오차`, `그리퍼 변경`을 봅니다.

아래는 2026-12-14까지의 실험 기록입니다. 옛 구조 기준이므로 반복 실행 지시로 읽지 마세요.

### 수행한 실험 순서 (기록)

1. `./run.sh test`: 실패와 `skipped`가 없어야 합니다.
2. `./run.sh policy`, `noise_mm: 5`(사용자, **로봇이 스스로 흔들림**): 1분 이상 팔을 넓게 움직이며 조종합니다.
   - 리포트의 `보정 밀림`이 1 mm 이하여야 합니다. 수정 전 값은 약 20 mm였습니다.
   - 조종감이 전과 같아야 합니다.
3. `./run.sh learn`(사용자): 2번이 정상일 때만. 학습이 시작되면 **로봇이 policy의 판단으로도 움직입니다.**
   - 같은 물체 집어 옮기기를 10분 정도 반복합니다. 힘들면 record로 끊고 다시 시작해도 데이터는 이어집니다.
   - 리포트의 분별 표에서 `반대 벌점`이 줄어드는지, `물체당 조종 시간`이 줄어드는지 봅니다. `조종 시간` 비율은 빨라져도 잘 안 줄어듭니다(시뮬레이션 70% → 62~65%).
   - policy 계산 99%가 33 ms, 누락이 5%를 넘으면 learner가 GPU를 많이 쓰는 것입니다. `learner.py`의 `UPDATES_PER_STEP`을 줄입니다.
4. `teleassist/reports/`를 사용자에게 확인받아 커밋·push합니다.

GELLO 통신: probe 중 330~370 ms 공백이 17번 있었지만 policy 실행 세 번에서는 182 ms 한 번뿐이었습니다. 다시 나타나면 teleop을 끄고 아래 검사를 실행합니다(로봇을 움직이지 않음).
`cd /home/rllab2/dohyeon/Robot_Franka && source activate.sh && SSH_AUTH_SOCK= python _support/tools/gello_transport_probe.py`

| 리포트 항목 | 정상 |
|---|---|
| policy 계산 | 99%가 33 ms 이하 |
| policy 영상 지연 | 100 ms 이하 |
| policy 누락 | 5% 이하, 영상 끊김 거의 0 |
| residual 누적 | 노이즈 0이면 정확히 0 |
| 한도 근처 | 노이즈 5 mm에서 거의 0% |
| 보정 밀림 | 1 mm 이하. 한도에 닿은 적이 있으면 커질 수 있음 |

### policy 연결 확인(완료)

노이즈 없이 35초, 5 mm로 73초와 71초 실행했습니다. 계산 99% 6 ms, 영상 지연 99% 73 ms, 누락 0%.
보정의 약 90%가 실제 움직임으로 나왔습니다. 정지 상태의 1회 이동(probe)보다 마찰의 영향이 훨씬 작습니다.

### probe 결과(완료)

| 보낸 거리 | 실제 이동 |
|---|---|
| 1 / 3 / 5 mm 1회 | 0.2 / 0.5 / 2.0 mm |
| 1 / 3 / 5 mm 5회 연속 | 1.3 / 8.9 / 19.7 mm |

낮은 관절 gain과 마찰 때문에 정지 상태에서 2~6 mm가 묻힙니다. 사용자와 정한 방향은 **gain은 바꾸지 않고 policy가 배우게 하는 것**입니다.

### 첫 측정(완료)

순서대로 진행하고, 앞 단계가 통과해야 다음으로 넘어갑니다.

1. **로봇 없이 검사**: `cd /home/rllab2/dohyeon/Robot_Franka/teleassist && ./run.sh test`
   - 서버에서 건너뛴 `test_pass_through_residual_hold_and_reset`이 여기서는 실제로 실행돼야 합니다. 노드 통신, remap, QoS를 함께 확인합니다.
   - `skipped`가 남으면 ROS, Tk, Pillow 중 무엇이 없는지 확인합니다.
2. **실행(사용자)**: NUC에서 `~/dohyeon/start_server.sh`를 켠 뒤 `./run.sh`
   - UI가 HOME 전에 뜨는지, 카메라 두 개가 나오는지
   - GELLO가 어긋나면 해당 관절이 빨갛게 표시되고 record로 시작되지 않는지
   - record 시작 → 추종 → record 정지 → HOME → 다시 시작이 되는지
   - UI 종료 버튼과 Ctrl+C로 정리되고 GELLO 토크가 풀리는지
   - 조종감이 기존 수집 때와 같은지
3. **측정**: 추종 중 GELLO를 10초쯤 가만히 들고 있다가 1분 정도 평소처럼 조종하고, 종료. 결과는 `teleassist/reports/<세션>.txt`에 자동 저장됩니다. 오류로 끝났으면 `./run.sh report`로 다시 계산합니다.
4. **결과 전달**: 아래 표를 채우고, 사용자에게 확인받아 `teleassist/reports/`와 함께 커밋·push합니다.

| 측정값 | 쓰는 곳 | 결과 |
|---|---|---|
| GELLO 수신 주기와 최대 공백 | 제어 주기, 통신 상태 | 20.0 Hz, 133 ms. 정상 |
| EE 모델 차이 | 1 mm를 크게 넘으면 Jacobian 기준점이나 로봇 모델(`fr3.xml`) 확인 | 0.00 mm. 정상 |
| 손떨림 99% | 보상의 "사람이 조종 중" 기준 ε | probe에서 10초 정지 중 1.31 mm/step. ε은 1.5로 시작 |
| 로봇 지연 | 보상에서 앞으로 볼 step 수 k | 160 ms = 약 2.4 step |
| 지연 보정 후 추종 오차 | 3 mm residual이 실제 움직임으로 나오는지 판단 | J1~J4 0.005~0.010, J5~J7 0.015~0.027 rad. probe 결과 참고 |

### 문제가 생기면

로그는 `datasets/teleassist/<날짜>/`에 있습니다.

| 파일 | 내용 |
|---|---|
| `assist_node.log`, `policy_node.log`, `learner.log`, `teleop_flow.log`, `ui.log` | 새로 만든 프로세스의 오류 |
| `episode_flow.json`, `ui_state.json` | 현재 상태와 오류 메시지 |
| `teleop/<날짜>/verification_gello.log`, `verification_franka.log` | 기존 GELLO 드라이버와 Franka 노드 |
| `signals.jsonl` | 기록된 신호 |

| 증상 | 먼저 볼 곳 |
|---|---|
| 추종 ON인데 로봇이 안 움직임 | `ros2 topic info -v /teleassist/joint_command`에서 발행 1, 구독 1과 QoS 일치 |
| 로봇이 늦게 따라옴 | Franka 로그에 `subscription BEST_EFFORT depth=1`이 있는지 |
| "NUC에서 업데이트된 start_server.sh" 오류 | NUC에서 공용 `~/start_server.sh`를 켠 경우. `~/dohyeon/start_server.sh` 사용 |
| 준비 단계에서 멈춤 | `teleop/` 아래 두 로그, 다른 record·보정 프로그램 실행 여부 |
| UI가 안 뜸 | `ui.log`. UI는 `/usr/bin/python3`(시스템 Tk, Pillow)로 실행 |
| UI 영상이 뚝뚝 끊김 | 작업 서버의 가상 화면에서는 두 영상을 그리는 데 약 150 ms 걸림. 로봇 PC에서도 느리면 `ui.py`의 `show_camera` 최적화. teleop과는 별도 프로세스 |

## 5. 그다음 단계

측정값이 나온 뒤 사용자와 확인하고 시작합니다. 자세한 내용은 DESIGN.md에 있습니다.

1. 새 구조의 실기 학습 결과를 보고 설정 조정.
2. 저주파 상위 신호(VLA·Agent 대신 사람이 가끔 짧게 주는 신호)만으로 얼마나 되는지 평가.

사용자와 정한 것:

- 추종 중에 `b`를 자동으로 줄이지 않습니다. 어긋남이 커지면 record로 끝내고 HOME에서 다시 시작합니다.
- 이렇게 끊은 에피소드는 실패가 아니라 중간에 잘린 것(truncation)으로 저장합니다.
- 노이즈 5 mm는 조종할 만했습니다(옛 구조). 새 구조는 회전 노이즈가 추가되어 기본값을 2 mm로 낮췄습니다. 시뮬레이션에서 2 mm도 결과가 비슷했습니다.
- 누적 한도(`max_offset_mm`)는 없앴고, 작업 공간(`residual.workspace_m`)으로 제한합니다. 기본값은 이전 기록의 패드 중심 범위(x 0.30~0.77, y −0.26~0.05, z 최저 0.05 m)에 맞췄습니다(x 위쪽은 0.75로 조금 좁음).
- 학습에는 요청한 residual이 아니라 실제 적용된 residual을 씁니다.

### 아직 정하지 않은 것

- 지금은 record로 정지할 때마다 HOME으로 갑니다. play data를 오래 모을 때도 이 방식이 좋은지 사용자 확인이 필요합니다.

### 확인하지 못한 것

- NUC에 설치된 `robot.py`는 이 저장소의 `droid/droid/franka/robot.py`와 다릅니다. 저장소 사본에는 `update_teleop_pose`가 없습니다.
- Polymetis와 Franka 자체의 관절·속도 한계. 이 저장소의 teleop 경로에는 step당 관절 변화 제한과 작업 공간 제한이 없습니다.
- GELLO 드라이버의 필터와 발행 주기. 다른 장비에 설치돼 있습니다.
