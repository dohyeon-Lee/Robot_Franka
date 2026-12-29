# teleassist 인수인계 (2026-12-28)

로봇 PC(워크스테이션)에서 작업을 이어갈 AI 에이전트를 위한 문서입니다. **이 문서를 먼저 읽고, 3절의 할 일부터 시작하세요.**

| 문서 | 내용 |
|---|---|
| [README.md](README.md) | 실행 방법, policy 입출력, 기록 형식, 파일별 역할 |
| [../DESIGN.md](../DESIGN.md) | 설계와 결정. 맨 위 "2026-12-27 결정 요약"이 최신이고 아래와 다르면 위가 우선 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 2026-12-14 실기 실험(옛 구조)의 결과와 오류 |
| [../sim/README.md](../sim/README.md) | 가상 작업으로 학습 방식을 비교하는 시뮬레이션 |

## 1. 무엇을 하는 연구인가

사람이 GELLO로 Franka를 조종하는 동안 **항상 켜져 있는 작은 residual policy**가 움직임을 보태고, 조종하면서 온라인으로 학습합니다.

```text
사람 (가끔)  ── 움직임 ──┐
                        + ──> 실제 움직임 ──> 로봇
residual policy (항상) ──┘        │
        ^                         └─ eef와 xyz에서 그 step의 residual + 5~7 step 뒤 사람의 수정 = 모방 정답
        └─ 손목 영상, 최근 8 step의 측정 상태와 실제 동작
```

- 목표: task를 정하지 않은 play data로 잡기 같은 low-level 동작을 익힌 뒤, policy만 떼어 VLA나 Agent 아래에 붙이는 것.
- 학습은 **모방만** 합니다. 로봇 코드에는 RL이 없습니다. RL 비교는 `../sim/`에서만 합니다.
- 성공 라벨, 사람이 조종한 구간의 구분은 쓰지 않습니다. 모든 step을 똑같이 학습합니다. 사용자가 정한 방향입니다.

### 실기 action space 비교

기존 eef가 기본값입니다. `./run.sh learn --action-space joint`는 7관절 delta와 그리퍼, `./run.sh learn --action-space xyz`는 기존 7D 동작 이력을 유지하고 손 이동과 그리퍼만 예측합니다. xyz의 방향 목표는 GELLO가 정합니다. `cuda`와 `policy`도 같은 옵션을 받습니다. Joint는 손목 RGB 한 장과 현재 관절각 7개, 실제 그리퍼 열림 1개를 사용합니다. 동작 이력은 입력에서 제외합니다. `_joint_state8_axis_same_step_zscore` 실험은 기존 72차원 및 135차원 Joint 모델과 분리됩니다. 아래 구조 표는 eef 기준입니다. 모드별 입력, 제한, 파일 구분은 README에 있습니다.

## 2. 현재 구조 (2026-12-29, 실기 미확인)

| 항목 | 내용 |
|---|---|
| policy 입력 | 손목 영상 특징 512 + 현재 측정 손 자세 9 + 최근 8 step × (상대 자세 9 + 그리퍼 열림 1 + 목표 변화 6 + 그리퍼 명령 1) = 657개 |
| 모델 | Live Imitation 구조: ResNet-34(GroupNorm, 처음부터 학습, 128×128) + diffusion head. 약 3,240만 파라미터 |
| policy 출력 | 다음 5 step의 이동·회전·그리퍼. 4 step 실행하고 다시 예측. 업데이트 300회 미만은 0 |
| 모방 정답 | 그 step의 residual(노이즈 제외) + `correction_steps`(5~7) step 뒤 사람 동작의 평균. 그리퍼는 3 step 뒤 상태. `present_first: true`면 처음 1000 step만 그 순간의 동작 |
| 탐색 노이즈 | joint 기본값은 꺼짐 (`joint_noise_deg: 0.0`). 학습 이름에 `_no_exploration` 추가. EEF와 XYZ는 `noise_mm: 0` |
| 학습 | 배치 960(240씩 4번), 초당 최대 8회, 매 업데이트 직후 배포. policy는 예측 직전에 최신 가중치 확인 |
| 학습 중 가중치 전달 | 메모리 `/dev/shm/teleassist_<세션>.pt`. `franka_realworld/outputs/<learning.name>/`에 30초마다와 종료 때 저장 |
| 학습 데이터 파일 | `experience_rgb_crop_correction_mask_state145.f32` |
| joint 학습 정답 | 각 동작과 같은 시점의 human + 적용된 residual − 탐색 노이즈. 그리퍼 명령과 개입 마스크도 같은 시점. 처음 512개 사람 조작 전이에서 관절각과 delta의 평균·표준편차를 따로 고정. 그리퍼 제외. 학습 정답은 자르지 않고 추론 시 역정규화 후 관절별 실행 한도 적용. joint는 GELLO 기준 누적 ±1 rad 한도와 손끝 이동·회전 step 한도를 적용하지 않음. 관절 위치, 관절별 보정량과 그 변화량, 전송 속도 제한 유지. 새 이름은 `_joint_state8_axis_same_step_zscore`로 끝남 |
| `learning.human_only` | 기본 true. 각 동작의 5~7 step 뒤 팔 조작 또는 해당 그리퍼 정답 시점의 사람 입력이 있을 때 loss 적용. 학습 이름과 파일명에 `_correction_mask` 추가. 기준은 README.md 참조 |
| `learning.name` | `cup_human5to7_diffusion_crop`. 처음부터 새로 학습. 9~11이 측정값이지만 실기에서 5~7이 더 잘 됐음 |

- 새 step이 2초 넘게 없으면(HOME 이동, 대기) 학습을 쉽니다. 같은 데이터만 반복해 과적합하지 않게 하기 위해서입니다.
- 회전 출력, policy 그리퍼, 방아쇠 토글, 실제 공구와 테이블 간격은 리포트와 함께 실기에서 확인합니다.

### 서버에서 확인한 것과 못 한 것

- 확인: ROS가 필요 없는 테스트 전부 통과. `policy_node`와 `delay`는 가짜 ROS로만 실행. 입력 145개와 모방 정답이 sim의 계산과 같음.
- 못 함: ROS가 필요한 테스트 4개(건너뜀), 로봇, 카메라, GPU에서의 속도.

## 3. 지금 할 일

앞 단계가 통과해야 다음으로 갑니다. **3번부터는 로봇이 움직이므로 사용자가 실행합니다.**

1. **로봇 없이 검사**: `cd ~/dohyeon/Robot_Franka/teleassist/franka_realworld && ./run.sh test`
   - 실패와 `skipped`가 없어야 합니다. 서버에서 건너뛴 4개는 노드끼리 실제로 통신하는지 보는 검사입니다.
2. **GPU 확인**: `franka_realworld`에서 처음에는 `./run.sh setup-cuda`, 이후에는 `./run.sh cuda`를 실행합니다.
   - `envs/teleassist`의 uv 환경에서 `CUDA inference and training OK`를 확인합니다. 설치 후 `./run.sh test`도 다시 실행합니다.
   - `policy`와 `learn`은 HOME 이동 전에 CUDA 검사를 통과해야 합니다. `source activate.sh`만 하면 기존 로봇 제어 환경이므로 결과가 다를 수 있습니다.
3. **`./run.sh`** (NUC에서 `~/dohyeon/start_server.sh`를 먼저 켬): policy 없이 조종감이 전과 같은지, 방아쇠를 끝까지 당길 때마다 그리퍼가 한 번씩 바뀌는지.
4. **`./run.sh probe`**: 손 기준 세 축 이동이 맞는 방향인지. 리포트의 `residual 반응`.
5. **`./run.sh delay`**: 약 2분. 방법은 README의 "timedelay 측정". 리포트의 추천값을 `learning.correction_steps`에 적고, 5~7과 다르면 `learning.name`도 바꿉니다.
6. **`./run.sh learn`**: HOME 전에 Continue Learning(목록에서 선택) 또는 Retrain from Scratch(첫 학습 또는 새 실험)를 선택합니다. 이어서 학습하면 바로 policy가 개입할 수 있습니다. 같은 작업을 10분 이상. 기본값 `present_first: false`에서는 joint는 유효한 사람 조작 512 step, eef와 xyz는 연속 13 step이 모이면 학습을 시작하고, 업데이트 300회부터 팔과 그리퍼에 policy가 개입합니다.
7. 리포트(`reports/<세션>.txt`)를 보고, 사용자에게 확인받아 커밋·push합니다.

실기 전에 원인을 모른 채 남은 문제: NUC 제어기가 조종 중 멈춤(세션 `20261214_205926`), 손목 카메라 USB 끊김, GELLO 수신 공백(최대 720 ms), HOME `update_joints` 시간 초과. 자세한 내용은 EXPERIMENTS.md에 있습니다.

### `learn` 리포트에서 볼 것

| 항목 | 정상 / 볼 점 |
|---|---|
| policy 계산 | 99%가 33 ms 이하. **이번에 가장 주의할 항목**: 모델이 약 3배 커졌고 learner가 같은 GPU를 씀. 먼저 `./run.sh cuda`의 `Policy while training`으로 확인 |
| policy 누락 | 5% 이하, 영상 끊김 거의 0 |
| policy 영상 지연 | 100 ms 이하 |
| 가중치 나이 | 학습 중에는 업데이트마다 배포합니다. 수 초면 learner가 밀리거나 멈춘 것 |
| 모방 오차, 물체당 조종 시간 | 줄어드는지 |
| 그리퍼 변경 | policy가 바꾼 것을 사람이 되돌린 횟수가 줄어드는지 |

policy 계산이 33 ms를 넘으면 `learner.py`에서 배포할 때마다 잠깐 쉬게 해 GPU를 양보합니다. 안전 제한이나 제어 주기는 건드리지 않습니다.

## 4. 반드시 지킬 것

- `./run.sh`는 **시작하면 로봇을 HOME으로 움직입니다.** 로봇이 움직이는 실행은 사용자가 직접 하거나, 매번 사용자에게 확인받은 뒤에만 합니다.
- `./run.sh test`와 `./run.sh report`는 로봇을 움직이지 않습니다.
- 안전 제한(시작 자세 0.2 rad, HOME 허용 오차, 토픽 신선도)을 문제 해결을 위해 늘리지 않습니다. 로봇 오류를 자동으로 복구하거나 재시도하게 만들지 않습니다.
- `.cache/gello_motion_inhibit.json` 때문에 실행이 막히면 지우지 말고 사용자에게 알립니다.
- `collect_data/viewer/config.yaml`(토큰)과 `droid/droid/misc/parameters.py`(비밀번호)는 열거나 출력하지 않습니다.
- 기존 폴더(`collect_data`, `gello_cali`, `droid`, `_support`)의 코드는 지금까지 수정하지 않았습니다. 수집 기능이 깨지지 않게 먼저 `franka_realworld` 안에서 해결합니다.
- 사용자가 이미 거절한 방향은 다시 제안하지 않습니다: 주도권 스케줄이나 모드 전환, GELLO 조종을 EE delta로 바꾸는 것.
- 사용자에게는 한국어로 간결하게 답합니다. 코드는 짧고 읽기 쉽게, `config.yaml`에는 사용자가 바꿀 값만 둡니다.
- 커밋과 push는 사용자가 요청할 때만 합니다.

## 5. 구조

```text
GELLO 장비 ── /gello/joint_command ──> assist_node ── /teleassist/joint_command ──> Franka 노드 ── RPC ──> NUC
                                          ^                                           (기존 코드)
                          /teleassist/residual (policy_node, probe 또는 delay)

record 버튼 ──> teleop_flow ── 추종 ON/OFF 토픽 ──> Franka 노드
                           └─ HOME 요청 ── RPC ──> NUC
```

`launch.py`가 `ui.py` → HOME → `assist_node.py` → GELLO 드라이버 → Franka 노드 → `teleop_flow.py` 순서로 띄웁니다. HOME, GELLO 드라이버, Franka 노드는 기존 `gello_cali` 코드를 호출합니다.

알아둘 점:

- **명령은 절대 joint position**입니다. assist 노드는 residual의 누적(손 위치 차이와 회전)을 기억하고, GELLO 메시지마다 GELLO 관절에서 출발하는 IK로 명령 관절을 구합니다. 누적이 0이면 GELLO 명령을 그대로 보냅니다.
- **Franka 노드의 입력은 ROS remap으로 바꿉니다**(`launch.py`의 `route_robot_through_assist`). 기존의 최신 값만 받는 QoS가 토픽 이름 `/gello/joint_command`를 보고 적용되기 때문에, `action_topic` 값을 바꾸면 이 QoS가 빠집니다.
- **record 흐름은 수집기의 `EpisodeFlow`를 그대로 씁니다.** `teleop_flow.py`는 녹화 부분만 비워 둔 껍데기입니다.
- `import main`은 `gello_cali/src/main.py`를 뜻합니다. 경로 순서는 `paths.py`에서 정하므로 `franka_realworld/src`에 `main.py`를 만들지 않습니다.
- 추종이 꺼지면 누적과 gripper(열림)가 초기화됩니다. record로 정지하면 HOME으로 돌아갑니다.
- GELLO 방아쇠 값은 그대로 보내지 않습니다. 끝까지 당길 때마다 gripper를 반대로 바꿉니다(`gripper.py`).
- 기존 수집기의 `action`은 실행 명령이 아니라 사람 명령입니다. 실행 명령은 `/droid_ros/applied_action`입니다.

## 6. 시뮬레이션에서 알게 된 것

가상 컵 옮기기, 20분 학습, 시드 2개 평균입니다. 시드가 적어 작은 차이는 우연일 수 있습니다. 결과는 `../sim/eval/outputs/`에 있습니다.

| 설정 (폴더) | 컵당 사람 조종 시간, 15~20분 | VLA 역할 1 Hz | residual만 |
|---|---:|---:|---:|
| 학습 전 | 9.6초 | | |
| 순차 학습 (`imitation_sync`) | 2.9초 | 컵당 14초 | 컵당 30초 |
| 비동기 학습 (`imitation`, 지금 방식) | 3.9초 | 15초 | 35초 |
| 비동기, 노이즈 0 (`imitation_clean`) | 4.5초 | 15초 | 27초 |

- 사람과 함께 쓸 때 컵 하나에 걸리는 전체 시간은 거의 그대로(약 12초)이고, 사람이 조종하는 시간이 줄어듭니다.
- 학습 직후 몇 분은 오히려 나빠집니다. 실기에서도 `learn`을 켜고 2~7분은 조종이 힘들 수 있습니다.
- 노이즈 0은 최종 성능이 비슷하고 초반이 더 나빴습니다. 2026-12-29에 우선 끄고 해 보기로 했습니다.
- sim의 카메라는 물체 위치가 그대로 섞인 가짜 특징입니다. 실기는 ResNet 특징에서 위치를 읽어야 해서 더 어렵고, 데이터가 더 필요할 수 있습니다.

## 7. 그다음 단계와 정한 것

- 왼쪽 손목 RGB의 중앙 정사각형을 128×128로 줄여 씁니다. 모델은 Live Imitation(arXiv 2612.16126) 구조이고 `actor_diffusion_crop_correction_mask_state145.pt`와 `learner_diffusion_crop_correction_mask_state145.pt`를 저장합니다. 이 모델은 실기 미확인입니다. 전체 화면을 축소하던 기존 세션의 데이터와 체크포인트는 중앙 크롭 학습 목록에서 제외됩니다.
- [논의 중, 미정] 실제 물리와 손목 영상이 있는 시뮬레이터 실험. 실기 전 확인용으로는 robosuite(Panda, 손목 카메라), 작업을 늘리는 용도로는 OCBench를 후보로 이야기했습니다.
- 추종 중에 누적 residual을 자동으로 줄이지 않습니다. 어긋남이 커지면 record로 끝내고 HOME에서 다시 시작합니다. 이렇게 끊은 것은 실패가 아니라 중간에 잘린 것으로 봅니다.
- 기본 설정에서 이전 기록으로 정했던 `residual.workspace_m`을 제거했습니다. 과거 설정에 명시된 경계는 지원합니다. 기본 설정에서는 policy와 probe, delay 모두 테이블 높이를 검사하지 않습니다.
- 관절 gain은 바꾸지 않습니다. 정지 상태에서 마찰에 묻히는 2~6 mm는 policy가 배우게 합니다.
- [미정] record로 정지할 때마다 HOME으로 가는 방식이 play data를 오래 모을 때도 좋은지.

## 8. 측정값 (2026-12-14)

| 측정값 | 결과 |
|---|---|
| GELLO 수신 주기, 최대 공백 | 20.0 Hz, 133 ms |
| EE 모델 차이 | 0.00 mm |
| 손떨림 99% | 1.31 mm/step. 그래서 "조종 중" 기준은 1.5 mm |
| 로봇 지연 | 160 ms, 약 2.4 step |
| 지연 보정 후 추종 오차 | J1~J4 0.005~0.010, J5~J7 0.015~0.027 rad |
| policy 계산, 영상 지연 (옛 구조) | 99% 6 ms, 73 ms |
| residual 1 / 3 / 5 mm 1회의 실제 이동 | 0.2 / 0.5 / 2.0 mm (5회 연속은 1.3 / 8.9 / 19.7 mm) |

## 9. 문제가 생기면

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
| UI가 안 뜸 | `ui.log`. UI는 실행기와 같은 `robot_ws` Python으로 실행. Tk, Pillow, rclpy 설치 확인 |
| UI 영상이 뚝뚝 끊김 | 작업 서버의 가상 화면에서는 두 영상을 그리는 데 약 150 ms 걸림. 로봇 PC에서도 느리면 `ui.py`의 `show_camera` 최적화. teleop과는 별도 프로세스 |
| GELLO가 자주 끊김 | teleop을 끄고 `cd ~/dohyeon/Robot_Franka && source activate.sh && SSH_AUTH_SOCK= python _support/tools/gello_transport_probe.py` (로봇을 움직이지 않음) |
| "저장된 학습은 지금과 policy 입력이나 residual 한도가 다릅니다" | `config.yaml`의 `learning.name`을 새 이름으로 |

### 확인하지 못한 것

- NUC에 설치된 `robot.py`는 이 저장소의 `droid/droid/franka/robot.py`와 다릅니다. 저장소 사본에는 `update_teleop_pose`가 없습니다.
- Polymetis와 Franka 자체의 관절·속도 한계. 이 저장소의 teleop 경로에는 step당 관절 변화 제한과 작업 공간 제한이 없습니다.
- GELLO 드라이버의 필터와 발행 주기. 다른 장비에 설치돼 있습니다.
