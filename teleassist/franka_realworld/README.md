# teleassist 실제 로봇 (Franka + GELLO)

GELLO teleop 중간에서 policy가 손(집게 패드 중심)을 조금씩 옮기고 돌리며, 그리퍼도 여닫을 수 있습니다. 설계는 [DESIGN.md](../DESIGN.md)에 있습니다.

policy는 손목 영상과 최근 움직임을 보고, **사람과 policy가 함께 실제로 한 움직임을 모방**하도록 조종 중에 학습합니다. 학습 전에는 출력이 0입니다.

## 실행

로봇 제어는 기존 Conda `robot_ws`에서 실행합니다. `policy`와 `learn`의 모델 프로세스는
`envs/teleassist`에서 실행합니다. 이 uv 환경은 ROS 호환을 위해 `robot_ws`의 Python 3.10과
패키지를 공유하고 CUDA용 PyTorch를 별도로 설치합니다. 아래 세 명령은 로봇을 움직이지 않습니다.

```bash
cd ~/dohyeon/Robot_Franka/teleassist/franka_realworld
./run.sh setup-cuda  # 처음 한 번 설치하고 검사 (uv 필요)
./run.sh cuda        # 합성 입력으로 추론 및 학습 1회 검사. 저장된 가중치는 변경하지 않음
./run.sh test        # 전용 환경이 있으면 그 환경에서 검사
```

`policy`와 `learn`은 HOME 이동 전에 전용 환경과 CUDA를 검사합니다. 검사에 실패하면 시작하지 않습니다.

NUC에서 `~/dohyeon/start_server.sh`를 켜고, 다른 수집·추론은 종료합니다. **시작하면 로봇이 HOME으로 이동합니다.**

```bash
./run.sh          # UI 열기 → HOME → record 버튼으로 시작/정지. 종료는 UI 버튼 또는 Ctrl+C
./run.sh probe    # 위와 같고, 추종 중 residual을 자동으로 보내 반응을 측정
./run.sh policy   # 위와 같고, policy를 함께 실행. 학습하지 않음
./run.sh learn    # 위와 같고, 조종하면서 학습
./run.sh report   # 최근 세션의 측정 결과를 다시 계산
```

가상의 사람으로 학습 방식을 비교하는 시뮬레이션은 [`sim/`](../sim/README.md)에 있습니다. policy 입출력과 학습 방식은 여기와 같습니다.

정상 종료하면 측정 결과가 화면에 나오고 `franka_realworld/reports/<세션>.txt`에 저장됩니다. 이 폴더는 git에 포함되므로 push하면 다른 곳에서도 볼 수 있습니다. 원본 기록(`datasets/`)은 포함되지 않습니다.

## 그리퍼 (방아쇠)

GELLO 방아쇠는 **끝까지 당길 때마다 그리퍼를 반대로** 바꿉니다(열림 ↔ 닫힘). 반쯤 당기는 것은 아무 뜻이 없습니다.

- 다시 바꾸려면 방아쇠를 완전히 놓았다가 다시 끝까지 당깁니다.
- policy가 그리퍼를 바꿨는데 틀렸으면 한 번 당겨 되돌리면 됩니다. 2초 안에 되돌리면 그 구간은 "틀린 판단"으로 학습합니다.
- 사람이 바꾼 뒤에는 policy가 한 번 사람과 같은 판단을 해야 다시 바꿀 수 있습니다. policy가 바꾼 직후(0.27초) 당김은 같은 의도로 보고 무시합니다.
- 추종을 멈추면 그리퍼는 열림으로 돌아갑니다.

## policy 입출력

assist 노드가 매 step(15 Hz) 상태를 보내면 policy가 답하고, 그 값은 다음 step에 적용됩니다.
모델은 3 step마다(5 Hz) 다음 5 step의 행동을 예측합니다. 출력은 5×7입니다. 관측 t에서 나온 첫 행동은 t+1에 적용합니다. 미리 건너뛰는 행동은 없습니다.
이전 예측 4·5번과 새 예측 1·2번은 같은 시점을 가리킵니다. 이동과 회전은 smoothstep으로 혼합합니다. 새 예측 비중은 각각 7/27, 20/27이며 3번은 새 예측만 씁니다. 그리퍼는 새 예측을 사용하며, 같은 판단이 3 step 이어져야 바뀝니다. 탐색 노이즈는 혼합 후 매 step 추가합니다.
추종 재시작, 관측 누락, 오래된 영상에서는 남은 예측을 버립니다. 손목 영상이 0.3초 넘게 끊기면 답하지 않습니다. 사람의 명령은 policy를 기다리지 않습니다.

| 출력 | 한도 |
|---|---|
| 손 기준 이동 3 | step당 `max_step_mm`(길이 기준) |
| 손 기준 회전 3 (회전 벡터, 패드 중심 기준) | step당 `max_step_deg` |
| 그리퍼 1 | 1 닫기, -1 열기, 크기 0.3 미만은 의견 없음. 3 step 연속 원해야 바꿈 |

| 입력 | 크기 |
|---|---|
| 손목 왼쪽 영상 → RGB 320×180 → 학습 가능한 ResNet-18 | 512 |
| 측정 손 자세 (로봇 base 기준 위치 3 + 회전 6) | 9 |
| state history: 최근 8 step × (현재 손에서 본 측정 자세 9 + 측정된 그리퍼 열림 1) | 80 |
| actual action history: 최근 8 step × (목표 이동 3 + 회전 3 + 그리퍼 명령 1) | 56 |

매 3 step마다 최신 손목 영상과 최근 8 step(약 0.5초)의 상태·동작을 사용합니다. 두 이력은 최신 step이 맨 앞이고, 위치는 집게 패드 중심 기준입니다. 모델 입력은 512 + 9 + 80 + 56 = 657개입니다. 로봇이 명령을 2~3 step 늦게 따라오므로, 아직 실행 중인 명령까지 보이게 하려고 이력을 넣습니다. 이전 chunk의 남은 예측은 모델 밖에서만 혼합합니다.

관측 t에서 가장 최근 동작은 t−1부터 t까지 GELLO와 적용된 보정을 합친 목표 자세 변화(`total`)와 최종 그리퍼 명령(열기 −1, 닫기 +1)입니다. 입력 이동·회전은 손 기준으로 각 축을 `max_step_mm`, `max_step_deg`에 맞춰 정규화합니다. 사람의 움직임이 크면 1을 넘을 수 있습니다. 추종을 시작하거나 step이 빠지면 이력을 비우고, 그 전에는 현재 자세로 가만히 있었던 것으로 채웁니다. 입력 구성은 sim의 `history: 8`과 같습니다.

학습용 관측과 동작은 15 Hz로 기록합니다. 관측 t의 k번째 정답(k = 1~5)은 t+k부터 t+k+2까지 3 step의 목표 자세(GELLO + 누적 residual) 변화에서 적용된 탐색 노이즈를 뺀 값의 평균과, t+k+2의 그리퍼 명령입니다. 바로 다음 step만 정답으로 쓰면 직전 동작을 이어가는 것만 배워 sim에서 컵 앞에 멈추지 못했습니다. 측정한 로봇 이동량과는 추종 지연 등으로 차이가 날 수 있습니다. `signals.jsonl`에 측정 관절과 목표 자세를 보존합니다.

누적 거리에는 한도가 없습니다. 대신 policy는 손을 `workspace_m` 밖으로 데려갈 수 없고, 관절 한계나 도달할 수 없는 자세가 되면 그 step은 적용하지 않습니다. 사람은 제한하지 않습니다.

## 단계별 확인

### 1. 조종감과 안전 경계 (`./run.sh`, `./run.sh probe`)

학습 없이 방아쇠 조작과 조종감을 먼저 확인합니다. `./run.sh`는 policy 없이 사람 명령만 보내며, 회전 중심(패드 중심)과 IK를 거친 명령이 GELLO를 그대로 따라가는지 볼 수 있습니다.

`probe`는 record로 추종을 시작한 뒤 **78초 동안 GELLO를 가만히 들고 있으면** 됩니다. 처음 10초는 손떨림을 재고, 이후 로봇이 손 기준 세 축으로 1, 3, 5 mm씩 1회와 5회 연속으로 움직였다가 돌아옵니다. 첫 이동은 손가락 반대쪽(손이 아래를 보면 위)이며, 손가락 쪽으로는 움직이지 않습니다. 시작 위치에서 최대 25 mm 벗어나며 언제든 record로 멈출 수 있습니다.

리포트에는 보낸 거리와 실제로 움직인 거리가 나옵니다. 손이 움직인 만큼은 빼고 계산하며, 손이 2 mm 넘게 움직인 동작은 제외합니다.

### 2. policy 실행 (`./run.sh policy`)

`config.yaml`의 `policy.noise_mm`을 0보다 크게 하면 **로봇이 스스로 흔들림**: 원점 근처의 임의의 점으로 3~8 step 동안 이동하고 새 점을 뽑습니다. 회전은 1 mm마다 0.4도입니다. 매번 방향을 바꾸면 마찰에 묻히고, 이동을 계속 더하기만 하면 멀리 밀려나기 때문입니다.

화면 아래에 GELLO 자세에서 벗어난 거리·각도와 그리퍼 상태(누가 바꿨는지)가 나옵니다. 너무 벗어나면 record로 멈추면 됩니다. HOME으로 돌아가며 0이 됩니다.

### 3. 학습 (`./run.sh learn`)

HOME 이동 전에 학습 선택 창이 열립니다. 두 학습 버튼 모두 사전 검사 후 로봇을 HOME으로 이동시킵니다. Cancel 또는 Esc로 취소하면 세션을 만들지 않습니다.

- **Continue Learning**은 목록에서 선택한 학습의 가중치, Adam 상태와 이전 데이터를 이어 씁니다. Data only는 체크포인트 없이 데이터만 이어 씁니다. 학습된 모델은 추종 시작 직후부터 팔과 그리퍼를 움직일 수 있습니다.
- **Retrain from Scratch**는 처음에는 설정 이름을 사용하고, 이미 사용 중인 이름에는 날짜와 시각을 붙입니다. ImageNet 초기 가중치와 빈 데이터로 시작합니다. 이전 파일과 config.yaml은 유지합니다.
- 이후 같은 학습을 이어가려면 목록에서 그 이름을 선택합니다. 별도 명령인 `./run.sh policy`는 여전히 `config.yaml`의 `learning.name`을 사용합니다.

기본 학습 이름은 `cup_rgb_chunk5x3_state145_avg3`입니다. 입력 크기가 다른 학습은 목록에 나오지 않습니다. 첫 실행은 **Retrain from Scratch**를 선택합니다.

- Adam으로 ResNet-18 전체(학습률 3e-5)와 actor(3e-4)를 함께 학습합니다. BatchNorm의 평균과 분산은 고정하고 scale과 bias는 학습합니다.
- 미니배치 64개를 뽑을 때마다 현재 인코더로 특징을 계산합니다. JPEG에서 축소한 RGB 영상은 호스트 메모리에 최대 8,192개 캐시합니다.
- 인코더와 actor 파라미터를 한 텐서로 묶어 공유 메모리에 원자적으로 교체합니다. 추론 프로세스는 변경된 파일을 메모리 매핑해 한 번에 복사합니다.

조종하는 동안 학습합니다. `policy`와 같지만 learner 프로세스가 함께 돕니다(비동기, Live Imitation 방식). 둘은 서로 기다리지 않습니다.

- learner는 새 step이 들어오는 동안 쉬지 않고 학습하고, 5번 업데이트할 때마다 가중치를 배포합니다. step당 업데이트 횟수는 정해져 있지 않습니다.
- policy는 3 step마다 새 chunk를 예측하기 직전에 가장 새 가중치를 가져옵니다. 추종 도중에도 바뀝니다.
- HOME 이동이나 대기처럼 새 step이 2초 넘게 없으면 학습을 쉽니다. 같은 데이터만 반복해 과적합하지 않게 하기 위해서입니다.

**학습이 시작되면 로봇이 policy의 판단으로도 움직이고 그리퍼를 여닫습니다.**

| 화면 표시 | 뜻 |
|---|---|
| Collecting data | 조종 약 70초(1000 step)까지. residual은 노이즈뿐 |
| Training | policy가 바뀌기 시작 |
| Paused | 새 데이터가 없음. 다시 추종하면 이어서 학습 |

- 모방 정답: 앞으로 5 step 각각에 대해, 그 step부터 3 step 동안의 목표 자세 변화(사람 + policy, 탐색 노이즈 제외) 평균과 마지막 step의 그리퍼 상태입니다. 뒤에 연속된 7 step이 있어야 학습합니다.
- 사람이 거의 손을 대지 않아도 되는 곳에서는 policy가 자기 움직임을 그대로 배우므로, 사람은 틀린 곳만 고쳐 주면 됩니다.
- 이상하게 움직이면 record로 멈추면 됩니다. HOME으로 돌아가며 보정은 0이 되고, 그때까지의 데이터는 남습니다.
- policy 입력 구조와 `max_step_mm`, `max_step_deg`는 한 학습 안에서 고정입니다. 다르면 실행되지 않으므로 이름도 바꿉니다.
- 리포트의 `policy 계산` 99%가 33 ms를 넘으면 learner가 GPU를 너무 많이 쓰는 것입니다. `가중치 나이`는 조종에 쓴 가중치가 배포된 지 얼마나 됐는지입니다.
- 배운 policy만 써 보려면 `noise_mm: 0`으로 `./run.sh policy`를 실행합니다.

### 일반 측정

추종 ON 상태에서 GELLO를 10초쯤 가만히 들고 있다가, 평소처럼 1분 정도 움직이면 됩니다.

왼쪽은 손목 카메라 컬러 영상입니다. 오른쪽은 같은 프레임에 policy와 동일한 전처리를 적용한 320×180 RGB 영상입니다. 축소된 픽셀을 그대로 확대해 표시합니다. UI와 policy는 독립적으로 수신하므로 추론 시점과 화면 갱신 시점은 다를 수 있습니다. 아래에는 관절별 GELLO와 로봇의 차이가 나옵니다. Esc로 전체 화면을 해제합니다.

| 상태 | record 버튼 |
|---|---|
| 시작 대기, 모든 관절이 초록(0.2 rad 이내) | 추종 시작 |
| 시작 대기, 빨간 관절 있음 | 시작하지 않음. GELLO를 맞춘 뒤 다시 누름 |
| 추종 중 | 추종 정지 → 보정·그리퍼 초기화 → HOME 복귀 |
| HOME 이동 중 | 무시 |

`collect_data`의 흐름에서 녹화와 저장만 뺀 것이며, success/failed 버튼은 쓰지 않습니다.

## 구조

| 파일 | 역할 |
|---|---|
| `launch.py` | 기존 HOME·GELLO·Franka 실행 흐름에 assist 노드를 끼워 실행 |
| `teleop_flow.py` | record 버튼, 자세 확인, HOME 복귀. 수집기의 `EpisodeFlow`를 재사용 |
| `ui.py` | 카메라와 상태 화면. 종료 요청 외에는 표시만 함 |
| `assist_node.py` | GELLO 명령 전달, 고정 주기 residual·그리퍼 적용, 기록 |
| `paths.py` | 폴더 위치, 기존 모듈 import 경로 |
| `residual.py` | 손 기준 누적 이동·회전, 작업 공간 제한, GELLO 관절에서 출발하는 IK |
| `gripper.py` | 방아쇠와 policy의 그리퍼 판단 규칙 |
| `kinematics.py` | Franka FK, Jacobian, 패드 중심 위치 |
| `policy_node.py` | 5 Hz 예측, 15 Hz residual·그리퍼 발행 |
| `action_chunk.py` | 5개 예측, 3개 실행, 겹치는 2개 이동·회전 혼합 |
| `policy.py` | actor와 탐색 노이즈 |
| `observation.py` | step 메시지 형식과 policy 입력(현재 측정 손 자세, 그리퍼 열림, 직전 동작) |
| `vision.py` | 손목 영상 전처리와 ResNet-18 |
| `experience.py` | step마다 손목 JPEG, 상태, 사람·policy 움직임, 그리퍼를 파일에 저장 |
| `steering.py` | 사람이 조종 중인지 판단 (리포트용) |
| `replay.py` | 학습 데이터 버퍼, 모방 정답 |
| `training.py` | 모방 학습 |
| `learner.py` | 새 데이터를 읽어 쉬지 않고 학습하고 가중치를 배포하는 프로세스 |
| `probe.py` | residual 반응 실험의 순서와 발행 |
| `report.py` | 수신 주기, 손떨림, 지연, 추종 오차, 조종 시간, 그리퍼 변경 계산 |

각 프로세스의 로그는 세션 폴더의 `assist_node.log`, `policy_node.log`, `teleop_flow.log`, `learner.log`, `ui.log`에 남습니다.
assist 노드가 멈추면 로봇은 마지막 목표에서 정지하고 실행기가 종료 절차를 시작합니다.

## residual 입력

`/teleassist/residual`에 숫자 13개를 보냅니다: 손 기준 이동 3(m), 회전 벡터 3(rad), 그리퍼 1, 그중 탐색 노이즈였던 이동·회전 6. 한 메시지는 한 번만 적용합니다.
추종이 꺼져 있거나 로봇 상태가 0.5초 넘게 오래되면 적용하지 않습니다.

## 기록

`datasets/teleassist/<날짜>/signals.jsonl`에 한 줄에 하나씩 저장합니다. 시각 `t`는 작업 PC의 수신 시각입니다.

| `kind` | 내용 |
|---|---|
| `command` | 사람 명령 `human`, 로봇으로 보낸 명령 `command` |
| `applied` | 시작 ramp까지 거쳐 실제 실행된 `action` |
| `state` | 측정 관절각 `joints`, EE 자세 `ee_pose` |
| `step` | 손 기준 사람 움직임 `human`, 방아쇠 `pull`, residual 요청값과 적용값, 노이즈, 합 `total`, 누적 `offset`·`turn`, 그리퍼 `closed`·`changed_by` |

`policy.jsonl`에는 step마다 policy 출력, 노이즈, 계산 시간, 영상 지연, 가중치 나이와 `chunk_index`(0, 1, 2)를 저장합니다. 리포트의 계산 시간은 새 예측을 실행한 step 기준입니다.
`probe`, `policy`, `learn` 실행은 신호를 압축해(`learn`은 `step`과 학습 상태만) `reports/`에도 저장합니다.

`learn` 실행은 `experience_rgb_chunk5x3_state145.f32`(학습 데이터, 숫자는 영상을 뺀 입력 크기), `images/`(step마다 손목 왼쪽 컬러 JPEG), `learner.jsonl`(2초마다 학습 상태)도 저장합니다.
가중치는 `franka_realworld/outputs/<learning.name>/`에 `actor_rgb_chunk5x3_state145.pt`(인코더와 actor 추론)와 `learner_rgb_chunk5x3_state145.pt`(두 모델 및 Adam 상태 복원)로 30초마다, 그리고 끝날 때 저장합니다. 학습 중에 넘기는 가중치는 메모리(`/dev/shm`)에만 둡니다.
