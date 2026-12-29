# Coffee pi05 inference

## SNU coffee FT

Run these commands from `policy_inference`. The step override applies to one invocation.

```bash
./run.sh check --ft-step 5000
./run.sh check --ft-step 10000
```

- Use `download` in place of `check` to fetch the selected checkpoint.
- Use `smoke` to test GPU inference with a saved observation and no robot connection.
- Without a step override, the launcher uses the checkpoint in `config.yaml`.
- Both snapshots predict 15 joint-velocity actions. Set `policy.actions_per_chunk` to 8 to match the trained execution horizon. Keep the original PT normalization files.
- **Running without a subcommand starts the real robot workflow.** It can move to HOME and open the gripper before the first rollout prompt.

## Workflow


기존 LeRobot policy와 DROID 실행 코드를 연결하는 실행기입니다. 기존 파일은 수정하지 않습니다.

```bash
cd ~/dohyeon/Robot_Franka/policy_inference
./run.sh setup   # 개인 Python 3.12 환경·체크포인트·로컬 tokenizer 준비
./download_checkpoint/run.sh  # 다운로드 YAML의 체크포인트만 받기
./run.sh check   # 장치 연결 없는 파일/설정 검사
./run.sh smoke   # 저장된 coffee 관측으로 GPU 추론, 로봇 연결 없음
./run.sh         # 실제 NUC/HOME/카메라 연결 후 Enter로 rollout 시작
```

NUC는 개인용 `~/franka_nuc/start_server.sh`를 켜둡니다. 수집/보정/replay/다른 record는 종료합니다.
HOME과 실제 작업 경로를 비워둡니다. 실행 중 Enter로 중단하고, Ctrl+C로 전체 종료합니다.
지시문은 처음 한 번만 묻습니다. rollout 종료 후 성공 여부에서 Enter는 실패, y는 성공입니다.
답하면 같은 지시문을 유지하고 자동 HOME 복귀 후 다음 실행 Enter만 기다립니다.
계속 실행 여부와 HOME 확인은 다시 묻지 않습니다. 전체 종료는 Ctrl+C입니다.
처음 시작하거나 반복 실험에서 HOME 복귀를 선택하면, HOME 도착·정지 확인 후 그리퍼를 완전히 엽니다.
`--filter`는 초반 2초 동안 velocity 출력의 크기를 서서히 늘립니다.
joint-position 모델에서는 0도가 아닌 시작 시 측정 관절각에서 예측 목표각으로 보간합니다.
그리퍼에는 이 시작 보간을 적용하지 않습니다.
`policy.gripper_max_closure: 0.5`이면 실제 전달되는 그리퍼 명령을 최대 절반 닫힘으로 제한합니다.
0은 완전 열림, 1은 완전 닫힘입니다. 1.0으로 바꾸면 기존 전체 범위로 돌아갑니다.
그리퍼를 여는 명령은 그대로 허용하며, 팔 명령과 모델의 원본 출력은 바꾸지 않습니다.
설정은 프로그램 재시작 시 반영됩니다.

## 재사용하는 코드

- `Skill_Boundary_Detector/lerobot/src/lerobot/policies/pi05/`: PI05Policy 및 predict_action_chunk.
- 같은 LeRobot의 `make_pre_post_processors`: 저장된 전처리·quantile 정규화·tokenizer·역정규화.
- `droid/.../openpi_inference_node.py`: ROS 관측 수신, rollout 감시, chunk 소비와 15Hz 재생 루프.
- `convert_data/replay/src/main.py`의 Backend: NUC 연결, HOME, 상태 검사 및 공식 DROID 명령 해석.
- `jellyho/openpi/src/openpi/serving/websocket_policy_server.py`: 기존 websocket 서버 프로토콜만 사용.

`lerobot_source`는 실제 추론 엔진입니다. `openpi_source`는 통신 서버 파일 위치이며,
OpenPI 모델을 별도로 로딩하거나 LeRobot/OpenPI 중 하나를 선택한다는 의미는 아닙니다.
기존 OpenPI node를 subclass해 필요한 이미지/상태 필드와 action 전달만 연결합니다.
원래 node의 gripper 이진화는 끄고, 0~1 절대 위치를 보존합니다.

## 체크포인트와 입출력

HF `Dohyeon-Lee-02/SkillVLA-checkpoints`의
`outputs_DROID/pi05_FT/bs16_coffee_making_v3_noops_from_bs16_play_data_noops_from_pi05_droid_idle_100000_ep5_f9f1d0b1_idle/checkpoints/005000/pretrained_model`.
원본 가중치·정규화 통계는 그대로 사용합니다. 로컬 tokenizer 경로만 override하며,
새 체크포인트의 비활성 `language_prompt: null` 필드는 로컬 LeRobot 호환용 메타데이터 사본에서 생략합니다.
다운로드 원본 파일은 수정하지 않습니다.

- 외부·손목 RGB → 학습용 변환본과 같은 320×180 BICUBIC → PI05 내부 224×224 패딩.
- 관절 측정각 7 + 측정 gripper 1 → 8차원 state.
- 없는 오른쪽 wrist는 입력하지 않고 기존 PI05 구현의 empty-camera mask를 사용합니다.
- 저장된 processor로 QUANTILES 정규화와 역정규화를 수행합니다.
- 모델은 action 15개를 예측합니다. 실행 개수는 `policy.actions_per_chunk`로 정하며 현재는 15입니다.
- action 형식은 체크포인트 내부 학습 데이터 이름·processor 설정·저장 통계로 자동 판별합니다.
- joint_velocity: DROID 정규화 관절 명령 7 + 절대 gripper 위치 1을 기존 DROID 경로로 보냅니다.
- joint_position: 절대 관절 목표각 7(rad) + 절대 gripper 위치 1을 기존 replay의 absolute 경로로 보냅니다.
- 절대 관절각에는 0.2를 곱하거나 현재 각도를 더하지 않습니다.
- joint-position 목표는 기존 replay의 현재 측정각 대비 오차 제한(`robot.max_original_target_error_rad`, 0.2rad)을 검사합니다.
- NUC의 기존 스무딩·직렬화·게인·하드웨어 제한을 유지합니다.
- 기록 정답 경로와 비교하는 replay용 0.2rad 이탈 검사는 추론에 사용하지 않습니다.

현재 모델은 Play PT100k → coffee v3의 에피소드 `[15,18,24,30,32]`로 FT5k한 joint-velocity 모델입니다.
실행 전 저장된 action 통계를 검사합니다. velocity 모델은 팔 7차원이 `derived.action.joint_velocity`와,
action 평균이 `(목표각 평균−측정각 평균)/0.2`와 일치해야 합니다.
position 모델은 기록된 절대 목표각·그리퍼와 최솟값·최댓값·평균·표준편차가 일치해야 합니다.
position 모델의 FT quantile은 학습 시 다시 계산된 값을 그대로 사용합니다.
전처리와 역정규화의 action 통계도 같아야 합니다. 각 버전의 체크포인트 통계를 그대로 사용하고
v2/v3의 통계값이 서로 같아야 한다고 가정하지 않습니다.
이는 저장된 집계 통계에 대한 검사이며 학습 파일 전체의 행 단위 검증은 아닙니다.
검사 근거는 `.cache/action_contract.json`에 저장합니다.
`paths.sample_dataset`의 v2 관측은 모터 없는 워밍업에만 사용하며, 모델의 정규화 통계를 제공하지 않습니다.

FT 모델은 선택 에피소드의 `action`/`observation.state` 통계(1,693행)를 사용하고,
남아 있는 보조 `source.*` 통계는 전체 원본(17,770행) 기준일 수 있습니다.
이 경우 두 집단이 같아야 한다고 요구하지 않습니다. 로컬 raw의 선택 5개 에피소드 1,704행에서
기존 pause 규칙을 재현한 1,693행으로 명령 `(목표각−측정각)/0.2`와 상태를 계산해,
체크포인트의 count/min/max/mean/std가 모두 일치하는지 확인했습니다.
그 근거는 모델 폴더의 `action_reference.json`에 보관하고, train config·processor의 해시에 연결합니다.
검증 기록이 없거나 변경된 체크포인트는 임의로 검사를 건너뛰지 않습니다.
검증 기록 생성 코드는 `src/ft_reference.py`이며, 원본 가중치와 정규화 값은 수정하지 않습니다.

## 다운로드 위치와 모델 선택

```text
policy_inference/
├── checkpoints/
│   ├── coffee_v2_100000/  # 기존 모델 보관
│   ├── coffee_v3_050000/
│   └── coffee_v3_play_pt100k_ft005000/  # 현재 eval 대상
└── download_checkpoint/
    ├── config.yaml        # 기본 PT 다운로드 설정
    ├── play_pretrained_coffee_ft5k.yaml  # 현재 eval 모델의 다운로드 설정
    └── run.sh             # 이어받기 및 전체 파일 해시 확인
```

`download_checkpoint/config.yaml`에서 받을 모델을 지정하고 `download_checkpoint/run.sh`를 실행합니다.
이미 받은 파일의 해시가 맞으면 다시 받지 않습니다. 다운로드 임시 파일만 `.cache/model_download/`에 둡니다.
eval 대상은 메인 `config.yaml`의 `paths.checkpoint`에서 선택합니다.
기존 모델로 돌아가려면 이 값을 `checkpoints/coffee_v2_100000`으로 바꾸고 재실행합니다.

추가 joint-position 체크포인트는 `checkpoints/coffee_v3_joint_position_050000/`에 보관합니다.
다운로드 전용 설정은 `download_checkpoint/joint_position.yaml`이며, 메인 폴더에서
`./download_checkpoint/run.sh --download-config download_checkpoint/joint_position.yaml`로 받습니다.
다운로드 자체는 eval 대상을 바꾸지 않습니다. 메인 YAML의 `paths.checkpoint`를 이 경로로 지정하면
별도 action-space 옵션 없이 자동으로 절대 관절각 모드가 됩니다. 모르는 형식이나 metadata/통계 모순은 실행 전에 중단합니다.
모델 서버와 로봇 실행기의 판별 결과도 연결 시 서로 일치해야 합니다.

Play PT100k → coffee v3(5 episodes) FT5k 모델의 다운로드 설정은
`download_checkpoint/play_pretrained_coffee_ft5k.yaml`입니다. 저장 폴더는
`checkpoints/coffee_v3_play_pt100k_ft005000/`이며 다운로드만으로 eval 선택을 바꾸지 않습니다.

SkillVLA Predictor/VSA의 다운로드와 평가는 별도 `../skillVLA_inference/`에 있습니다.
그 폴더의 `download_checkpoint/run.sh`로 두 모델을 받고 `run.sh --filter`로 평가합니다.
모델은 `../skillVLA_inference/checkpoints/`에 저장합니다.

모델 서버는 독립된 `envs/dohyeon_pi05`에서 실행합니다. ROS/카메라/NUC는 기존
`dohyeon_droid` 환경을 유지합니다. 모델 환경에서만 legacy openpi-client의 numpy<2
메타데이터 제한을 적용하지 않습니다(현대 LeRobot은 numpy>=2 필요). 메시지 호환성을 검사합니다.
재사용하는 ZeroRPC Backend는 생성부터 종료까지 하나의 소유 스레드에서 호출합니다.
대화형 입력·추론·ROS 스레드가 같은 소켓을 직접 교차 호출하지 않습니다.

`server.log`, `observer.log`는 `.cache` 안에서 매번 덮어씁니다.
`policy.record_video: true`이면 성공(y)인 rollout만 `success_video/`에 영상과 메타데이터를 저장합니다.
실패(Enter/n)는 영상 파일을 저장하지 않습니다. `false`로 바꾸면 영상 저장을 전부 끕니다.
완료된 체크포인트는 `checkpoints/`, 개인 토크나이저·임시 파일은 `.cache/`에 보관합니다.
원래 HF 저장소나 공용 환경은 바꾸지 않습니다.

## 현재 Play PT → coffee FT5k 확인 결과

- 선택 5개 raw 에피소드로 복원한 1,693행의 action/state 통계와 체크포인트가 일치합니다.
- 전체 가중치 로딩 및 GPU 추론 성공. 출력 `15×8`, joint_velocity 자동 판별, 워밍업 후 약 120ms.
- 회귀 검사 23개 통과. 이 검사에서는 로봇에 명령을 보내지 않았습니다.

## v3의 장치 없는 확인 결과

- coffee v3 / 050000 체크포인트 다운로드·전체 파일 해시 검증 완료.
- 전체 가중치 로딩 성공, 출력 float32 `15×8`, 워밍업 후 약 120ms, GPU 최대 할당 약 9.48GB.
- 새 config/processor 호환성과 action 통계 검사 통과. 기존 제어·프롬프트 검사 10개 통과.
- 이 검사에서는 NUC·카메라에 연결하거나 로봇을 움직이지 않았습니다.

joint-position 지원은 자동 판별, 실제 Backend의 모의 RPC 전달, 시작 보간/오차 제한 및 CPU processor로 확인했습니다.
회귀 검사 19개가 통과했습니다. 이 변경에서 실제 로봇 rollout이나 추가 GPU 추론은 실행하지 않았습니다.

## 기존 v2의 장치 없는 확인 결과

- 체크포인트 7개 파일의 원격 해시 검증 완료.
- RTX 5090 / torch 2.10.0+cu128 / transformers 5.3.0에서 전체 가중치 로딩 및 GPU 추론 성공.
- 출력은 float32 `15×8`, 워밍업 후 약 135ms, GPU 최대 할당 약 9.5GB.
- 기존 ROS Python 3.10 클라이언트 ↔ Python 3.12 모델 서버 왕복 추론 약 138ms.
- 상태 신선도·중단 후 명령 방지·선택 램프·RPC 스레드 소유권 검사 5개 통과.
- 위 확인에서는 카메라/NUC에 연결하거나 모터 명령을 보내지 않았습니다. 실제 로봇 rollout은 별도입니다.

기존 동기 chunk 루프를 사용하므로 chunk 갱신 때에는 추론 응답을 기다립니다.
15Hz는 chunk 내부 실행 주기이며, 추론 대기를 포함한 평균 제어 주파수를 보장하지 않습니다.
측정 결과는 `.cache/smoke.json`, `.cache/transport_smoke.json`에 저장합니다.
