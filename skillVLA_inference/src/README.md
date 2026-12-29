# SkillVLA real-robot evaluation

```bash
cd ~/dohyeon/Robot_Franka/skillVLA_inference
./download_checkpoint/run.sh  # 다운로드 YAML에 지정한 모델 받기/이어받기/해시 검사
./run.sh check               # 장치 연결 없는 설정/코드 공간/명령 단위 검사
./run.sh smoke               # 저장 관측으로 두 모델 GPU 추론. 로봇 연결 없음
./run.sh diagnose            # 동일한 저장 관측에서 pi05/SkillVLA 출력 비교. 로봇 연결 없음
./run.sh --filter            # 실제 NUC/HOME/카메라 연결 후 Enter로 평가 시작
```

NUC의 개인용 `~/franka_nuc/start_server.sh`를 켜둡니다. 수집·보정·replay·다른 추론은 종료합니다.
실행 시 HOME 도착 후 그리퍼를 엽니다. 언어 지시문은 처음 한 번만 확인합니다.
Enter로 현재 rollout 중단, 결과에서 Enter는 실패·y는 성공입니다.
같은 지시문으로 자동 HOME 복귀/그리퍼 열기 후 다음 시작 Enter를 기다립니다.
Ctrl+C는 전체 종료입니다. 성공 영상과 모델 경로/스킬 상태는 `success_video/`에 저장합니다.
성공(y) 저장 시 원본 `episode_...mp4`와 표시 영상 `episode_..._overlay.mp4`를 함께 저장합니다.
표시 영상에는 외부·손목 영상, 목표 UV, full-skill 경로, 스킬 코드·전환 시점이 들어갑니다.
각 원본 영상 프레임과 같은 step의 예측/보정 정보를 사용하며 새 모델 추론은 하지 않습니다.
브라우저 화면을 녹화하는 방식이 아니므로 창 가림이나 닫힘의 영향을 받지 않습니다.
표시 영상 인코딩은 rollout 중단 후 성공 판정 시 수행합니다.
`policy.record_overlay_video: false`로 추가 영상만 끌 수 있습니다. 실패는 둘 다 저장하지 않습니다.

실행하면 카메라/UV 브라우저 화면도 자동으로 열립니다(기본 `http://127.0.0.1:8017/`).
외부 영상의 초록 십자는 Predictor가 선택한 현재 스킬의 목표 UV입니다.
`[-1,-1]`은 좌상단, `[1,1]`은 우하단이며 별도 반전이나 EEF 투영을 하지 않습니다.
UV는 해당 스킬 동안 유지되고 다음 스킬이 선택될 때 갱신됩니다.
손목 영상, 종료 확률, 스킬 코드와 전환 step 이력도 표시합니다.
영상은 추론 중단·시작 대기 중에도 갱신하며, 추론 중단 후 UV는 마지막 예측으로 표시합니다.
같은 코드가 연속으로 선택되어도 스킬 순서가 증가하면 전환으로 표시합니다.
청록 선은 VSA의 보조 full-skill EEF 예측이며, 실제 전송 액션을 적분한 경로가 아닙니다.
기존 LIBERO eval의 full-skill readout과 정규화 해제 로직을 사용합니다.
체크포인트의 base-frame XYZ를 영상 시각과 일치하는 현재 카메라 메타데이터의
K / T_base_camera로 외부 영상에 투영하며, TCP offset을 추가로 더하지 않습니다.
보정 정보가 없거나 영상 해상도가 다르면 임의 투영 대신 대기 사유를 표시합니다.
흰 점은 예측 시작, 분홍 점은 예측 끝입니다. 경로는 재계획 시 갱신합니다.
현재 dual-bottleneck VSA는 시각화용 보조 denoising이 추가로 필요합니다.
동일 입력·seed의 액션 ON/OFF 일치 검사는 통과했지만 재계획 계산 시간은 늘어납니다.
`viewer.full_skill_trajectory: false`로 이 추가 계산과 경로 표시만 끌 수 있습니다.
`viewer.enabled: false`로 끌 수 있고 프리뷰 해상도/FPS/브라우저 열기도 YAML에서 조절합니다.
화면은 관측 전용입니다. 창을 닫는 것으로 로봇 평가가 멈추지는 않습니다.

## 재사용하는 실행 방식

- LeRobot의 `SkillExpertPolicy.from_pretrained`로 VSA를 그대로 로딩합니다.
- 같은 policy의 `load_external_skill_predictor`로 Predictor 전체 가중치를 붙입니다.
- Libero `train_skillVLA/PT/eval/src/run_eval.py`의 `Stage1OraclePolicy`,
  `VLMCheckpointTerminator`, `_ensure_skill_runtime_steps`를 수정 없이 사용합니다.
- Predictor가 스킬 코드와 목표 UV를 예측하고, VSA가 행동을 생성합니다.
  VSA 내장 종료 판단이 다음 스킬을 시작합니다. 스킬 계획·종료 로직을 새로 구현하지 않습니다.
- 실환경에는 GT 스킬/UV/종료 시점이 없습니다. 외부 Predictor와 학습된 종료 판단만 사용합니다.
  wrapper의 빈 reference는 batch 크기 1을 위한 내부 bookkeeping이며 GT label은 주입하지 않습니다.
- 로봇 연결·HOME·관측 ROS node·정지·그리퍼 상한·성공 영상은 기존
  `policy_inference`와 `convert_data/replay`의 검증된 경로를 재사용합니다.

관측은 외부/손목 RGB와 측정 관절각7+그리퍼1입니다. 원본 RGB를 학습 데이터와 같은
320×180 BICUBIC으로 만든 뒤 기존 모델의 crop/resize/tokenizer를 적용합니다.
VSA와 Predictor 각각의 저장된 정규화 좌표계를 그대로 로딩하며, 기존 eval helper가
외부 Predictor용 prompt를 올바른 스케일로 맞춥니다. 모델 원본 가중치/통계는 수정하지 않습니다.
목표 UV는 Predictor 출력이며 캘리브레이션에서 계산한 GT UV를 입력하지 않습니다.

## 설정

- `paths.predictor_checkpoint`, `paths.vsa_checkpoint`: 서로 같은 스킬 코드 공간의 두 모델.
- `skill.n_action_steps`: VSA action chunk 중 실행할 개수. 기본 5(Libero FT eval 기본값).
- `skill.end_threshold`, `min_skill_steps`, `max_skill_length`: 학습된 종료 판단과 재계획 설정.
- `policy.max_steps`: rollout 전체 최대 길이. 기본 3000.
- `policy.gripper_max_closure`: 0=열림, 0.5=절반 닫힘 상한, 1=전체 범위.

클라이언트는 매 step 관측을 보내지만 VSA는 자체 action queue로 재계획 간격을 유지합니다.
실제로 로봇 RPC에 보낸 명령을 다음 관측에서 확인하여 종료 판단의 실행 step을 갱신합니다.
누락되거나 순서가 틀린 실행 확인은 다음 명령 생성을 중단합니다.
`--filter`는 첫 명령부터 2초간 팔 명령을 0으로 유지한 뒤 3초에 걸쳐 정상 크기로 올립니다.
`policy.startup_filter.hold_s` / `ramp_s`로 조절합니다. 그리퍼는 곱하지 않습니다.
15Hz는 목표 주기이며 실제 속도는 Predictor/VSA/종료 추론과 통신 지연에 따라 달라집니다.

## 움직임 크기 진단

`diagnose`는 `paths.sample_dataset`에서 기본 0, 30, 90, 180번 프레임을 사용해
두 모델의 정규화 전후 액션과 DROID 목표 변화량을 비교합니다.
pi05 모델은 `paths.pi05_config`에서 선택한 모델입니다. 각각 자기 체크포인트의
정규화를 유지하며, 결과는 `.cache/model_comparison.json`에 저장합니다.
이는 고정 관측 비교이며 실제 로봇에서의 지연·동역학을 재현하지 않습니다.

실제 실행에는 `.cache/control_trace.jsonl`을 자동으로 남깁니다.
관측 관절각, 정규화 전후 액션, 필터 이후 전송 액션, NUC 응답의 목표 관절각,
명령 직전 측정각, 명령 간격, 추론/RPC 시간을 기록합니다.
추가 로봇 RPC나 움직임 명령은 발행하지 않습니다.
재연결 시 기존 기록에 이어 쓰며 파일은 8MiB마다 한 번 회전하여 최대 약 16MiB로 제한합니다.

## 폴더와 환경

`src/`, `config.yaml`, `run.sh`, `download_checkpoint/`, `checkpoints/`, `success_video/`를 사용합니다.
임시 다운로드·tokenizer·최근 실행 로그는 `.cache/`에 둡니다. 로그는 매번 덮어씁니다.
모델은 기존 개인 Python 3.12 `envs/dohyeon_pi05`, ROS/NUC는 `../activate.sh`의 `robot_ws` 환경을 사용합니다.
새로운 전역 Conda 환경이나 다른 사용자의 소스는 수정하지 않습니다.

## Recovering a stopped session

If the robot connection fails, the interactive SkillVLA launcher keeps the model loaded when cleanup succeeds. The camera observer and robot connection close. The launcher retains the lab locks until exit.

1. Verify the robot is stationary. Inspect Franka Desk and the NUC controller log. Resolve the fault before retrying. Repeated communication faults require troubleshooting.
2. Check HOME path and gripper clearance. Type `HOME` at the recovery prompt to reconnect, run preflight, move HOME and open the gripper. Enter alone does nothing here.
3. Confirm the instruction and press Enter at the evaluation prompt for a new rollout. The previous action queue is discarded.

Use `q` to exit instead. If the policy server exits or session cleanup is incomplete, restart after resolving the issue. Tracebacks are in `.cache/session_errors.log`. Control traces rotate by size across reconnects.

## SNU coffee checkpoints

The example pairs Predictor 5k with VSA 10k. The local config.yaml selects the active pair. To compare both versions without connecting to the robot, run these commands from `skillVLA_inference/`.

```bash
./run.sh check
./run.sh smoke
./run.sh smoke --vsa-step 5000
```

The step override applies to one invocation. It selects `checkpoints/vsa_5k` or `checkpoints/vsa_10k`. To use Predictor 10k, set `paths.predictor_checkpoint` to `checkpoints/predictor_10k` in `config.yaml`. The VSA flag never changes the predictor. Each smoke test reads a saved observation and replaces `.cache/smoke.json`.

**Live operation** — Running `./run.sh --filter` requests HOME and opens the gripper before the first rollout prompt. Check the workspace, payload and gripper clearance before starting.
