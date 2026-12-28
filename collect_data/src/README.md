# 데이터 수집

Start `~/franka_nuc/start_server.sh` on the NUC, then run the following on the workstation.

```bash
cd ~/dohyeon/Robot_Franka/collect_data
./run.sh
```

1. Select a folder or click **+ New folder**. Search matches names and instructions.
2. Check the **Language instruction**. Edits apply only to new episodes.
3. Clear the workspace and support GELLO. **Start session** begins HOME setup. **Cancel** exits before hardware startup.

The folder and instruction stay fixed until you end the session. The picker remembers the last folder. **Delete** moves a local folder to `datasets/.trash/` after confirmation. Use **Undo delete** before closing the picker, or move the timestamped directory back under its original name. Remote datasets are unchanged.

직렬화와 스무딩은 ON으로 시작하며 수집 시작 시 ON을 확인합니다. UI 전환 버튼은 제거했습니다. NUC의 이전 `~/start_server.sh`는 이 새 수집 흐름의 HOME API를 지원하지 않습니다.

| 입력 | 동작 |
| --- | --- |
| 추종 OFF에서 record | 자세 정렬 확인 → 녹화 시작 → 추종 ON |
| 추종 ON에서 record | 실패로 녹화 종료 → 추종 OFF → HOME |
| success | 녹화 중일 때만 성공 저장 → 추종 OFF → HOME |
| failed | 녹화 중일 때만 실패 저장 → 추종 OFF → HOME |

HOME 중에는 버튼 입력을 무시합니다. HOME 완료 후 GELLO를 Franka HOME 자세에 맞춘 뒤 다음 record를 누르세요. 시작 시 기존 0.2rad 자세 차이 검사와 통신 신선도 검사는 유지합니다. record와 80ms 이내에 겹친 success/failed 입력은 기존처럼 record를 우선합니다.

녹화 버퍼를 닫고 실제 추종 OFF 응답을 확인한 다음 HOME을 시작하므로 복귀 동작은 해당 데모에 기록되지 않습니다. 현재 자세에서 정지를 확인한 뒤 기존 DROID 최소 jerk 이동 계획기로 HOME에 이동하고 도착/정지를 확인합니다. HOME 중 상태 조회와 영상 표시는 계속됩니다. 통신 오류·프로그램 강제 종료 때는 새 HOME을 시작하지 않으며 진행 중 HOME은 취소합니다. 제한이나 제어 게인은 변경하지 않습니다.

저장은 백그라운드 대기열에서 순서대로 처리합니다. `saving.max_pending_episodes` 기본값은 3이며 가득 차면 새 녹화만 잠시 기다립니다. 인코딩은 기존 카메라별 병렬 spawn 프로세스이며 CPU 우선순위만 낮춥니다. LeRobot 형식·AV1 코덱·화질·해상도·FPS·보정 메타데이터는 유지합니다. 저장 실패 시 `pending_saves/` 원본을 보존하고 추가 쓰기를 멈춥니다.

성공과 실패는 `datasets/<dataset_name>/success/lerobot/`, `failure/lerobot/`에 각각 독립된 데이터셋으로 저장합니다. 각 폴더에 `meta/`, `data/`, `videos/`와 에피소드별 보정 정보가 있습니다. UI의 총 개수와 성공·실패 개수는 두 폴더를 합산합니다.

`saving.trim_tail_s: 3.0`은 성공·실패 버튼, record 종료, 오류 감지에 따른 자동 실패 저장 모두 마지막 3초를 제외합니다. 15 FPS에서는 영상·action·로봇 상태를 함께 45스텝 제외하고, 남은 구간의 끝에 기존 reward/done 규칙을 적용합니다. 남은 프레임이 없는 3초 이하 데모는 저장하지 않습니다. `0.0`으로 바꾸면 제외 기능이 꺼지며 다음 실행부터 적용됩니다. 저장은 에피소드별 파일 마무리까지 확인하고 완료로 표시하며, 긴 저장을 120초 제한으로 강제 종료하지 않습니다.

UI의 ‘손목캠 오류로 녹화 중단 시’에서 성공/실패를 선택할 수 있습니다. 기본값은 `saving.wrist_camera_error_outcome: failure`이며, 오류 시점의 선택을 적용합니다. 커널 기록으로 손목캠 USB 연결 해제가 확인된 경우에만 적용하고 마지막 3초는 동일하게 제외합니다. 직접 누른 실패 버튼이나 다른 장치·로봇 오류의 결과는 바꾸지 않습니다.

### Send datasets to Hugging Face

Run `./viewer/run.sh` from `collect_data`. Select a dataset folder and choose **Success only** or **Success + Failure**. The episode selector controls playback only. **Send to HF** compares the filtered folder with the private repository. **Check locally** verifies the selection without contacting Hugging Face. **Review upload** compares files against the private repository. Confirm to send only missing files and compatible dataset metadata updates. Identical files are skipped. Remote-only files or conflicting recordings block the upload. No remote files are deleted. Run `./viewer/run.sh --send FOLDER --remote-check` for a read-only comparison from the terminal.

The viewer reads credentials and the private destination from `viewer/config.yaml`. On a new machine, copy `viewer/config.example.yaml` to `viewer/config.yaml` and set `hf.token` or use `HF_TOKEN`. Keep the local file private. Finish collection before uploading.

Each upload uses one folder. The CLI requires one folder name under `datasets/`. Running `--send` alone stops before connecting. Neither mode reads a folder list from YAML.

```bash
# From collect_data/viewer
./run.sh --send --auth-check
./run.sh --send FOLDER --check
./run.sh --send FOLDER --remote-check
./run.sh --send FOLDER
./run.sh --send FOLDER --full
```

The last two commands upload immediately. The default includes successes only. Add `--full` to include failures.


UI에는 두 카메라, EEF 표시, 추종·녹화·HOME 상태와 저장 완료/대기 수를 표시합니다. success/failed는 녹화 시작 버튼이 아닙니다. 마지막 저장 후 **수집 종료 · 로컬 저장**을 누르면 대기 저장과 finalize를 기다립니다. Enter와 UI 종료 모두 로컬 저장·finalize가 끝나면 종료합니다. Hugging Face 업로드 질문과 업로드 처리는 세션 실행본에서 제거했습니다. 녹화 중 Enter 종료는 미저장 에피소드를 폐기합니다.

설정은 `collect_data/config.yaml`, HOME 자세는 `gello_cali/config.yaml`의 `calibration.reference_joints_rad`를 사용합니다. 보정값과 영상은 각 데모에 기존 방식으로 저장됩니다. 세션 기록은 `datasets/collection_sessions/`에 있으며 `episode_flow.json`은 녹화/추종/HOME 상태입니다. 기존 통계 누락은 다음 시작 시 에피소드/프레임 수 검증과 백업 후 통계만 복구합니다.

```bash
./run.sh local-check
./run.sh test
```

위 검사 명령은 로봇을 실행하지 않습니다. 실제 장치 실행 및 HOME 경로 확인은 사용자가 수행합니다.

목표 오차 제한은 기본 OFF이며 UI의 관련 버튼·표시는 제거했습니다. 변경 후 전용 NUC 서버와 수집기를 다시 실행해야 반영됩니다. 직렬화·스무딩 ON과 공식 기본 게인은 유지합니다.

## GELLO 관절값 전송 실험 및 원복

`gello_cali/config.yaml`의 `transport.joint_profile`이 송신·수신 양쪽 설정입니다. 현재 `best_effort`는 `/gello/joint_command`의 Float64MultiArray에만 BEST_EFFORT·KEEP_LAST·depth 1을 적용합니다. 버튼, 카메라, 로봇 상태, 적용 action 토픽은 기존 QoS를 유지합니다. 관절값 일부 유실 및 실제 추종/action 시퀀스 변화는 가능하며 데이터 형식은 유지합니다. 통신 끊김 정지는 유지합니다.

원복: 수집/verify 종료 → `joint_profile: reliable`로 변경 → `./run.sh` 재실행. 기존 RELIABLE·depth 10으로 돌아갑니다. NUC 재시작이나 sudo는 필요하지 않습니다.

공유 GELLO 설치 파일과 DROID 소스는 변경하지 않습니다. 임시 sitecustomize는 관리되는 드라이버·Franka 자식 프로세스 안에서만 대상 토픽의 QoS를 선택합니다. 프로필은 `collector_manifest.json`, `episode_flow.json`, teleop 세션의 `joint_transport.json`에 기록하며 실제 endpoint 생성도 드라이버/Franka 로그에 표시합니다.
