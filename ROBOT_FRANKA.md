# Franka FR3와 GELLO 연구실 워크스테이션

처음 사용하는 분은 [장비와 점검 순서](QUICKSTART.md)를 먼저 읽으세요. 현재 설치에서는 카메라 보정과 실시간 통신 안정성 검증이 남아 있습니다.

| 할 일 | 위치 |
|---|---|
| 배선, IP, 환경, 점검 명령 확인 | [빠른 시작](QUICKSTART.md) |
| NUC server | `~/franka_nuc` on the NUC. The local `setup/nuc/` folder is an older snapshot. |
| 새 장비 준비와 문제 진단 | [설치 및 인수인계 초안](docs/setup.md) |
| 카메라 보정 및 평가 | [cam_cali/](cam_cali/src/README.md), [cam_cali/eval/](cam_cali/eval/src/README.md) |
| GELLO 보정과 추종 검증 | [gello_cali/](gello_cali/src/README.md) |
| 데이터 수집 및 전송 | [collect_data/](collect_data/src/README.md), `collect_data/viewer/` |
| 데이터 변환과 재생 | `convert_data/` |
| 추론과 원격 지원 | `policy_inference/`, `skillVLA_inference/`, `teleassist/` |

## Workstation environment

Run the [installation](docs/install.md) and [collection](docs/use.md) commands from `~/dohyeon/Robot_Franka`. Wherever the shared guide says `cd ~/franka_workstation`, use the directory below instead.

```bash
cd ~/dohyeon/Robot_Franka
./install.sh --verify
```

Keep the existing local `config.yaml`. When setting up a new personal checkout here, set `workstation_env` to `"~/dohyeon/Robot_Franka/envs/robot_ws"` before installation.
 Launchers use the environment configured in `config.yaml` (locally `envs/robot_ws`). Run `./install.sh --verify` for offline checks. Run only one collection or calibration program across all checkouts.

Policy inference, SkillVLA, conversion, and teleassist remain available as source. Their additional dependencies and model weights require separate verification.

## 실행 전

인자 없는 `./run.sh`는 자동으로 팔을 움직일 수 있습니다. 처음에는 점검 명령만 사용하세요. `gello_cali/run.sh dry-run`에도 HOME 이동이 들어 있습니다.

```bash
cd ~/dohyeon/Robot_Franka
./check_setup.sh
```

## 저장소 관리

- `droid/`는 이 프로젝트 전용 DROID와 ROS 2 코드입니다. 별도로 설치한 `~/droid`와 구분하세요.
- `_support/bin/`에는 명령어 진입점, `_support/tools/`에는 진단 도구가 있습니다.
- `envs/`, `.cache/`, `datasets/`와 장비별 보정값은 로컬에 보관합니다. 환경이나 데이터를 Git에 추가하지 마세요.
- 개인 설정은 예시 파일을 복사해 채웁니다. 계정 비밀번호, SSH 키, 업로드 토큰은 공유하지 마세요.
- 추론 구성은 별도의 모델 가중치와 `Skill_Boundary_Detector/lerobot` 소스를 요구할 수 있습니다. 재생·추론 예시의 IP는 실험실 장비에 맞는지 먼저 확인하세요.
