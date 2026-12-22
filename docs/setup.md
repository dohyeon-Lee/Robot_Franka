# 설치 및 인수인계 초안

기존 설치를 기준으로 정리한 문서입니다. 새 PC에서 처음부터 설치하는 절차는 아직 검증하지 않았습니다.

## 장비별 준비 목록

1. 워크스테이션에 프로젝트와 Miniconda를 준비합니다. 현재 전용 환경은 `envs/robot_ws`에 있으며 Python 3.10, ROS 2 Humble, ZED SDK 5.1.2와 pyzed를 사용합니다. ROS_DOMAIN_ID는 1입니다.
2. SSH 별칭 `nuc`, `gello`를 각 장비의 사용자 계정에 연결합니다. [네트워크 주소](../QUICKSTART.md)를 확인하세요. SSH 접속과 제어 서버 시작은 별개입니다.
3. NUC에 실시간 커널과 `~/franka_nuc`을 준비합니다. 이 설치에서는 `enp86s0`가 스위치에 연결됩니다. 다른 PC에서는 인터페이스 이름을 확인하세요. 이전 직결용 `99-franka-direct.yaml`은 사용하지 않습니다.
4. GELLO PC의 `~/workspace/ros2_ws`에 설치된 드라이버 경로를 `gello_cali/config.yaml`과 대조합니다.
5. Edit `config.yaml` and run `./install.sh` to regenerate the local settings. See [installation](install.md).
6. [점검 순서](../QUICKSTART.md)를 따라 환경과 보정 상태를 확인합니다. 카메라 보정값은 `droid/droid/calibration/calibration_info.json`, GELLO 보정값은 `datasets/calibration/gello_calibration.json`에 저장됩니다.

## 설정을 바꿀 때

The Calib.io ChArUco board uses 9 rows and 14 columns (20 mm) and 15 mm markers. Check the [board settings](../cam_cali/src/README.md) against the print. After editing `cam_cali/config.yaml.in`, run `./install.sh` from the repository root and repeat the offline tests below.

```bash
./cam_cali/run.sh test
./gello_cali/run.sh test
./collect_data/run.sh test
```

## 문제 진단

| 증상 | 가장 먼저 확인할 사항 |
|---|---|
| 카메라에 마커가 보이지 않음 | 실제 ChArUco 보드 유무, 인쇄 크기, 두 카메라 시야와 사전 설정 |
| `Socket closed`, `UNAVAILABLE` | NUC의 같은 시각 `controllers-*.log`에서 먼저 발생한 오류 |
| `communication_constraints_violation` | 제어 명령 수신율, 네트워크와 실시간 루프 지연. 이 설치에서는 기가비트 교체 후에도 발생했습니다. ping만으로 재가동을 판단하지 마세요. |
| 그리퍼 `goto=1` | 목표 도착 상태와 위치 안정 여부. 접촉·이동 중에는 초기화를 진행하지 마세요. |
| `Server already running` | NUC에서 4242, 50051, 50052 포트와 기존 세션 확인. 중복 실행 금지 |

시간과 장치별 로그를 보존하세요. 워크스테이션에서 프로그램을 끝내도 NUC 제어기가 남을 수 있습니다. 예기치 않은 동작이 발생하면 비상정지 후 현장 담당자가 원인을 확인할 때까지 재가동하지 마세요.

## 남은 검증

- 실제 보드로 카메라 보정과 결과 평가
- 제어 전환 중 발생한 통신 오류 진단과 재발 여부 확인
- 수집 영상과 관절값의 동기화 및 저장 형식 확인
- 별도 장비에서 설치 절차 재현
