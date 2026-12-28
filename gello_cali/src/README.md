# GELLO 보정과 추종 확인

실제 캘리브레이션과 로봇 구동은 사용자가 실행합니다. 실행 기록은 `datasets/calibration/gello_sessions/`, 사고 기록은 `datasets/calibration/incidents/`에 보존합니다.

## 사용하는 코드

데모 수집과 동일한 설치 패키지를 그대로 실행합니다.

```bash
ros2 launch gello_driver gello.launch.py
```

패키지 위치는 `/home/jellyho/workspace/ros2_ws/install/gello_driver`입니다. 데모 수집 코드, 공유 GELLO 드라이버와 공유 YAML은 수정하지 않습니다. 개인 offset만 임시 YAML에 넣어 기존 launch의 `params_file` 인자로 전달합니다. 임시 파일은 실행 종료 후 지웁니다.

관절각 계산은 설치된 데모 드라이버 그대로입니다.

```text
관절각 = (raw − 고정 offset) × sign
이후 기존 저역통과 필터 적용
```

별도 소스 node 실행, 시작 시 auto-snap, user trim, 매 프레임 ±180도 접기 처리는 제거했습니다. 데모와 검증의 각도 계산을 따로 유지하지 않습니다.

## 폴더와 실행 방식

설정은 `../config.yaml`, 개인 보정값은 `datasets/calibration/gello_calibration.json`, 실행 기록은 `datasets/calibration/gello_sessions/날짜/`에 있습니다. 이전 코드와 보정 파일은 `_support/setup/backups/gello_before_demo_alignment_20261128_011025/`에 보관했습니다.

아래 인터페이스를 사용합니다. `calibrate`, `verify`, `dry-run`은 설정에 따라 HOME 이동을 수행합니다.

```bash
cd ~/dohyeon/Robot_Franka/gello_cali
./run.sh              # HOME → 기존 보정 읽기 → 개인 offset 저장 → 추종 확인
./run.sh verify       # 저장한 고정 offset 재사용 → HOME → 추종 확인
./run.sh dry-run      # HOME/보정 읽기만 수행. 저장/검증 시작 생략
./run.sh check        # 기존 파일·의존성 확인. 모터 연결 없음
./run.sh local-check  # 작업 PC YAML만 확인
./run.sh test         # 장치 없는 검사
```

새 NUC 서버가 대기 중이면 실행기가 기존 초기화 경로로 연결한 뒤 HOME으로 이동합니다. 로봇 오류가 다시 발생하면 중지하고 원인을 확인합니다.

## 보정값 의미

기존 `calibrate_offsets.py`의 드라이버와 snap 함수를 사용하고, 그 스크립트가 안내하는 HOME 보정량을 더합니다. 결과의 `joint_offsets_deg`는 데모 YAML과 같은 **절대 offset**입니다. `user trim`을 절대 offset으로 사용하지 않습니다. 이전 성공 기록의 절대 offset 숫자는 바꾸지 않고 저장 형식만 맞췄습니다.

Support GELLO and keep its travel clear. J2 hold engages immediately when J2 is within the configured alignment tolerance of calibrated HOME (normally −36°, tolerance 0.20 rad or about 11.5°). This can happen at startup or as you guide the joint into range. Wait for `J2 HOME hold ON` before pressing Record. No automatic J2 sweep is requested. The existing seven-joint alignment check still applies.

The startup check compensates for whole encoder turns on J2 (with HOME hold) and J3 through J7. Only temporary offsets change. The saved calibration and the Record alignment check remain unchanged.

## 준비된 검증 동작

NUC의 기존 `./start_server.sh`가 필요합니다. 다른 record/카메라 보정·평가와 GELLO 드라이버를 종료한 상태에서 시작합니다. GELLO SSH 진입은 작업 PC의 실행기가 담당합니다.

연결 확인 후 추가 3초 대기 없이 HOME으로 이동합니다. HOME 확인 후 GELLO 드라이버와 작업 PC의 기존 record 모드 노드를 시작합니다. 추종은 OFF에서 대기하며, 기존 record 버튼으로 ON/OFF합니다. 재시작 전 두 팔의 관절각 차이가 0.20 rad 이내여야 합니다. 차이가 큰 관절을 화면에 계속 표시합니다.

데이터 수집기는 자동으로 실행하지 않습니다. 정상 검증 후 수집하려면 다른 작업 PC 터미널에서 개인 환경을 활성화하고 `droid_collect_dohyeon`을 실행합니다. 별도의 record/GELLO 드라이버를 중복 실행하지 않습니다.

`Ctrl+C`는 추종 해제, 작업 PC 노드 종료, Franka 현재 자세 유지 요청, GELLO 드라이버 종료·토크 해제를 순서대로 처리합니다. 오류가 발생하면 명령 완료를 가정하지 않고 로그를 확인합니다. 오류 복구와 전원 재시작을 자동으로 수행하지 않습니다.

## 자동 진단 기록

`./run.sh` 또는 `./run.sh verify`가 추종 확인 단계에 들어가면 별도 진단 프로세스도 자동으로 시작합니다. `droid_collect_dohyeon`은 기존대로 별도 터미널에서 실행합니다. 수집 코드와 수집 데이터 형식은 변경하지 않습니다. 이미 실행 중인 검증 세션에는 소급 적용되지 않으므로 새로 시작한 세션부터 기록합니다.

기록 위치는 출력되는 검증 세션 아래 `diagnostics/`입니다.

- `topics.jsonl`: GELLO 명령, Franka에 적용한 action, 실제 관절각·속도·EEF·그리퍼, 추종 상태, 버튼, heartbeat, ROS 오류. 수신한 메시지마다 저장하며 15Hz로 다시 샘플링하지 않습니다.
- `nuc.jsonl`: NUC의 읽기 전용 `GetRobotState`를 기본 50Hz로 조회한 관절각·속도·토크·제어 지연·명령 성공 여부·오류 코드·하드웨어 상태 타임스탬프. C++ 제어기 stdout 파이프도 기본 1초마다 원본을 소비하지 않고 복사합니다. 재연결과 조회 실패 역시 기록합니다.
- `supervisor.jsonl`: 검증 종료 이유. `manifest.json`: 사용한 보정값, 설정, 코드 해시. `logger.log`와 `nuc_ssh.log`: 로거 자체 오류.

매 메시지를 줄 단위로 바로 쓰므로 에피소드 저장이나 성공 버튼을 기다리지 않습니다. 로거는 카메라·시리얼 포트를 열거나 로봇 명령을 보내지 않습니다. NUC 상태 조회/SSH 장애는 별도 로그에 남기며 로봇 서버를 시작하거나 복구하지 않습니다.

ROS 메시지 수신 시각·간격, DDS 발행 시각(지원되는 경우), NUC 상태 시각을 각각 보존합니다. 서로 다른 PC의 단조 시계는 직접 비교할 수 없으며 시각 동기화 오차를 고려해야 합니다. GELLO 원시 엔코더 시각은 기존 ROS 메시지에 없으므로 발행 전 센서 문제와 네트워크 문제를 이 기록만으로 항상 구별할 수는 없습니다. NUC 50Hz 샘플 사이의 순간 변화도 놓칠 수 있습니다. 기존 stdout 파이프가 가득 차거나 스냅샷이 잘리면 해당 상태를 표시합니다. 이 로거는 속도 제한이나 튐 방지 기능이 아닙니다.
