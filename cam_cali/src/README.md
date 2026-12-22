# GELLO 없이 실행하는 DROID 카메라 자동 캘리브레이션

## 실행

처음 실행하거나 보드 검출에 실패하면 아래 **카메라 전용 진단**부터 사용한다.

```bash
cd ~/dohyeon/Robot_Franka/cam_cali
./run.sh detect
```

`detect`는 NUC 연결, 컨트롤러 초기화, HOME, 로봇 이동을 전혀 수행하지 않는다. 두 카메라 원본 영상에서 마커를 검출하고, 화면에는 카메라별 마커 수·ChArUco 코너 수와 READY 여부를 표시한다. **두 화면 모두 READY**가 되도록 조정한 뒤 Q로 종료하고 전체 실행한다. `./run.sh detect --once`는 GUI 없이 한 쌍을 저장하고 결과를 출력한다. 결과는 `datasets/calibration/camera_diagnostics/시각/`에 저장한다.

보드가 외부 영상에서 너무 작거나 비스듬하면 화면에 보여도 마커를 읽지 못할 수 있다. 외부 카메라의 거리·각도 또는 고정 보드 배치를 조정한다. 보정 중·보정 후에는 외부 카메라와 보드를 움직이지 않는다. 카메라를 옮기면 새 위치에서 다시 보정해야 한다.

NUC에서 기존 `./start_server.sh`를 실행하고 로봇의 기존 FCI 실행 조건을 준비한다.
워크스테이션에서는 `franka_ros_dohyeon record`, 데모 collector, 별도 카메라 프로그램을 종료한다.
GELLO와 GELLO 드라이버는 필요 없다.

```bash
cd ~/dohyeon/Robot_Franka/cam_cali
./run.sh
```

화면을 표시할 수 있는 워크스테이션 터미널에서 실행한다. 이 명령은 **실제로 로봇을 HOME으로 이동시키고 이후 자동으로 팔을 움직인다.** HOME 경로와 주변 촬영 공간을 비워 둔다. 프로그램을 실행한 뒤 보드를 두 카메라에 보이도록 책상에 고정한다. 이미 보드가 보이면 5초 후 자동 이동을 시작한다. 보드와 외부 카메라는 평가까지 움직이지 않는다.

1. 두 ZED 카메라와 NUC에 연결한다. 실행 중인 `droid_ros` 노드를 발견하면 중복 실행을 거부한다.
2. NUC 서버가 초기화 전인 경우에만 기존 DROID의 `launch_controller`/`launch_robot`을 호출한다. 초기화된 백엔드를 재시작하지 않는다.
3. 기존 DROID의 관절 HOME 이동을 실행하고 실제 도착 관절각을 확인한다. 그리퍼 열기 명령은 보내지 않는다.
4. 두 영상에서 보드를 검출하고 로봇이 정지해 있으면 5초 카운트다운 후 시작한다.
5. HOME 주변의 제한된 자세로 천천히 이동 → 실제 도착·정지 확인 → 촬영을 반복한다. 처음에는 서로 다른 축의 ±기울기를 사용하고 이후에는 고정 seed로 랜덤 자세를 뽑는다.
6. 기본 계산용 12개와 별도 검증용 3개를 확보하면 자동으로 계산한다. 보드가 안 보이거나 기존 샘플과 비슷한 자세는 저장하지 않고 다음 후보로 넘어간다. 최대 35번 시도한다.
7. 품질 검사를 통과하면 백업 후 Dohyeon 전용 카메라 보정 파일에 적용하고, 바로 UV 평가 화면을 연다. 품질 실패·부족한 샘플은 적용하지 않는다.

계산용 프레임 중 일관되지 않은 것은 최대 20%까지 표시하여 제외하고 다시 계산한다. 원본 파일은 삭제하지 않는다. **제외 후에도 유효한 계산용 샘플 12개가 필요**하다. 부족하면 같은 세션의 미사용 자세에서 계산용 프레임만 추가 촬영한다. 검증용 3개는 파라미터 추정에 사용하거나 계산용으로 바꾸지 않는다. 계산에 남은 프레임과 검증 프레임 모두 기존 3px 기준을 통과해야 적용한다. 제외된 샘플의 인덱스와 오차도 `result.json`에 보존한다.

제외 비율 때문에 모델에 남아 있지만 3px 기준을 넘은 프레임도 유효 샘플 수에 포함하지 않는다. 예를 들어 계산용 14개 중 3개가 일관되지 않으면 유효 샘플은 11개이며, 최소 1개를 더 촬영해야 15개 중 3개 제외(20%)와 유효 12개 조건을 함께 만족할 수 있다. 추가 촬영은 고정 3회 재시도 제한 대신 세션의 미사용 후보 35개 범위 안에서 진행하며, 필요한 추가 샘플 수보다 후보가 적으면 움직이기 전에 중단한다.

이전 촬영이 끝났고 유효한 계산용 샘플만 부족하다면, **보드와 두 카메라를 그대로 유지한 상태**에서 아래 명령으로 이어간다.

```bash
./run.sh resume --session ~/dohyeon/Robot_Franka/datasets/calibration/camera_sessions/세션폴더
```

`resume`은 HOME으로 돌아가지 않고 현재 자세에서 카운트다운 후 미사용 자세로 실제 이동한다. 추가 이동 전 카메라 serial/해상도, 외부 카메라에서 본 보드 자세, 손목 관측으로 계산한 보드의 base 자세가 기존 세션과 맞는지 검사한다. 보드나 카메라를 옮겼거나 보드 크기 설정을 바꾸었다면 새로운 전체 촬영이 필요하다. 최대 후보 35개와 소프트웨어/하드웨어 중단 제약은 그대로 적용된다.

카메라 창의 **Q/ESC**, 터미널의 **Ctrl-C**로 중단할 수 있다. 촬영 중 중단·오류가 나면 이후 이동을 취소하고 현재 측정 자세를 유지하도록 요청한다. 자동 HOME 복귀는 하지 않는다. 이는 소프트웨어 정지 요청이며 하드웨어 비상정지 기능을 대체하지 않는다. HOME은 기존 NUC의 blocking 이동이므로 HOME 도중에는 창의 Q 처리가 실행되지 않는다.

## YAML에서 바꾸는 값

모든 실행 설정은 `../config.yaml`에 있다.

- `motion.home_on_start`: 시작 시 HOME 이동. 기본 `true`.
- `motion.home_joints_rad`: 기존 DROID와 같은 HOME 관절각 7개, rad.
- `motion.translation_range_m`: 측정한 HOME EEF 위치 기준 로봇 base 축 X/Y/Z 범위. 기본 `[0.03, 0.03, 0.02]`, 즉 ±3/3/2 cm.
- `motion.rotation_range_deg`: HOME 방향에 더하는 base 좌표계 회전 벡터 각 성분의 범위. 기본 `[18, 18, 12]`도. Euler 각 범위와는 다르다.
- `motion.linear_speed_m_s`, `motion.angular_speed_deg_s`: 자동 촬영 궤적의 최대 목표 속도. 기본 1.5 cm/s와 6 deg/s. 느린 관측/RPC 루프에서는 더 느려진다.
- `motion.workspace_xyz_m`: 로봇 base 좌표계의 절대 EEF 위치 한계.
- `motion.random_seed`, `motion.max_pose_attempts`: 재현 가능한 랜덤 자세와 최대 시도 횟수.
- `motion.arrival_translation_m`, `motion.arrival_rotation_deg`: 정지 후 목표 근처 도착 기준. 기본 4mm/2도. 계산에는 이 목표가 아닌 측정한 실제 EEF 자세를 저장해 사용한다. 촬영 시 정지 기준(위치 변화 1mm, 회전 변화 0.25도)은 별도다. 도착/정지 실패의 실제 오차와 이유는 `motion_log.json`에 저장한다.
- `min_fit_samples`, `min_holdout_samples`: 계산용/독립 검증용 샘플 수.
- `apply_results`, `evaluate_after_calibration`: 품질 통과 후 저장/평가 여부.
- `runtime.initialize_controller_if_needed`: 초기화 전 NUC 서버에 한해서 컨트롤러 준비 허용.
- `runtime.camera_resolution`, `runtime.camera_fps`: 기본 `HD2K`, 15fps. 검출은 GUI 축소 전의 원본 해상도에서 수행하며 K는 실제 SDK 해상도에서 읽는다. 해상도만 바꾸고 기존 K를 재사용하지 않는다.

설정된 위치 범위는 EEF 궤적의 제한이며, 책상·보드·팔 링크의 충돌을 검사하는 경로 계획기는 아니다. 실제 셋업에서 기본 범위가 적절한지 첫 실행에서 확인해야 한다. 특히 **관절 공간으로 이동하는 HOME 경로에는 촬영용 XYZ 범위·속도 설정이 적용되지 않는다.** 촬영 목표가 workspace를 벗어나면 범위를 조용히 줄이거나 임의의 다른 목표로 대체하지 않고 중단한다.

## 보드와 계산 방법

The Calib.io ChArUco board has 9 rows and 14 columns (OpenCV size 14 × 9), 20 mm per square and 15 mm per marker. The pattern measures 280 × 180 mm without margins. Verify that five printed squares measure 100 mm. The configuration assumes `DICT_5X5_100`, IDs 0–62 and `legacy_pattern: false`. Compare the print with `./run.sh board` and check both views with `./run.sh detect --once` before automatic calibration. Edit `cam_cali/config.yaml.in` and run `./install.sh` from the repository root to change boards. Start a new session after changing boards.

보드를 그리퍼에 붙이지 않고 책상에 고정한다. 두 카메라가 같은 보드를 관찰한다. 손목 카메라의 여러 자세로 hand–eye를 구한 뒤 보드의 base 좌표계를 통해 외부 카메라 변환을 구한다. 정의는 `T_a_b @ p_b = p_a`이다.

1. `X = T_ee_wrist` 계산.
2. 각 자세의 `T_base_board = T_base_ee @ X @ T_wrist_board`가 일정하도록 보정.
3. `T_base_external = T_base_board @ inverse(T_external_board)` 계산.

ZED SDK의 현재 rectified 영상과 해당 해상도의 intrinsics를 사용한다. 렌즈의 공장 intrinsics를 새로 추정하는 별도 intrinsic calibration은 수행하지 않는다. 두 영상과 로봇 상태는 같은 관측/ROS 발행 시각으로 연결하며 하드웨어 노출 동기화는 아니다. 정지 조건을 통과한 프레임만 사용한다.

원본 DROID는 `trajectory_utils/misc.py`의 `calibrate_camera`와 `calibration_utils.py`의 `calibration_traj`에서 주기 궤적을 자동으로 실행한다. 여기서는 보드 고정 방식에 맞춰 **제한된 랜덤 목표와 이동·정지·촬영 방식**으로 구현했다. 기존 함수의 보드 치수·그리퍼 조작·컨트롤러 입력은 그대로 호출하지 않는다.

현재 NUC에 이미 있는 동기식 `update_teleop_pose` RPC를 사용한다. 이름에 teleop이 있지만 GELLO 입력을 사용하는 함수가 아니라 IK와 작은 관절 변화량을 확인하는 EEF 명령 함수다. 해당 RPC가 없는 NUC에서는 이동 전에 실패한다. NUC·GELLO 코드나 다른 사용자의 환경은 수정하지 않는다.

NUC의 `prev_command_successful`은 C++ 클라이언트가 이전 토크값 변화로 추정하는 패킷 상태이며, 개별 캘리브레이션 이동의 성공 여부가 아니다. 이 값 하나가 false라는 이유로 중단하지 않고 관측의 `robot_diagnostics`에 기록한다. RPC/IK 오류, 중단된 컨트롤러, 오래된 상태값, workspace 이탈, 실제 추종/도착 오차 검사는 계속 중단 조건으로 사용한다. 백엔드가 실제 `error_code`를 제공하면 0이 아닌 경우 중단한다. 현재 NUC의 DROID 상태 RPC는 그 필드를 생략하므로, 생략된 값을 0으로 가정하지 않는다.

## 평가

전체 실행 직후 평가 화면이 자동으로 열린다. 따로 결과를 열려면:

```bash
./run.sh eval --session ~/dohyeon/Robot_Franka/datasets/calibration/camera_sessions/세션폴더
```

별도 `eval`은 카메라/상태만 읽으며 HOME 이동이나 컨트롤러 시작을 하지 않는다. 초기화된 NUC 서버가 필요하다.

- 외부 화면 노란 십자: 현재 DROID EEF 원점을 투영한 UV. 손가락 끝과는 다를 수 있다. 측정한 TCP 점을 쓸 때만 `eef_point_offset_m`을 바꾼다.
- 두 화면 초록 점: 검출한 보드 코너.
- 자홍 십자: 계산한 변환으로 예측한 같은 ID의 코너.
- RMSE: 현재 보드 코너의 픽셀 재투영 오차. 보드를 옮기면 이 비교는 유효하지 않다.
- **Space**: 외부 EEF overlay 저장. **Q**: 평가 종료.

손목에서 자기 EEF 점은 가려지거나 카메라 뒤에 있을 수 있으므로, 별도 검증 자세에서 보드 코너 재투영으로 평가한다. 외부 보정은 손목 보정 오차도 이어받는다. 작은 잔차만으로 절대 위치 정확도가 증명되지는 않는다.

## 파일과 결과

- `src/motion.py`: 장비 없는 범위 검증, 랜덤 자세, 속도를 제한한 궤적 생성.
- `src/runtime.py`: 두 ZED, 기존 NUC 연결·HOME·EEF 명령, 캘리브레이션 전용 ROS 영상/자세 발행.
- `src/automatic.py`: 보드 대기, 자동 이동·정지·촬영, 중단 처리.
- `src/geometry.py`: 보드 검출, PnP, hand–eye, 외부 보정, 품질 검사.
- `src/live.py`, `eval/src/project_eef.py`: 촬영 조건 검증과 보정 직후 관측 전용 평가.
- `eval/src/main.py`, `eval/config.yaml`, `eval/run.sh`: 저장 보정값으로 독립 실행하는 UV/반복 이동 평가. 자세한 설정과 조작은 `eval/src/README.md` 참조.
- `eval/src/tests/test_*.py`: 실제 장비를 열거나 움직이지 않는 합성·가짜 RPC 테스트.

ROS 토픽은 `/dohyeon/cam_cali/` 아래에만 발행한다. GELLO 명령 구독이나 데모 데이터 녹화는 하지 않는다.

출력은 `~/dohyeon/Robot_Franka/datasets/calibration/camera_sessions/세션/` 아래에 저장한다. `session.json`, `motion_plan.json`, `motion_log.json`, `samples/`의 원본 PNG/관측 JSON, `result.json`, `applied.json`, `verify_*.png`가 생성된다. `calibration/`에 있던 GELLO 보정 기록은 그대로 유지한다.

`apply_results: true`일 때 품질을 통과한 결과만 `~/dohyeon/Robot_Franka/droid/droid/calibration/calibration_info.json`에 저장한다. 파일 전체를 먼저 백업하고, 현재 손목/외부 serial+side 두 항목만 갱신한다. 다음 데모 수집 노드 실행 시 새 결과를 읽는다.

```bash
./run.sh check                         # 설정 확인: 장비 접근 없음
./run.sh plan                          # 예시 원점의 경로 출력: 장비 접근 없음
./run.sh test                          # 장비 없는 테스트
./run.sh capture                       # 실제 자동 이동/촬영만
./run.sh solve --session /절대/세션경로 # 기존 샘플 재계산: 장비 접근 없음
./run.sh apply --session /절대/세션경로 # 품질 통과 결과 적용: 이동 없음
```

기본 이동 범위와 GUI·NUC·실물 보드가 함께 동작하는지는 실제 장비에서 아직 검증하지 않았다.

참고: [DROID 자동 캘리브레이션 안내](https://droid-dataset.github.io/droid/example-workflows/calibrating-cameras.html), [OpenCV hand–eye](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html), [OpenCV 4.6 보드 레이아웃 변경](https://github.com/opencv/opencv/issues/23152).
