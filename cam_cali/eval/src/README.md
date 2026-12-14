# 저장한 보정값으로 EEF 투영과 반복 이동 확인

## 실행

```bash
cd /home/rllab2/dohyeon/Robot_Franka/cam_cali/eval
./run.sh
```

기존 캘리브레이션/평가 창, `franka_ros_dohyeon record`, collector 등 같은 카메라나 로봇을 사용하는 프로그램은 종료한다. NUC 서버와 이미 초기화된 제어기는 켜져 있어야 한다. 기본 실행은 **시작 시 HOME으로 한 번 이동**한다. 컨트롤러 시작/재시작·그리퍼 조작·보정값 재계산/덮어쓰기는 하지 않는다. NUC를 새로 켜서 서버만 띄운 상태라면 기존 방식으로 제어기를 먼저 준비해야 한다.

`../config.yaml`에서 평가 설정을 변경한다. 기본 순서는 **연결 → HOME → 카메라 창 → 5초 카운트다운 → 반복 이동**이다. HOME 관절각은 `motion.home_joints_rad`에 있으며 `motion.home_on_start: false`로 초기 HOME만 끌 수 있다. HOME 후 base 좌표 **(0.35, 0.10, 0.35)m** 중심으로 이동하고, HOME에서의 방향을 유지하면서 **X/Y ±2cm, Z ±1cm**의 축별 목표와 중심을 반복한다. 초기 중심까지의 이동도 포함된다. 최대 목표 속도는 기존 5mm/s에서 **15mm/s**로 높였으며, 최소 구간 시간은 **1초**, 초기 접근 허용 거리는 **20cm**다. 프레임 처리 속도가 느리면 실제 이동은 더 느려진다. 이 값들은 현재 셋업의 저장된 보정값을 기준으로 정한 초기 설정이며 실물 이동 시험은 하지 않았다. 첫 실행 전에 중심, 범위, 절대 workspace와 HOME 경로를 확인한다.

EEF 위치 범위만 검사하며 팔 링크·책상·물체의 충돌을 검사하는 계획기는 아니다. 초기 접근은 반복 범위 바깥에서 시작할 수 있지만 YAML의 절대 workspace와 초기 최대 거리 안이어야 한다. 시작점이 영상 밖에 있어도 반복 목표들이 영상 안에 있으면 접근은 허용한다. 반복 목표 중 하나라도 외부 영상 밖이면 움직이기 전에 실패한다. 카메라는 보정 당시 위치로 유지한다. 카메라를 옮겼다면 다시 보정해야 한다.

HOME은 기존 NUC의 blocking 관절 이동을 사용하므로 평가 반복 경로의 XYZ 범위·속도 설정은 HOME 경로에 적용되지 않는다. HOME 도중에는 카메라 창이 아직 열리지 않으며 Q 키도 처리되지 않는다. Space 재개나 종료 시에는 HOME을 다시 실행하지 않는다.

## 화면과 키

- 외부 영상 노란 십자: `view.tcp_offset_m`으로 지정한 **집게 중심 TCP**. 현재 기본 `[0, 0, 0.150]`m는 아래 로컬 모델의 명목값이며 실측 검증값은 아니다. 화면에 `MODEL TCP (not measured)`로 표시한다.
- 외부 영상 하늘색 작은 십자: DROID가 반환하는 로봇 EEF/플랜지 원점. TCP와 구별하며 `show_robot_origin: false`로 숨길 수 있다.
- 화면 밖 점: 테두리 방향 화살표와 `OUTSIDE`/실제 UV 좌표. 점을 화면 안으로 가짜 보정하지 않는다.
- 카메라 뒤 점: `BEHIND`, UV 없음.
- RGB 축: 외부 영상 TCP의 X/Y/Z 방향. TCP를 끄면 로봇 기준점에 표시한다.
- **Wrist 영상**: 현재 영상의 ArUco/체커 코너를 검출하지 않는다. 저장된 `T_base_board`, 현재 로봇 자세, `T_ee_wrist`, 현재 K만으로 인쇄된 격자 영역의 외곽 네 꼭짓점 B0~B3와 테두리를 예측해 자홍색으로 표시한다. 종이의 흰 여백은 포함하지 않는다. Wrist에는 그리퍼 원점/TCP를 표시하지 않는다. 보드는 보정 당시 위치에 있어야 하며, 옮겼다면 이 예측과 맞지 않는 것이 정상이다.
- 외부 영상의 초록 보드 코너와 자홍 예측 코너는 선택적인 재투영 진단이다. `show_board_reprojection: false`로 끌 수 있다. 이 설정은 wrist의 마커 없는 네 꼭짓점 표시와 별개다.
- **Space**: 일시정지/재개. 정지는 현재 측정 자세 유지 요청이고, 재개 시 다시 카운트다운한다.
- **S**: 표시 화면과 UV/자세 JSON 저장.
- **Q / ESC / Ctrl-C**: 종료와 현재 자세 유지 요청. HOME으로 자동 복귀하지 않는다. 소프트웨어 정지이며 물리 비상정지를 대체하지 않는다.

K는 현재 SDK의 원본 영상 해상도에서 읽고, 십자/문구는 화면 축소 후 표시하므로 2K 영상에서도 작아지지 않는다. 로봇 상태와 영상은 하드웨어 동기화되지 않아 이동 중에는 지연에 따른 오차가 보일 수 있다. 정지 상태의 투영도 함께 확인한다. 낮은 보드 재투영 오차만으로 EEF 절대 위치 정확도가 증명되지는 않는다.

## TCP 기준값의 출처

`/home/rllab2/jwjh/franka/robot_platform/gripper/robotiq_2f85.py`의 `TCP_Z = 0.15`와 `assets/scene/franka_fr3/fr3_robotiq_robot.xml`의 `fr3_gripper_tcp`를 참조했다. 모델은 DROID 장착 플랜지 +Z 150mm를 약 55mm 열린 집게의 패드 중심으로 정의한다. 같은 파일의 폭-높이 표에서는 완전 열림/닫힘에 따라 패드 중심 높이가 약 141.6~154.7mm로 변한다. 따라서 현재 고정 150mm 표시는 모델의 **명목 TCP**이며 모든 개폐 상태의 실제 접촉 중심과 같다고 보장하지 않는다. 다른 사용자의 파일을 import·수정하지 않고 값과 출처만 평가 YAML에 기록했다.

DROID 작성자는 `cartesian_position`을 실제 집게 TCP가 아니라 팔과 그리퍼가 만나는 wrist site로 정의한다고 설명한다: https://github.com/droid-dataset/droid/issues/2 . Robotiq 공식 TCP 표(https://blog.robotiq.com/hubfs/support-files/TCP_20and_20Center_20of_20Mass_20of_20Robotiq_20Products_20V1.1_20210623.pdf)의 수치는 해당 커플링/구성 기준이므로 현재 DROID 장착 구성과 확인 없이 섞지 않는다.

집게 중심은 `p_base = T_base_robot_origin @ [tcp_offset_m, 1]`로 계산한다. **로봇 이동 명령과 기존 수집 데이터의 cartesian_position 정의는 바꾸지 않는다.** 학습 UV도 집게 중심을 사용하려면 전처리에서 같은 로컬 TCP 변환을 적용해야 한다. 평가 로그는 `robot_origin`과 `tcp`, 오프셋 출처/검증 여부를 따로 저장한다. 실제 TCP를 검증한 뒤에만 `tcp_offset_verified: true`로 바꾼다.

`motion.enabled: false`로 설정하면 관측만 하며 로봇 이동/hold 명령을 보내지 않는다. `auto_start: false`면 Space를 눌러 카운트다운을 시작한다. `max_cycles: 0`은 계속 반복, 양수면 해당 횟수 후 정지한다. 보정 직후 원래 calibration 프로그램이 띄우는 평가는 YAML 설정과 관계없이 항상 관측 전용이다.

## 보정값과 출력

`calibration_result: auto`는 현재 Dohyeon `calibration_info.json`의 두 카메라 항목이 참조하는 **같은 성공 결과 파일**을 읽는다. 결과의 serial, 변환, 입력 파일 hash, 현재 적용 변환의 일치 여부를 검사한다. 단순히 가장 최근 세션을 선택하지 않으므로 실패한 결과를 잘못 읽지 않는다.

출력은 `/home/rllab2/dohyeon/Robot_Franka/datasets/calibration/eef_eval_sessions/시각/`이다. `session.json`, 1초 간격 `feedback.jsonl`, S로 저장한 PNG/JSON, 종료 상태 `finished.json`이 생성된다.

```bash
./run.sh check    # 저장된 보정/설정 확인만, 장비 접근 없음
./run.sh offline  # 마지막 저장 사진에 투영, 장비 접근 없음
./run.sh test     # 가짜 runtime/합성 영상으로 테스트, 장비 접근 없음
```

`offline --sample /절대/샘플.json`으로 특정 저장 사진도 검사할 수 있다. 실제 카메라나 로봇을 실행하지 않는다.

`src/settings.py`: 설정/저장 보정 읽기, `projection.py`: UV/화면 표시, `loop_motion.py`: 반복 궤적 상태, `viewer.py`: 실시간 표시와 명령 연결, `main.py`: 실행 진입점, `tests/`: 오프라인 테스트. 기존 공통 카메라/NUC 연결과 속도 제한 궤적은 상위 `cam_cali/src`를 재사용한다.
