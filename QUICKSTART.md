# 장비와 점검 순서

## 연결 구성

ipTIME H8008R-IGMP 기가비트 스위치에 아래 네 장비를 연결합니다. 이 구성은 NUC와 Franka를 별도 케이블로 직결하던 실험 구성과 다릅니다.

| 장치 | 주소 | 역할 |
|---|---|---|
| 워크스테이션 | 192.168.0.101, 172.16.0.1 | 카메라, 보정과 수집 |
| NUC | 192.168.0.103 | 실시간 로봇 제어, Robotiq USB |
| Franka 제어기 C2 | 192.168.0.102 | [Franka Desk](https://192.168.0.102/desk/) |
| GELLO PC | 172.16.0.3 | GELLO 입력과 ROS 2 |

손목 ZED Mini는 `14013996`, 외부 ZED 2i는 `34191046`입니다. `99999999`는 두 번째 외부 카메라의 미사용 값입니다.

## 1. 워크스테이션에서 점검

```bash
cd ~/dohyeon/Robot_Franka
./check_setup.sh
```

이 명령은 Python, ROS 2, ZED SDK, SSH, 구성 파일과 보정 파일 유무를 검사합니다. 모터나 카메라를 열지 않습니다. `MISSING`은 해당 보정 결과가 없다는 뜻입니다. 이 검사는 실제 영상 수신이나 보정 정확도를 보장하지 않습니다.

각 작업 폴더의 실행 스크립트는 전용 환경을 자동으로 불러옵니다. Python을 직접 실행할 때는 프로젝트 최상위에서 `source activate.sh`를 사용합니다.

## 2. 필요한 검사만 선택

아래 명령은 모두 워크스테이션의 프로젝트 최상위에서 실행합니다.

| 명령 | 확인 범위 |
|---|---|
| `ssh -F .local/ssh_config nuc 'cd ~/franka_nuc && ./check_setup.sh'` | NUC 설치 상태 확인 |
| `./gello_cali/run.sh check` | GELLO PC의 드라이버와 설정. 모터 동작 없음 |
| `./cam_cali/run.sh check` | 보드 및 카메라 설정만 검사 |
| `./cam_cali/run.sh detect --once` | 카메라만 열고 보드 검출 결과와 진단 영상 저장. 다른 카메라 프로그램 종료 후 사용 |
| `ssh -F .local/ssh_config nuc '~/franka_nuc/start_server.sh --check-gripper'` | 그리퍼 서버가 꺼져 있을 때 상태만 읽기 |
| `./check_posture.sh` | NUC를 통한 팔·그리퍼 상태 및 관절 한계 검사 |

## 3. 실기 전 확인

- 실기 경험이 있는 담당자와 장착물 전체의 질량·무게중심·관성, 케이블 여유, 비상정지 장치와 이동 경로를 확인합니다. 점검 스크립트는 이 항목들을 검증하지 않습니다.
- `OUTSIDE`, `IN MARGIN`, `stale state`, `communication_constraints_violation`이 있으면 실기를 중단하고 [문제 진단](docs/setup.md)을 확인합니다.
- 카메라 보정은 두 화면에 보드가 검출되면 자동으로 이동할 수 있습니다. 검출만 확인할 때는 위의 `detect --once`를 사용합니다.
- 실제 보정은 장비별로 수행합니다. 다른 로봇의 보정 결과나 테스트용 데이터를 넣지 마세요.
