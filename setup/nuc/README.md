# NUC 서버 소스

이 폴더의 `start_server.sh`와 `control/`은 NUC의 `~/dohyeon/`에 대응합니다. 워크스테이션에서 이 서버를 실행하지 마세요. 새 NUC에는 실시간 커널, DROID, 빌드한 Polymetis, libfranka와 Robotiq 직렬 장치 설정이 별도로 필요합니다.

## 파일 역할

| 파일 | 역할 |
|---|---|
| `start_server.sh` | 포그라운드 터미널 확인, 그리퍼 준비 검사, ZeroRPC 진입점 |
| `control/run_server.py` | 서버 구성과 종료 처리 |
| `control/controller_owner.py`, `controller_session.py` | 세션 소유권, 하위 프로세스 감시와 종료 |
| `control/controller_env.sh` | 두 런처가 공유하는 Conda 환경과 Git 저장소 확인 |
| `control/launch_robot.sh`, `launch_gripper.sh` | 서버 내부 실행용. 개별 실행 금지 |
| `control/gain_defaults.py`, `franka_adapter.py` | 제어기 초기화와 로봇 API |
| `control/gripper_startup.py` | USB 장치 식별, 동작 상태 확인, 현장 승인 후 초기화 |
| `control/preflight.py`, `sample.cpp` | 상태 조회와 관절 범위 검사 |
| `control/tests/` | 모의 테스트 및 환경별 진단 |

## 이 설치에서 확인한 버전

- DROID 커밋 `33ae6a67274f36d2e29525b86f23a56616ef43a7`
- Fairo 커밋 `0a01a7fa7a7c65b2f9a3aebf5e79040940daf9d2`
- libfranka 0.14.2, 커밋 `c1b576133b16698e7630cd804a7ecca7fd518277`
- Python 3.8 환경 `polymetis-local`. 세션 감시에는 NUC의 시스템 Python이 필요합니다.
- `patches/fairo.patch`는 Fairo의 추적된 Polymetis 파일 7개에 적용된 차이입니다. 서브모듈, 바이너리, 환경과 장비별 비공개 설정은 포함하지 않습니다. 기존 설치에 중복 적용하지 마세요. 새 장비에서 적용 전 로봇 IP와 장치 설정을 검토하고 C++ 코드를 다시 빌드해야 합니다.

## 오프라인 검증

NUC에서 실제 장비를 열지 않는 단위 테스트만 실행합니다.

```bash
cd ~/dohyeon/control
~/miniconda3/envs/polymetis-local/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

상태 조회용 `control/sample`은 로컬 빌드 산출물입니다. 기존 NUC의 libfranka 빌드에서 다시 만들려면 서버가 종료된 상태에서 아래 명령을 사용합니다. 이 명령은 파일만 컴파일합니다.

```bash
cd ~/dohyeon/control
lib="$HOME/droid/droid/fairo/polymetis/polymetis/src/clients/franka_panda_client/third_party/libfranka"
g++ -std=c++17 -I"$lib/include" -I"$lib/common/include" sample.cpp -L"$lib/build" -lfranka -o sample
```

## 운영 시 확인할 항목

- 현재 사용자 경로는 `/home/droid`입니다. 새 장비의 경로, SSH 별칭, 터미널 sudo 인증, USB 장치 식별자와 네트워크 주소를 확인하세요.
- 서버는 NUC 터미널에서만 직접 시작하고 종료합니다. 워크스테이션의 Ctrl+C만으로는 NUC 서버가 종료되지 않습니다.
- 제어기 오류 시 마지막 `~/dohyeon/control/logs/controllers-*.log`에서 최초 오류와 발생 시각을 확인하세요. 재실행 전 원인을 해결하세요.
- 실기 구동이나 종료를 자동화하는 배포 스크립트는 포함하지 않습니다.
