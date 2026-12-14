# Franka 로봇 실행 작업 공간

```text
/home/rllab2/dohyeon/
├── Skill_Boundary_Detector/  # 학습·전처리 소스: 기존 위치 유지
└── Robot_Franka/
    ├── droid/               # 개인 DROID/ROS2 로봇·카메라·수집 코드
    ├── cam_cali/            # 카메라 보정: config.yaml + run.sh
    │   └── eval/            # 보정값·EEF 투영 확인
    ├── gello_cali/          # GELLO 보정과 추종 검증
    ├── collect_data/        # 데모 수집·화면
    │   └── send/            # HF 업로드
    ├── convert_data/        # HF 데이터 다운로드·replay
    ├── policy_inference/    # pi05 추론·체크포인트
    ├── skillVLA_inference/  # Predictor/VSA 추론·체크포인트
    ├── datasets/            # 기존 수집 데이터·보정 결과
    ├── dependencies/        # 개인 editable 의존성
    ├── envs/                # dohyeon_droid / dohyeon_pi05
    ├── _support/            # 실행 명령·NUC 코드 사본·설치/이동 기록
    ├── .cache/              # 개인 캐시·임시 파일
    └── activate.sh
```

새 터미널에서 환경을 활성화합니다. 이동 전에 열어둔 터미널에서도 다시 실행하세요.

```bash
source /home/rllab2/dohyeon/Robot_Franka/activate.sh
```

각 작업 폴더에서 기존과 같이 `./run.sh`를 실행합니다. 추론의 초기 필터를 사용할 때는 `./run.sh --filter`입니다. 실행하면 HOME/로봇 동작이 포함될 수 있으므로 해당 작업의 안내를 따르세요.

`franka_ros_dohyeon record`, `droid_collect_dohyeon`, `joint_angles_dohyeon` 명령 이름은 그대로입니다. 자세한 사용법은 각 폴더의 `src/README.md`에 있습니다.

`policy_inference/config.yaml`과 `skillVLA_inference/config.yaml`의 LeRobot 소스는 형제 폴더인 `../../Skill_Boundary_Detector/lerobot`을 참조합니다. 학습 소스는 이 이동 작업에서 수정하지 않았습니다.

NUC의 `~/dohyeon/start_server.sh`와 GELLO의 공유 드라이버 위치는 그대로입니다. NUC/GELLO의 파일이나 다른 사용자의 파이프라인은 옮기지 않았습니다. 작업 PC에서는 개인 Conda 환경과 추론 환경의 실행 경로·editable 연결도 새 위치로 옮겼습니다.

이동 전 파일, 환경 바이너리, 경로 변경 목록은 `_support/setup/reorganizations/robot_franka_20261214_152055/`에 보관했습니다. 기존 데이터와 모델 파일은 복사·재인코딩하지 않고 같은 파일시스템 안에서 이동했습니다. 기록 당시의 경로가 담긴 데이터/로그/학습 체크포인트 메타데이터는 보존했으며, 카메라 보정은 과거 세션 경로도 새 위치로 해석합니다.

## Git에 포함하는 파일

코드, 필요한 로봇 기하 모델, 비밀값을 비운 예시 설정을 버전 관리합니다. `.gitignore`는 수집 데이터·영상·학습 가중치·환경·캐시·백업과 별도 관리하는 Fairo/Oculus 원본을 제외합니다. 로컬 파일은 삭제하지 않습니다.

HF 토큰이 있는 `collect_data/send/config.yaml`과 비밀번호가 있는 `droid/droid/misc/parameters.py`는 제외합니다. 새로 checkout한 환경에서는 해당 `.example.yaml` / `parameters.example.py`를 실제 파일 이름으로 복사해 설정하세요. 추론 폴더에서도 기존에 제외하던 개인 `config.yaml` 대신 `config.example.yaml`을 제공합니다. 기존 로컬 설정은 그대로 유지합니다.
