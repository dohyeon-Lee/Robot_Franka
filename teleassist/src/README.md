# teleassist

GELLO teleop 중간에서 `q_cmd = q_gello + b`를 로봇에 보냅니다. 설계는 [DESIGN.md](../DESIGN.md)에 있습니다.

현재는 1단계입니다. residual policy가 아직 없어 `b = 0`이고, 기존 teleop과 같은 명령이 나갑니다.

## 실행

NUC에서 `~/dohyeon/start_server.sh`를 켜고, 다른 수집·추론은 종료합니다. **시작하면 로봇이 HOME으로 이동합니다.**

```bash
cd /home/rllab2/dohyeon/Robot_Franka/teleassist
./run.sh test     # 로봇 없이 검사
./run.sh          # UI 열기 → HOME → record 버튼으로 시작/정지. 종료는 UI 버튼 또는 Ctrl+C
./run.sh probe    # 위와 같고, 추종 중 residual을 자동으로 보내 반응을 측정
./run.sh report   # 최근 세션의 측정 결과를 다시 계산
```

정상 종료하면 측정 결과가 화면에 나오고 `teleassist/reports/<세션>.txt`에 저장됩니다. 이 폴더는 git에 포함되므로 push하면 다른 곳에서도 볼 수 있습니다. 원본 기록(`datasets/`)은 포함되지 않습니다.

### residual 반응 측정 (`./run.sh probe`)

record로 추종을 시작한 뒤 **78초 동안 GELLO를 가만히 들고 있으면** 됩니다. 처음 10초는 손떨림을 재고, 이후 로봇이 앞뒤·좌우·위아래로 1, 3, 5 mm씩 1회와 5회 연속으로 움직였다가 돌아옵니다. 시작 위치에서 최대 25 mm 벗어나며, 첫 이동은 앞·왼쪽·위 방향입니다. 언제든 record로 멈출 수 있습니다.

리포트에는 보낸 거리와 실제로 움직인 거리가 나옵니다. 손이 움직인 만큼은 빼고 계산하며, 손이 2 mm 넘게 움직인 동작은 제외합니다. 원본 신호도 `reports/<세션>.jsonl.gz`로 저장됩니다.

### 일반 측정

추종 ON 상태에서 GELLO를 10초쯤 가만히 들고 있다가, 평소처럼 1분 정도 움직이면 됩니다.

화면에는 손목·외부 카메라, 관절별 GELLO와 로봇의 차이, 현재 상태가 나옵니다. Esc로 전체 화면을 해제합니다.

| 상태 | record 버튼 |
|---|---|
| 시작 대기, 모든 관절이 초록(0.2 rad 이내) | 추종 시작 |
| 시작 대기, 빨간 관절 있음 | 시작하지 않음. GELLO를 맞춘 뒤 다시 누름 |
| 추종 중 | 추종 정지 → `b` 초기화 → HOME 복귀 |
| HOME 이동 중 | 무시 |

`collect_data`의 흐름에서 녹화와 저장만 뺀 것이며, success/failed 버튼은 쓰지 않습니다.

## 구조

| 파일 | 역할 |
|---|---|
| `launch.py` | 기존 HOME·GELLO·Franka 실행 흐름에 assist 노드를 끼워 실행 |
| `teleop_flow.py` | record 버튼, 자세 확인, HOME 복귀. 수집기의 `EpisodeFlow`를 재사용 |
| `ui.py` | 카메라와 상태 화면. 종료 요청 외에는 표시만 함 |
| `assist_node.py` | GELLO 명령 전달, 고정 주기 residual 적용, 기록 |
| `paths.py` | 폴더 위치, 기존 모듈 import 경로 |
| `residual.py` | EE 이동량 → `b` 누적, 크기와 관절 한계 제한 |
| `kinematics.py` | Franka FK와 Jacobian |
| `probe.py` | residual 반응 실험의 순서와 발행 |
| `report.py` | 수신 주기, 손떨림, 지연, 추종 오차 계산 |

각 프로세스의 로그는 세션 폴더의 `assist_node.log`, `teleop_flow.log`, `ui.log`에 남습니다.
assist 노드가 멈추면 로봇은 마지막 목표에서 정지하고 실행기가 종료 절차를 시작합니다.

## residual 입력

`/teleassist/residual`에 로봇 base 기준 `[dx, dy, dz]`(m)를 보냅니다. 한 메시지는 한 번만 적용합니다.
추종이 꺼져 있거나 로봇 상태가 0.5초 넘게 오래되면 적용하지 않습니다.

## 기록

`datasets/teleassist/<날짜>/signals.jsonl`에 한 줄에 하나씩 저장합니다. 시각 `t`는 작업 PC의 수신 시각입니다.

| `kind` | 내용 |
|---|---|
| `command` | 사람 명령 `human`, 로봇으로 보낸 명령 `command` |
| `applied` | 시작 ramp까지 거쳐 실제 실행된 `action` |
| `state` | 측정 관절각 `joints`, EE 자세 `ee_pose` |
| `step` | 사람의 EE 이동량 `human_motion`, residual 요청값과 적용값, `b` |

영상은 아직 저장하지 않습니다.
