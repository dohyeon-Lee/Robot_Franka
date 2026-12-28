# 컵 옮기기 시뮬레이션

로봇에 올리기 전에 학습 구조를 비교하는 가상 작업입니다. 컵을 집어 접시 위에 놓으면 새 컵과 접시가 나타납니다.
사람 역할은 프로그램이 합니다. 물리 엔진은 없고, 손의 이동·지연·잡기 성공 조건만 계산합니다.

## 실행

```bash
train/run.sh                              # train/config.yaml의 모든 설정 × 시드를 학습
train/run.sh --variant imitation_delta    # config.yaml의 variants 중 하나만 학습
eval/run.sh                               # 저장된 policy를 평가하고 표·그래프·영상 만들기
eval/run.sh --variant imitation_delta     # train/checkpoints/의 폴더 중 하나만 평가
```

학습은 실시간이라 20분 분량이면 실제로 20분 걸립니다(시드는 동시에 돎).
학습은 `train/checkpoints/<설정>/`에 체크포인트를 남기고, 평가는 그곳의 모든 설정을 읽어 `eval/outputs/<설정>/`에 결과를 씁니다.
설정 이름은 `imitation_delta`(모방만), `imitation_delta_chunk`(모방 + action chunk), `imitation_delta_chunk_1step`(거기서 입력을 1 step으로), 끝에 `_avg3`이 붙은 것(정답을 3 step 평균으로), `imitation_rl`(모방 + RL), `rl`(RL만)입니다. 다시 학습하면 그 설정의 체크포인트를 덮어씁니다.
`cpu_refactor` Slurm 할당이 있으면 자동으로 그 안에서 실행합니다. GPU는 쓰지 않습니다.

| 위치 | 내용 |
|---|---|
| `train/config.yaml` | 학습 길이, 시드, 학습할 설정 |
| `train/src/` | `world.py` 컵·접시·로봇·사람 / `observation.py` policy 입력 / `agent.py` actor·critic·학습 식 / `learn.py` 보상·기억, 조종 루프와 learner |
| `train/checkpoints/<설정>/seed<n>.pt` | 체크포인트 (학습이 만듦, git 제외) |
| `eval/config.yaml` | 평가 길이, 영상 길이 |
| `eval/src/` | `evaluate.py` 저장된 policy 하나 평가 / `draw.py` 표와 그림 |
| `eval/outputs/<설정>/` | 평가 결과 (평가가 만듦) |

**시드:** 같은 설정을 무작위(초기 가중치, 탐색 노이즈, 컵 순서)만 바꿔 따로 학습한 것입니다. 한 번의 결과가 운인지 보려고 여러 번 돌립니다.

**체크포인트:** 시드마다 `.pt` 하나에 학습 중 `save_every`마다 저장한 actor와 그때 사람의 신뢰가 모두 들어 있습니다(첫 번째는 학습 전).

## 평가 결과 (`eval/outputs/`)

| 파일 | 내용 |
|---|---|
| `<설정>/summary.md` | 학습 전과 후의 성적(시드 평균과 시드별), 그리고 VLA처럼 동작하는 상위 명령으로 한 평가 |
| `<설정>/curves.png` | 학습하면서 성적이 변하는 모습 (굵은 선: 평균, 얇은 선: 시드별) |
| `<설정>/while_training/00min.gif` … | 첫 시드가 학습 0, 5, 10 … 분일 때의 움직임, 하나씩 따로. 위에서 본 모습과 3차원 |
| `<설정>/with_vla/20min/` … | 학습 5, 20분(`vla_at_min`) policy를 VLA처럼 동작하는 상위 명령으로: `scores.png`(컵당 시간), `every05.gif` …, `no_vla.gif`(상위 명령 없이 residual만) |
| `<설정>/results.json` | 저장된 policy마다의 성적 |
| `comparison.md`, `comparison.png` | 설정이 둘 이상일 때만, 설정끼리 비교 |

## 현재 Sim policy 구조

- 입력 273개, 세 가지
  - vision: 카메라 대신 쓰는 특징 128
  - state history: 현재 측정 손 자세 9 + 최근 8 step × (현재 손 기준 상대 자세 9 + 그리퍼 열린 정도 1)
  - actual action history: 최근 8 step × (**human + residual 이동 3 + 회전 3** + 그리퍼 명령 1). 손 좌표, residual 한도(5 mm, 2도)로 나눈 값. 적용된 탐색 노이즈 포함
- `history: 8`은 실기와 같습니다. `history: 1`이면(2026-12-27까지의 실기 방식) 현재 손 자세 9 + 그리퍼 열린 정도 1 + 직전 action 7만 넣습니다(vision 포함 145개).
- 2026-12-27 전에는 action 대신 목표 손 자세(GELLO + 누적 residual)의 history를 넣었습니다(297개). `eval/outputs/imitation`, `imitation_clean`은 그때의 결과이고, 그 체크포인트는 지금 코드로 평가할 수 없습니다.
- 출력: 손 좌표 이동 3 + 회전 3 (step당 5 mm, 2도까지) + 그리퍼 1
- `chunk: true`면 실기와 같은 코드(`franka_realworld/src/action_chunk.py`)로 5 step을 예측하고 3 step마다(5 Hz) 재계획합니다. 겹치는 2 step은 섞습니다. **사람과 residual 적용은 그대로 매 step(15 Hz)** 입니다. 모방 정답은 다음 5 step 각각에 대해, 그 step부터 `average` step의 평균입니다. 실기는 `average: 3`입니다. `average: 1`(각 step 그대로)은 2026-12-27까지의 실기 방식인데, 직전 동작을 이어가기만 해도 맞아서 컵 앞에서 멈추지 못했습니다(`imitation_delta_chunk`, `..._1step` 결과).
- 모방(chunk가 없을 때): 다음 3 step 실제 움직임 평균(노이즈 제외), 그리퍼는 3 step 뒤 상태. 사람이 2초 안에 되돌린 그리퍼 변경은 고쳐서 모방
- RL (켜면 모방 위에 더함): SAC, r = −(사람이 움직였거나 트리거를 당김) − 0.5 · (사람이 residual을 되돌린 정도), γ 0.97

## 학습 순서 (비동기, Live Imitation 방식)

프로세스 두 개가 서로 기다리지 않고 동시에 돕니다.

- **조종 루프**: 실시간 15 Hz. 매 step 가장 새 가중치를 가져와 움직이고(에피소드 도중에도 바뀜), 그 step을 learner로 보냅니다.
- **learner**: 처음 1000 step(약 70초)이 모이면 시작해 쉬지 않고 학습합니다. 5번 업데이트할 때마다 가중치를 배포하고 새 step을 받습니다.
- step당 업데이트 횟수는 정해져 있지 않고 컴퓨터 속도에 달려 있습니다. 그래서 같은 시드도 결과가 조금씩 다릅니다.
- 학습 로그의 `weights … ms old`는 조종에 쓴 가중치가 배포된 지 얼마나 됐는지, `late steps`는 15 Hz를 못 지킨 step의 비율입니다. `late steps`가 크면 CPU가 부족한 것입니다.

실제 로봇 코드(`../franka_realworld/`)도 같은 방식입니다. 거기서는 추종을 멈춘 동안 학습을 쉽니다.

논문과 다른 점: 논문은 성공한 에피소드가 끝나야, 그중 사람이 조종한 step만 학습합니다. 여기서는 구분 없이 모든 step을 바로 학습합니다.
논문은 action chunk를 쓰지만 여기서는 `chunk: true`일 때만 씁니다.

## 사람과 평가

사람은 하나입니다. policy가 잘하는 만큼 손을 줄입니다.

- policy가 이미 하고 있는 움직임은 하지 않고, 모자라거나 잘못된 만큼만 조종합니다.
- 움직임이 필요했던 최근 30초 중 policy가 이미 맞게 움직인 비율이 **신뢰**입니다.
- 신뢰가 50% 이하면 바로 돕습니다. 50%를 넘어야 기다리기 시작하고, 100%면 2초까지 기다립니다.
- 정해진 일정은 없습니다. policy가 나빠지면 신뢰가 떨어져 다시 바로 조종합니다.

평가는 저장된 policy마다, 그 policy를 저장할 때의 신뢰를 가진 사람과 함께 노이즈 없이 2분 동안 같은 컵 위치로 합니다.
주된 성적은 **컵 하나를 옮기는 데 사람이 조종한 시간**입니다. 이 값이 줄면서 분당 컵 수가 유지되면 성공입니다.

**VLA처럼 동작하는 상위 명령으로 한 평가**(`eval/config.yaml`의 `vla_every`): 사람 대신 n step마다 한 번,
그 순간의 정답 움직임(목표 쪽으로 가는 한 step)과 맞는 그리퍼를 줍니다. residual이 무엇을 했는지는 보지 않고, 나머지 step은 아무것도 주지 않습니다.
학습한 policy만(`vla_at_min`분 시점) 평가하고(학습 전에는 residual이 0이라 상위 명령이 n step에 한 step만 움직여 비교가 안 됨), 상위 명령이 아예 없는 경우(residual만)도 같이 봅니다. 성적은 컵 하나당 걸린 시간입니다.

