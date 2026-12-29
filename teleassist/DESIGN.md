# teleassist 설계 (2026-12-15)

논의로 정한 설계안입니다. 손 기준 이동·회전·gripper를 내는 모방 학습까지 구현했습니다(RL은 코드에 있고 꺼 둠). 사용법은 [franka_realworld/README.md](franka_realworld/README.md), 현재 상태와 다음 할 일은 [HANDOFF.md](franka_realworld/HANDOFF.md)에 있습니다.
표기: **[확정]** 정한 것 / **[제안]** 시작값, 실험으로 조정 / **[미정]** 아직 안 정함

2026-12-14 실기 학습 후 입출력을 다시 정했고, 2026-12-15 시뮬레이션([sim/](sim/README.md)) 비교로 학습 방식을 정해 로봇 코드에 반영했습니다. 아직 실기에서 확인하지 않았습니다. 이전 실험 수치는 [EXPERIMENTS.md](franka_realworld/EXPERIMENTS.md)에 있습니다.

### 2026-12-27 결정 요약 (2026-12-28 수정, sim과 로봇 코드 모두 반영, 실기 미확인)

- [확정] 실기 모델은 Live Imitation과 되도록 같게 한다(2026-12-30): RGB 128×128, GroupNorm ResNet-34를 처음부터 학습, diffusion head, 5 step 예측 후 4 step 실행, 배치 960, 학습률 3e-4. GPU는 한 장(5090). residual 구조, 정답, 상태 입력은 우리 방식을 유지한다.
- [확정] 입력은 vision + state history 8 step + actual action(human + residual) history 8 step. 실기는 512 + 145 = 657개, sim은 128 + 145 = 273개로 vision만 다르다. 실기 joint 모드는 state history 없이 현재 상태만 넣는다(72개). 입력은 적용된 탐색 노이즈까지 포함하며 모방 정답에서는 노이즈를 뺀다.
- [확정] 학습은 비동기(Live Imitation, arXiv 2612.16126 방식): 실기 learner는 초당 최대 8번 학습해 매번 배포하고, policy는 예측할 때마다 최신 가중치를 쓴다.
  논문과 달리 성공 라벨이나 사람이 조종한 구간의 구분 없이 모든 step을 바로 학습한다.
- [확정] 로봇 코드에서 RL(critic, SAC, 보상)을 제거했다. 모방만 남긴다. RL 비교는 sim에서만 한다.
- 아래 2026-12-15 요약과 다른 부분은 이 요약이 우선한다.

### 2026-12-15 결정 요약

- [확정] 출력 7개: 손 기준 이동 3(≤5 mm/step, 길이 기준), 손 기준 회전 3(≤2°/step, 집게 패드 중심 = 플랜지 +Z 0.15 m 기준), gripper 1.
- [확정] 누적 한도 없음. 대신 policy가 손을 작업 공간 밖으로, 관절 한계 밖으로, 도달 못 하는 자세로 데려가지 못한다. 사람은 제한하지 않는다.
- [확정] 학습은 **모방만**: 이동·회전 정답 = 그 step의 residual(탐색 노이즈 제외) + 5~7 step 뒤 사람 동작의 평균, gripper는 3 step 뒤 상태. 사람의 수정은 timedelay(로봇 지연 + 사람 반응)만큼 늦게 나오므로 그 원인이 된 residual에 돌려준다. 값은 `./run.sh delay`로 잰다. 선택 사항으로 처음 1000 step만 그 순간의 동작을 배울 수 있다(`present_first`). 사람이 policy의 gripper 변경을 2초 안에 되돌리면 그 구간 정답을 되돌린 값으로 바꾼다.
  시뮬레이션(컵 하나당 조종 시간): 학습 전 10.5초, 모방만 5.4초, 모방 + RL 5.6초, RL만 52초. RL의 이득은 확인되지 않아 `learning.rl: false`로 둔다.
- [확정] 사람 신호는 입력에 넣지 않는다. 입력은 실제로 일어난 움직임(사람 + policy)만. 나중에 VLA·Agent 아래에 붙일 때 그쪽에는 사람 신호가 없다.
- [확정] 방아쇠: 끝까지 당길 때마다 gripper를 반대로. 0.5(절반 열림)는 쓰지 않는다. 규칙은 [franka_realworld/README.md](franka_realworld/README.md).
- 아래 3~6절은 2026-12-14까지의 기록이며, 위와 다른 부분은 위가 우선한다.

## 1. 목표

- [확정] teleop 중 항상 켜져 있는 residual policy. 실행 액션 = 사람 액션 + 작은 residual.
- [확정] 시뮬레이터 없이 실제 로봇에서 teleop하면서 온라인으로 학습한다.
- [확정] 목적은 조종 보조다. 데이터 품질 향상이 주목적인 DI와 다르다.
- [확정] 최종 목표는 task가 정해지지 않은 play data로 학습해, 잡기 같은 공통 low-level skill을 익힌 task-agnostic controller를 만드는 것. 이후 VLA나 Agent policy에 붙인다.
- 이상적인 모습: 사람이 팔을 물체 근처로 가져가면 residual이 알아서 잡고 든다. 의도와 다르면 사람이 살짝 신호를 주고, residual이 거기에 맞춘다.
- [확정] 주도권 스케줄, 모드 전환, 지시 대기 상태는 두지 않는다. residual 최대 크기는 작게 고정하고 큰 움직임은 사람만 만든다.

## 2. 기준 연구

- 베이스라인: Robotic Data Inoculation (DI), arXiv 2610.39054, https://data-inoculation.github.io/
  - SpaceMouse, Franka, 10 Hz, EE delta. residual은 0.5초마다 예측해 5 step 유지, gripper에는 없음.
  - 고정 ResNet-18, SAC 계열 off-policy RL, sparse reward(목표 도달 전 -1), γ=0.97.
  - TD target의 다음 사람 액션은 사람을 모방한 BC 모델 π_β에서 뽑는다.
  - 공개 코드는 찾지 못했다.
- Residual Copilot, arXiv 2603.17016: GELLO + residual, 단 시뮬레이터에서 PPO로 학습.
- play data 기반 보조의 선행 연구는 아직 찾아보지 않았다. [미정]

## 3. 제어

```
ã_t = a^h_t + Δ_t
```

- [확정] 시작은 GELLO + Franka, 나중에 YAM-YAM leader arm.
- [확정] 사람 조종은 GELLO의 joint 방식을 유지한다. EE delta로 바꾸지 않는다.
- [제안] residual은 EE 공간에서 예측하고 Jacobian으로 joint에 누적한다.

```
p     ← p + Δx             (residual의 합, EE 거리)
b     ← b + J⁺ (p − J·b)   (현재 자세에서 p가 되도록 매 step 다시 맞춤)
q_cmd = q_gello + b
a^h   = J · Δq_gello      (보상·critic에 쓰는 사람 액션)
```

- [확정] GELLO 명령은 기존처럼 절대 joint position으로 보낸다. b는 중간 노드가 기억해 매번 더한다.
- [확정] 누적은 관절값이 아니라 EE 거리 p로 한다. 관절값으로 쌓으면 팔 자세가 바뀔 때마다 조금씩 어긋나, 노이즈만으로 73초에 24 mm 밀렸다(2026-12-14). p를 줄이는 것이 아니라 residual의 합과 실제 보정을 같게 유지하는 것이다.
- [확정] p의 상한 50 mm. 관절별 상한은 0.2 rad.
- [확정] b는 actor와 critic의 입력에 넣지 않는다.
- [확정] residual의 한도는 지금은 학습 내내 고정한다. 최종 버전에서 점점 올리는 것은 나중에 정한다.
- [확정] 추종 중에는 b를 자동으로 줄이지 않는다. 너무 어긋나면 에피소드를 끝내고 HOME에서 b = 0으로 다시 시작한다.
- [확정] residual 최대 5 mm/step으로 시작. 정지 상태에서는 마찰 때문에 3 mm가 0.5 mm만 움직였다(2026-12-14 probe).
- [제안] gripper는 open/hold/close로 예측하고 사람 입력이 우선.
  현재 GELLO gripper 값은 0 / 0.5(절반 열림) / 1의 절대 위치라서, 값이 바뀐 순간만 사람 개입으로 본다.
- [제안] residual은 기존 관측 주기와 같은 15 Hz로 매 step 예측한다. 탐색 노이즈(2026-12-29부터 기본 꺼짐)만 3–8 step 같은 방향을 유지하고, 원점 근처에서만 움직여 b가 쌓이지 않게 한다.

## 4. 보상 (1단계)

```
r_t     = −c_{t+1} − β · p_t
c_{t+1} = 1[ ‖a^h_{t+1}‖ > ε ]          (gripper 입력이 바뀌어도 1)
p_t     = (‖Δ_t‖ / Δmax) · max(0, −cos(Δ_t, ā^h_t))
ā^h_t   = mean(a^h_{t+1} .. a^h_{t+k})   (‖ā^h_t‖ < ε 이면 p_t = 0)
```

- c: 사람이 조종한 시간. 사람이 가만히 있으면 로봇이 잘하고 있다는 뜻으로 본다.
- p: residual이 직후의 사람 움직임과 반대 방향이었을 때의 벌점.
- [제안] k=3–5, β=0.5–1, γ=0.97–0.99. ε은 GELLO의 손떨림을 측정해서 정한다.
- [제안] cos은 위치 3축으로 먼저 계산한다. p_t는 미래 k step이 필요하므로 버퍼에 k step 늦게 넣는다.
- [제안] gripper 벌점은 k step 안에 사람이 되돌렸을 때 준다.
- [제안] 떨림이 있으면 −λ_s‖Δ_t − Δ_{t−1}‖²를 추가한다.
- teleop이 아닌 시간은 데이터에서 뺀다.

## 5. 입출력

- [확정] 영상은 손목 카메라 한 대만 쓴다.
- [확정] 첫 버전은 왼쪽 흑백 이미지를 3채널로 복사해 고정 ResNet-18에 넣는다.
- 지금은 왼쪽 컬러 JPEG를 step마다 저장한다. [제안] depth가 필요해지면 ZED 좌우 원본(SVO)으로 바꾼다.
- [제안] 컬러로 받아 actor 입력 직전에 흑백으로 바꾼다. 전체 화면을 비율대로 224×224에 맞추고 남는 곳은 검게 채운다.
- 잡기 전 정렬이 안 되면 ResNet의 평균내기 전 7×7 특징맵을 먼저 써보고, 그래도 안 되면 depth로 넘어간다.

| | 입력 | 출력 |
|---|---|---|
| Actor | 영상 특징 512, 최근 5 step의 proprio와 실행 액션, 현재 EE 자세 (현재 사람 액션은 선택, ablation) | 위치 3 + gripper 1 (이후 회전 3 추가) |
| Critic | obs, 액션 히스토리, a^h와 Δ를 **따로** | Q |

critic에 합친 액션만 넣지 않는 이유는 벌점 p가 Δ 자체에 달려 있기 때문이다.

## 6. 학습

- 구현한 값은 [training.py](franka_realworld/src/training.py), [learner.py](franka_realworld/src/learner.py), [reward.py](franka_realworld/src/reward.py) 위쪽 상수에 있다.
  γ=0.97, k=5, β=0.5, ε=1.5 mm, batch 256, step당 업데이트 4회, 데이터 1000 step부터 시작하고 첫 1000회는 critic만 학습.
- FlashSAC에서 가져온 것: 구간 분포형 critic 2개, 가중치 정규화, 낮은 target entropy, actor는 2번에 1번 갱신.
  다르게 한 것: BatchNorm 대신 LayerNorm(로봇에서 한 장씩 계산하고 데이터 분포가 계속 바뀌므로), 탐색은 actor의 표준편차 대신 원점 근처 노이즈(b가 쌓이지 않게).
- actor 출력은 축마다 최대 5/√3 = 2.9 mm로, 세 축을 합쳐도 5 mm를 넘지 않는다.
- [제안] FlashSAC(arXiv 2604.04539, github.com/Holiday-Robot/FlashSAC)로 시작하고, 안 되면 critic 10개 SAC.
  실제 로봇 온라인 학습에서는 검증된 적이 없다.
- [제안] 최소 버퍼 500–1000, UTD 1 이상, batch 256–512, 낮은 target entropy, 고정 lr.
- [제안] 출력층은 0으로 초기화해 처음에는 residual이 없게 한다.
- [제안] TD target의 다음 사람 액션은 기록된 값, residual은 현재 policy에서 새로 샘플링. π_β 방식은 ablation.
- [제안] 사람 액션, residual, 실행 액션을 따로 저장한다.
- [제안] actor와 learner를 비동기로 돌린다.
- 학습 방식은 [sim/](sim/README.md)의 가상 사람으로 비교한다.

## 7. 단계와 평가

1. 조종 시간 + alignment 벌점
2. gripper 이벤트 기준의 skill 완료 시간 추가 (빠른 동작용)
3. 사람 의도가 바뀌는 지점을 skill 경계로 사용

평가 [제안]: 물체 5개 옮기기 같은 고정 작업에서 조종 시간, 전체 시간, NASA-TLX.

## 8. 미정

- play data에서 skill 경계와 time reward를 정의하는 법. alignment 벌점이 튀는 지점은 학습이 진행되면 사라지고 policy가 악용할 수도 있다. 대안은 사람 명령 변화 + gripper 이벤트.
- 흑백 이후 depth로 바꿀지.
- VLA·Agent에 붙일 때 입력 분포가 사람과 다른 문제.
- play data 기반 보조의 참신성.
