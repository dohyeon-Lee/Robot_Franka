# Sim 인수인계 — 직전 동작이 policy 입력에서 빠져 있음

> **해결됨 (2026-12-27).** Sim은 이제 목표 자세 대신 매 step의 `total`과 그리퍼 명령을 넣는다. 사용자가 원한 입력은 vision, state **history**, actual action **history**이므로 3절처럼 직전 한 step만 남기지 않고 둘 다 최근 8 step을 유지했다(입력 273개). 아래는 수정 전 코드에 대한 기록이다. 실기도 2026-12-28에 같은 8 step 입력으로 바꿨으므로, 아래의 `current_state`와 state17은 이제 없다.

2026-12-27 · 다른 컴퓨터에서 Teleassist 시뮬레이션 작업을 이어갈 AI 에이전트용

**사용자가 원하는 입력은 현재 영상 특징, 현재 측정 상태, 직전에 완료된 한 스텝의 합산 동작이다.** 현재 Sim은 합산 동작을 계산하지만 actor에는 측정 자세와 목표 자세의 8스텝 이력을 전달한다. 이 문서는 차이를 기록한 것이며 Sim 코드는 아직 변경하지 않았다. 경로는 이 파일이 있는 `teleassist/sim/` 기준이다.

## 1. 사용자가 말한 actual action

사용자의 표현은 `human delta action + residual action = input action`이다. 여기서 actual action은 사람과 policy가 함께 만든 **한 스텝의 최종 목표 자세 변화량**이다. 측정된 팔의 물리적 이동량은 추종 지연 때문에 이 값과 다를 수 있다.

[world.py의 World.step](train/src/world.py#L170)은 사람의 이동과 residual을 적용하기 전후의 목표 자세를 비교해 `result["total"]`을 만든다. 좌표 변환, 회전 합성, 작업 공간 제한이 반영되므로 `human + residual`을 원소별로 다시 더하면 달라질 수 있다. 이 값을 그대로 사용한다.

| 한 스텝의 값 | 의미 | 의도한 입력에서의 역할 |
|---|---|---|
| `world.target()` | 현재 GELLO 자세와 누적 residual을 합성한 목표 자세 | 전후 변화량을 구하는 기준 |
| `result["total"]` | 직전 목표 손 좌표계에서 표현한 이동 3개와 회전 벡터 3개 | 적용된 탐색 노이즈까지 포함해 입력 |
| `result["closed"]` | 사람과 policy의 판단을 반영한 그리퍼 명령 | Sim에서는 이미 열기 −1, 닫기 +1 |
| `world.opening` | 현재 측정된 그리퍼 열림 | 현재 상태에 별도로 포함 |

예를 들어 같은 축에서 사람이 +3 mm, residual이 −1 mm 움직이고 제한이 개입하지 않았다면, 다음 추론에 필요한 직전 이동은 +2 mm다. 목표 위치가 400 mm에서 402 mm가 됐다면 402 mm는 목표 위치이고 +2 mm가 입력할 변화량이다.

## 2. 현재 코드에서 혼동하기 쉬운 부분

1. [조종 루프](train/src/learn.py#L197)는 `decide(actor, observation)`을 호출한 뒤 `world.step(residual + wiggle, gripper)`을 실행한다. 이후 `observer.add(world)`와 `observer.vector(world)`로 다음 관측을 만든다. 이때 `result`를 Observer에 넘기지 않는다.
2. [Observer.add / vector](train/src/observation.py#L42)는 현재 측정 손 기준으로 표현한 측정·목표 자세 이력을 입력한다. 연속된 목표 자세의 차이에서 명령을 간접 추론할 수 있지만, 직전 `total` 6개를 명시적으로 주지 않는다.
3. [학습 버퍼의 add](train/src/learn.py#L68)는 `total`을 모방 정답인 `wanted` 계산에 쓴다. 이름이 비슷한 `self.action`에는 residual과 그리퍼 명령이 들어간다. 둘 다 actor의 관측 벡터와 구별해야 한다.
4. [학습 배치 구성](train/src/learn.py#L104)은 관측 이후 **미래 3스텝**에서 노이즈를 뺀 동작의 평균과 세 번째 그리퍼 명령을 정답으로 쓴다. [평가 루프](eval/src/evaluate.py#L33)도 같은 Observer를 사용한다.

## 3. 원하는 시간 정렬과 차원

`t`는 방금 한 번의 `world.step`이 끝난 시점이다. 다음은 구현 의도를 보여주는 의사 코드다.

```python
# t-1 → t에서 확정된 명령. 현재 정책이 아직 예측하지 않은 미래 값은 사용하지 않는다.
last_action = np.r_[result["total"] / MAX_STEP, result["closed"]]
state = np.r_[current_position_normalized, current_rotation_6d, world.opening]
actor_input = np.r_[world.feature(), state, last_action]
# 이 입력으로 t → t+1의 residual을 결정한다.
```

실기와 같은 방식으로 동작 6개를 `MAX_STEP`으로 정규화한다. 사람 조작이 포함돼 1을 넘을 수 있다. **입력에는 적용된 노이즈를 남기고, 모방 정답에서만 뺀다.** 초기화 직후에는 이동·회전을 0으로 채우고 현재 그리퍼 명령을 쓴다. 직전 에피소드의 마지막 동작을 넘기지 않는다.

| 구성 | 현재 Sim | 의도한 Sim | 실기 state17 버전 |
|---|---:|---:|---:|
| 영상 특징 | 128 | 128 | 512 |
| 현재 손 자세 | 9 | 9 | 9 |
| 현재 측정 그리퍼 열림 | 측정 이력에 포함 | 1 | 1 |
| 측정·목표 이력 | 160 | 0 | 0 |
| 직전 합산 동작과 그리퍼 명령 | 0 | 7 | 7 |
| **actor 입력 합계** | **297** | **145** | **529** |

실기 참고 구현은 [current_state](../franka_realworld/src/observation.py#L46)와 [PolicyNode.on_observation](../franka_realworld/src/policy_node.py#L56)이다. 실기는 그리퍼 명령을 0/1에서 −1/+1로 변환한다. Sim의 `result["closed"]`에 이 변환을 한 번 더 적용하지 않는다. 다른 PC에 실기 변경분이 없더라도 위 정의를 기준으로 읽으면 된다.

## 4. 추후 Sim 입력을 수정할 때

- [Observer](train/src/observation.py), [학습 루프](train/src/learn.py), [평가 루프](eval/src/evaluate.py)를 함께 확인한다. `world.step` 반환값을 한 번만 반영하고 동일 시점의 학습·평가 입력을 일치시킨다.
- 검증할 항목은 입력 길이 145, 초기값과 reset, 사람만 움직이는 경우, residual만 움직이는 경우, 두 동작이 상쇄되는 경우, 제한이 걸리는 경우, 그리퍼 명령과 측정 열림이 다른 경우다. 미래 정답이나 두 스텝 전의 동작이 입력에 섞이지 않아야 한다.
- 입력층 크기가 바뀌므로 기존 297차원 체크포인트와 평가 결과를 보존하고 새 실험 이름으로 학습한다. 기존 Sim 결과는 145차원 입력의 성능 근거로 사용할 수 없다.
- 이번 불일치의 범위는 **입력 표현**이다. 실기의 5/3 action chunk와 blending을 Sim에 이식할지, Sim의 단일 출력과 미래 3스텝 학습 정답을 바꿀지는 별도 결정이다. 기존 성능 저하가 이 입력 차이 때문인지는 검증되지 않았다.
