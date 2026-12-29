# plan_now_state

4 seeds, each learning for 10 min. Every saved policy drives for 6 x 2 min without noise, each time with other cups; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 11.6 | 7.5 | 65% | 0% | 0 cm |
| **After learning** | 12.8 | 7.0 | 55% | 42% | 20 cm |
| seed 0 | 11.5 | 5.7 | 49% | 48% | 20 cm |
| seed 1 | 12.7 | 7.1 | 56% | 40% | 19 cm |
| seed 2 | 13.9 | 8.2 | 59% | 36% | 18 cm |
| seed 3 | 13.0 | 7.2 | 55% | 44% | 21 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 75 s | 60.6 | 18 cm |
| every 15 steps (1 Hz) | 324 s | 75.6 | 18 cm |
| never (residual alone) | 540 s | 0.0 | 20 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 10 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 31 s | 18.6 | 16 cm |
| every 15 steps (1 Hz) | 87 s | 16.8 | 17 cm |
| never (residual alone) | 315 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
