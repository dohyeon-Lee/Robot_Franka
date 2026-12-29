# target_human_5to7

2 seeds, each learning for 20 min. Every saved policy drives for 6 x 2 min without noise, each time with other cups; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 14.7 | 12.6 | 86% | 0% | 0 cm |
| **After learning** | 10.5 | 5.5 | 52% | 46% | 19 cm |
| seed 0 | 10.3 | 4.9 | 48% | 49% | 18 cm |
| seed 1 | 10.7 | 6.0 | 56% | 42% | 20 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 91 s | 59.9 | 17 cm |
| every 15 steps (1 Hz) | 160 s | 46.1 | 18 cm |
| never (residual alone) | 540 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 20 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 17 s | 10.0 | 15 cm |
| every 15 steps (1 Hz) | 34 s | 9.5 | 18 cm |
| never (residual alone) | 73 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
