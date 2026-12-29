# target_present

4 seeds, each learning for 10 min. Every saved policy drives for 6 x 2 min without noise, each time with other cups; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 14.7 | 12.6 | 86% | 0% | 0 cm |
| **After learning** | 10.9 | 7.8 | 71% | 28% | 20 cm |
| seed 0 | 10.5 | 7.1 | 68% | 31% | 21 cm |
| seed 1 | 11.3 | 8.3 | 74% | 25% | 21 cm |
| seed 2 | 10.6 | 7.3 | 69% | 32% | 19 cm |
| seed 3 | 11.2 | 8.4 | 75% | 26% | 20 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 53 s | 18.9 | 18 cm |
| every 15 steps (1 Hz) | 102 s | 22.6 | 19 cm |
| never (residual alone) | 630 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 10 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 15 s | 9.7 | 16 cm |
| every 15 steps (1 Hz) | 31 s | 8.3 | 19 cm |
| never (residual alone) | 50 s | 0.0 | 22 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
