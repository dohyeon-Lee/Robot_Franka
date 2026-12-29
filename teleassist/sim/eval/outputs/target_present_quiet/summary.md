# target_present_quiet

4 seeds, each learning for 10 min. Every saved policy drives for 6 x 2 min without noise, each time with other cups; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 14.7 | 12.6 | 86% | 0% | 0 cm |
| **After learning** | 20.3 | 16.0 | 78% | 18% | 22 cm |
| seed 0 | 19.8 | 15.3 | 77% | 18% | 25 cm |
| seed 1 | 34.4 | 28.3 | 82% | 10% | 21 cm |
| seed 2 | 14.0 | 10.8 | 77% | 19% | 20 cm |
| seed 3 | 13.0 | 9.6 | 74% | 25% | 22 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 129 s | 87.6 | 21 cm |
| every 15 steps (1 Hz) | 146 s | 44.1 | 21 cm |
| never (residual alone) | 420 s | 0.0 | 22 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 10 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 43 s | 37.3 | 16 cm |
| every 15 steps (1 Hz) | 63 s | 20.8 | 17 cm |
| never (residual alone) | 100 s | 0.0 | 22 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
