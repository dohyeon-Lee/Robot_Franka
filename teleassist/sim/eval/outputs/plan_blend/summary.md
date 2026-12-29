# plan_blend

4 seeds, each learning for 10 min. Every saved policy drives for 6 x 2 min without noise, each time with other cups; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 11.6 | 7.5 | 65% | 0% | 0 cm |
| **After learning** | 12.2 | 6.2 | 51% | 46% | 20 cm |
| seed 0 | 11.2 | 5.2 | 46% | 51% | 19 cm |
| seed 1 | 13.7 | 8.0 | 58% | 39% | 20 cm |
| seed 2 | 11.3 | 5.0 | 45% | 48% | 21 cm |
| seed 3 | 12.5 | 6.6 | 53% | 45% | 19 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 21 s | 10.7 | 17 cm |
| every 15 steps (1 Hz) | 38 s | 5.4 | 18 cm |
| never (residual alone) | 176 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 10 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 16 s | 6.4 | 16 cm |
| every 15 steps (1 Hz) | 27 s | 4.3 | 18 cm |
| never (residual alone) | 131 s | 0.0 | 22 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
