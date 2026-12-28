# imitation_delta

2 seeds, each learning for 20 min. Every saved policy drives for 2 min without noise; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 10.9 | 9.6 | 88% | 0% | 0 cm |
| **After learning** | 14.6 | 4.1 | 28% | 53% | 21 cm |
| seed 0 | 14.2 | 3.6 | 26% | 51% | 23 cm |
| seed 1 | 15.0 | 4.5 | 30% | 54% | 19 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. Same cups, 2 min each.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 17 s | 2.7 | 15 cm |
| every 15 steps (1 Hz) | 42 s | 10.7 | 16 cm |
| never (residual alone) | 75 s | 0.0 | 19 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 20 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. Same cups, 2 min each.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 10 s | 2.4 | 15 cm |
| every 15 steps (1 Hz) | 15 s | 2.2 | 20 cm |
| never (residual alone) | 30 s | 0.0 | 20 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
