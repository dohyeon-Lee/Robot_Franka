# imitation_delta_chunk_1step

2 seeds, each learning for 20 min. Every saved policy drives for 2 min without noise; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 10.9 | 9.6 | 88% | 0% | 0 cm |
| **After learning** | 97.5 | 92.5 | 94% | 5% | 21 cm |
| seed 0 | 75.0 | 70.0 | 92% | 5% | 23 cm |
| seed 1 | 120.0 | 115.0 | 96% | 4% | 19 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. Same cups, 2 min each.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 18 s | 6.3 | 16 cm |
| every 15 steps (1 Hz) | 32 s | 7.2 | 20 cm |
| never (residual alone) | 120 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 20 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. Same cups, 2 min each.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 12 s | 3.5 | 16 cm |
| every 15 steps (1 Hz) | 24 s | 3.6 | 18 cm |
| never (residual alone) | 120 s | 0.0 | 17 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
