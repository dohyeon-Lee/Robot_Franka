# plan_diffusion

4 seeds, each learning for 10 min. Every saved policy drives for 6 x 2 min without noise, each time with other cups; "after" is the mean of the last two.

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 11.6 | 7.5 | 65% | 0% | 0 cm |
| **After learning** | 13.2 | 5.8 | 42% | 42% | 20 cm |
| seed 0 | 11.3 | 3.3 | 29% | 52% | 19 cm |
| seed 1 | 16.2 | 8.9 | 55% | 29% | 22 cm |
| seed 2 | 11.2 | 3.7 | 33% | 51% | 19 cm |
| seed 3 | 14.1 | 7.3 | 51% | 36% | 19 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.

## With a VLA-like planner instead of the human, after 5 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 34 s | 17.5 | 17 cm |
| every 15 steps (1 Hz) | 281 s | 66.4 | 18 cm |
| never (residual alone) | 720 s | 0.0 | 20 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.

## With a VLA-like planner instead of the human, after 10 min of learning

Every n steps the planner gives the right motion and gripper for that moment, without looking at the residual; in between it gives nothing. The same 6 x 2 min for every row.

| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |
|---|---:|---:|---:|
| every 5 steps (3 Hz) | 22 s | 12.1 | 16 cm |
| every 15 steps (1 Hz) | 76 s | 17.1 | 18 cm |
| never (residual alone) | 342 s | 0.0 | 21 cm |

- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did every close and open itself.
