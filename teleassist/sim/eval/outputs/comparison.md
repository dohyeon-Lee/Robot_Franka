# Comparison after learning

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 10.9 | 9.6 | 88% | 0% | 0 cm |
| imitation_delta_chunk_avg3 | 11.5 | 4.1 | 35% | 54% | 18 cm |
| imitation_delta_chunk_1step_avg3 | 13.6 | 6.0 | 44% | 44% | 19 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.
