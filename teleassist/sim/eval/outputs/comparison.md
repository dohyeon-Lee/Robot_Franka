# Comparison after learning

| | Time per cup (s) (lower is better) | Steering per cup (s) (lower is better) | Share of time steered (lower is better) | Human trust | Offset |
|---|---:|---:|---:|---:|---:|
| Before learning | 13.2 | 10.2 | 76% | 0% | 0 cm |
| half_human | 9.4 | 8.3 | 88% | 3% | 13 cm |
| none_human | 13.3 | 10.8 | 81% | 0% | 11 cm |
| plan_10min | 17.9 | 10.8 | 60% | 38% | 22 cm |
| plan_blend | 12.2 | 6.2 | 51% | 46% | 20 cm |
| plan_diffusion | 13.2 | 5.8 | 42% | 42% | 20 cm |
| plan_human | 13.5 | 7.0 | 50% | 44% | 19 cm |
| plan_mlp8 | 17.9 | 9.3 | 52% | 40% | 21 cm |
| plan_now_only | 17.3 | 11.5 | 66% | 34% | 22 cm |
| plan_now_state | 12.8 | 7.0 | 55% | 42% | 20 cm |
| plan_present | 13.8 | 8.0 | 57% | 39% | 22 cm |
| plan_present_quiet | 19.1 | 12.6 | 65% | 27% | 22 cm |
| plan_quiet | 13.6 | 7.9 | 57% | 39% | 20 cm |
| target_10min | 11.3 | 6.4 | 57% | 41% | 23 cm |
| target_blend | 505.5 | 495.1 | 98% | 2% | 22 cm |
| target_diffusion | 11.5 | 3.5 | 30% | 53% | 20 cm |
| target_human_5to7 | 10.5 | 5.5 | 52% | 46% | 19 cm |
| target_mlp8 | 13.1 | 7.5 | 56% | 38% | 23 cm |
| target_now_only | 13.0 | 8.9 | 68% | 31% | 23 cm |
| target_now_state | 11.8 | 7.1 | 60% | 38% | 20 cm |
| target_present | 10.9 | 7.8 | 71% | 28% | 20 cm |
| target_present_quiet | 20.3 | 16.0 | 78% | 18% | 22 cm |
| target_quiet | 12.0 | 7.4 | 61% | 36% | 22 cm |

- Time per cup: evaluation time over cups placed, so the time until each success. The main score (no cup at all counts as the whole evaluation).
- Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.
- Share of time steered: the same seconds over the whole evaluation.
- Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.
- Offset: median distance between the robot and GELLO, from the accumulated residual.
