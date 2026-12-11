# Follow-up benchmark and demonstration

Both comparisons use the pushed commit `9a334c5` as the reference.

## Robot controller

The previous planner swept every candidate approach and exit before knowing whether the move could improve the chosen route. The updated planner sorts candidates by a lower bound from the simulator's joint timing model. It checks a swept edge only when that edge could still improve the best known route. The lower bound uses the fact that splitting a joint move cannot cost less than the direct duration, plus the extra dispatch overhead.

| Scenario | Planning ms before | Planning ms after | Sweeps before | Sweeps after | Simulated cycle, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 9.7 | 11.7 | 2 | 2 | 2.8866 |
| Barrier | 1428.9 | 27.0 | 304 | 9 | 3.4187 |
| Tall column | 2366.1 | 53.2 | 595 | 21 | 3.9542 |
| Inner rack | 9624.8 | 2788.1 | 1806 | 615 | 4.7271 |
| Efficiency corridor | 5664.0 | 95.8 | 1149 | 30 | 3.9027 |
| Noise and slip | 1653.4 | 28.4 | 304 | 10 | 4.1450 |
| Mean | 3457.8 | 500.7 | 693.3 | 114.5 | 3.8391 |

Each version passed all 24 measured runs at seeds 42, 77, 100, and 101 with zero collisions and constraint violations. Simulated cycle time matched for every pair. The benchmark measures wall-clock controller time excluding actuation. Wall time varies with machine load, and the swept-check count is deterministic for this run. The inner rack still takes the most planning effort.

From the repository root, run `node candidate/experiments/compare_planners.js 9a334c5`.

## Vision tracker

The tracker uses forward and backward sparse optical flow plus recent velocity to predict where to search. It compares each cleaned candidate mask against the previous mask shifted to the predicted location. The overlap gate rejects the nearby red distractor when the moving red target disappears.

| 640×480 synthetic replay | Pushed tracker | Motion-guided tracker |
| --- | ---: | ---: |
| Mean visible mask IoU | 0.4653 | 0.9860 |
| False positives across 24 absent frames | 24 | 0 |
| Time to reacquire | Missed through end of clip | 66.7 ms |
| p95 frame processing | 3.10 ms | 5.27 ms |

Play [the side-by-side replay](../vision/out/tracking_comparison.mp4) and pause when the upper bar disappears. The left detector follows the lower bar. The right detector reports LOST and resumes tracking when the target reappears. IoU averages intersection over union against the fixture's pixel masks after startup. Latencies measure the frame processor and exclude encoding. This comparison uses fixture grounding. Similar objects that overlap the predicted mask and low-contrast footage still need live evaluation.

From `candidate/vision`, run `.\.venv\Scripts\python.exe compare_tracking.py --against 9a334c5`.
