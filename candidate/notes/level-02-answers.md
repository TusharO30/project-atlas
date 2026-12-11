# Level 2 engineering answers

1. The Black Box is a Markdown handover that persists in the repo and opens directly in a fresh session. Its relative links point from each claim to the applicable shift record or simulator source.
2. The former 0.36 m overflight suggestion predates the 0.42 m barrier in MC-412. REC-02's 0.80 speed cap is contradicted by the robot model, and REC-06 identifies the grasp fault as a transient slip.
3. I targeted slow wrist and arm reconfiguration by ranking candidate detours using the simulator's synchronized joint-move timing with dispatch overhead. On the inner-rack scenario, the mean changed from 5.4484 s to 4.7271 s, 27.6827 rad to 7.8498 rad, and 2.9912 m to 1.8530 m. Across all six scenarios and two seeds each, mean time went from 3.9587 s to 3.8385 s with 12/12 passes in both runs.
4. The inner-rack route uses one extra command and the planner spends more CPU checking candidate routes before actuation. All executed segments still use the same swept collision policy. A fresh reader can recover the workcell changes, resolution of the speed and slip claims, and the reproduction command from the handover.

## Follow-up planning benchmark

I used timing bounds to avoid sweeping candidate edges that could not improve the best route. Across 24 paired runs against the first submission commit, mean planning time fell from 3.46 s to 0.50 s. Each pair had the same simulated cycle time, with zero collisions and constraint violations. [Per-scenario results and reproduction command](standout-demo.md)